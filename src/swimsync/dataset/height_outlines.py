"""Leg outlines for the outline model from Fadi's "M3 leg height - train" clicks (SAM 2), so the
outline model learns the leg height frames too (problems #40).

Usage (Label Studio must be running, see scripts/labelstudio.sh):
    python -m swimsync.dataset.height_outlines

1. Every labeled training frame where each leg is accounted for (clicked, or not out of the water;
   no legs pressed together, still undecided) gets one SAM outline per clicked leg, prompted with
   a box around the clicks and points along the leg (the other leg's toes and knee marked "not
   this leg"), then cut at the water click so it ends where the leg enters the water (the water
   end the leg height rules read off the outline). Cached in data/raw/frames/m2/height_outlines.json.
2. A frame with an outline that misses a click or spills far outside its box is left out, so no
   leg is ever treated as "nothing".
3. Writes the one-class (leg) set data/raw/datasets/m3_seg: the milestone 2 outlines without the
   arms (an arm is "not a leg") + these frames, train/val split by time within each video. The
   outline model boxes on these frames that are not a clicked leg (arms, bodies) stay unlabeled,
   i.e. "not a leg".
"""
import json
import shutil
from pathlib import Path

import numpy as np

FRAMES = Path("data/raw/frames/m2")
M2_SEG = Path("data/raw/datasets/m2_seg")
OUT = Path("data/raw/datasets/m3_seg")
CACHE = FRAMES / "height_outlines.json"
OUTLINE_VERSION = 2  # 2: cut at the water click


def leg_only_lines(text):
    """YOLO segmentation label lines of class 0 (leg) only."""
    return [line for line in text.splitlines() if line.strip() and line.split()[0] == "0"]


def leg_prompt(leg, others, img_w, img_h, pad=0.12, inward=0.05):
    """SAM prompt for one clicked leg: (box, points, labels).

    leg / others: (toes, knee or None, water). The box holds the clicks, padded by `pad` of the
    toes -> water length (at least 10 px). Points on the leg (label 1): toes and water moved
    `inward` along the leg (the clicks sit on its ends), the knee, and the middle of each part.
    The other legs' toes and knee get label 0.
    """
    toes, knee, water = (None if p is None else np.asarray(p, float) for p in leg)
    length = float(np.linalg.norm(water - toes))
    d = max(10.0, pad * length)
    pts = [p for p in (toes, knee, water) if p is not None]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    box = (max(0, round(min(xs) - d)), max(0, round(min(ys) - d)),
           min(img_w - 1, round(max(xs) + d)), min(img_h - 1, round(max(ys) + d)))
    on = [toes + inward * (water - toes), water + inward * (toes - water)]
    if knee is not None:
        on += [knee, (toes + knee) / 2, (knee + water) / 2]
    else:
        on.append((toes + water) / 2)
    points = [(round(float(p[0])), round(float(p[1]))) for p in on]
    off = [(round(float(p[0])), round(float(p[1]))) for o in others for p in o[:2] if p is not None]
    return box, points + off, [1] * len(points) + [0] * len(off)


def outline_ok(mask, points, box, grow=5, max_spill=0.25, box_grow=0.1):
    """Is a SAM leg outline believable: every leg point on it (within `grow` px) and at most
    `max_spill` of it outside the box grown by `box_grow`?"""
    area = mask.sum()
    if area == 0:
        return False
    h, w = mask.shape
    for x, y in points:
        x, y = int(x), int(y)
        if not mask[max(y - grow, 0):min(y + grow + 1, h), max(x - grow, 0):min(x + grow + 1, w)].any():
            return False
    x1, y1, x2, y2 = box
    gx, gy = box_grow * (x2 - x1), box_grow * (y2 - y1)
    X1, Y1, X2, Y2 = int(max(x1 - gx, 0)), int(max(y1 - gy, 0)), int(x2 + gx) + 1, int(y2 + gy) + 1
    return bool(1 - mask[Y1:Y2, X1:X2].sum() / area <= max_spill)


def clip_at_water(mask, toes, water, slack=0.01):
    """The outline without what lies past the water click along the leg (SAM may take the leg
    seen under the water too); `slack` of the toes -> water length is kept past it."""
    t, w = np.asarray(toes, float), np.asarray(water, float)
    v = w - t
    if v @ v == 0:
        return mask
    ys, xs = np.mgrid[:mask.shape[0], :mask.shape[1]]
    pos = ((xs - t[0]) * v[0] + (ys - t[1]) * v[1]) / (v @ v)
    return mask & (pos <= 1 + slack)


def usable_legs(result):
    """[(toes, knee or None, water)] of a frame whose every leg is accounted for, else None."""
    from swimsync.dataset.export_knees import height_legs, negatives_allowed
    from swimsync.dataset.height_labels import parse_height

    if any(leg["status"] == "pressed to leg 1" for leg in parse_height(result).values()):
        return None
    return height_legs(result) if negatives_allowed(result) else None


def outline_legs(frames, cache_file=CACHE):
    """frames: {name: (image path, legs)} -> {name: {"w", "h", "legs": [{"ok", "poly"}]}} (cached)."""
    import cv2
    from ultralytics import SAM

    from swimsync.dataset.limb_masks import mask_polygon
    from swimsync.waterline.above_water import pick_device

    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    model, device = None, pick_device()
    for name, (path, legs) in frames.items():
        key = json.dumps([OUTLINE_VERSION, [[None if p is None else [round(v, 1) for v in p] for p in leg]
                                            for leg in legs]])
        if name in cache and cache[name]["key"] == key:
            continue
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        model = model or SAM("sam2.1_b.pt")
        out = []
        for i, leg in enumerate(legs):
            box, points, labels = leg_prompt(leg, legs[:i] + legs[i + 1:], w, h)
            r = model.predict(im, bboxes=[list(box)], points=[points], labels=[labels], device=device,
                              verbose=False)[0]
            m = clip_at_water(r.masks.data.cpu().numpy()[0] > 0.5, leg[0], leg[2])
            poly = mask_polygon(m)
            on = [p for p, lab in zip(points, labels) if lab == 1]
            out.append({"ok": bool(outline_ok(m, on, box) and poly is not None),
                        "poly": poly.round(5).tolist() if poly is not None else None})
        cache[name] = {"w": w, "h": h, "key": key, "legs": out}
    cache_file.write_text(json.dumps(cache))
    return cache


def write_dataset(height_splits, outlines, out=OUT):
    """height_splits: {split: {name: image path}}; outlines from outline_legs. Returns counts."""
    from swimsync.dataset.limb_masks import _link, yolo_seg_line

    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        n_m2 = 0
        for img in sorted((M2_SEG / "images" / split).glob("*.jpg")):
            _link(img, out / "images" / split / img.name)
            lab = M2_SEG / "labels" / split / (img.stem + ".txt")
            lines = leg_only_lines(lab.read_text()) if lab.exists() else []
            (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines))
            n_m2 += 1
        n_new = n_legs = 0
        for name, path in sorted(height_splits.get(split, {}).items()):
            o = outlines.get(name)
            if o is None or not all(leg["ok"] for leg in o["legs"]):
                continue
            _link(path, out / "images" / split / name)
            (out / "labels" / split / (Path(name).stem + ".txt")).write_text(
                "\n".join(yolo_seg_line(0, leg["poly"]) for leg in o["legs"]))
            n_new += 1
            n_legs += len(o["legs"])
        counts[split] = (n_m2, n_new, n_legs)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: leg\n")
    return counts


def main():
    from swimsync.dataset.export_yolo import labeled_frames, split_train_val
    from swimsync.dataset.facing import _api
    from swimsync.dataset.height_labels import TRAIN_TITLE

    lab, n_tasks = labeled_frames(_api(), TRAIN_TITLE)
    img_dir = FRAMES / "images" / "height_train"
    frames = {}
    for name, result in lab.items():
        legs = usable_legs(result)
        if legs is not None and (img_dir / name).exists():
            frames[name] = (img_dir / name, legs)
    outlines = outline_legs(frames)
    bad = [n for n in frames if not all(leg["ok"] for leg in outlines[n]["legs"])]
    train, val = split_train_val(list(frames))
    counts = write_dataset({"train": {n: frames[n][0] for n in train}, "val": {n: frames[n][0] for n in val}},
                           outlines)
    print(f"'{TRAIN_TITLE}': {len(lab)} of {n_tasks} frames labeled, {len(frames)} usable "
          f"({sum(len(frames[n][1]) for n in frames)} legs); {len(bad)} left out (an outline failed the check)")
    for split, (n_m2, n_new, n_legs) in counts.items():
        print(f"{OUT.name} {split}: {n_m2} milestone 2 frames (legs only) + {n_new} leg height frames ({n_legs} legs)")


if __name__ == "__main__":
    main()
