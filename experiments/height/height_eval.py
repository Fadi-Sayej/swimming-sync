"""Leg height checked against the hand labels of "M3 leg height - test" (Task 5).

The measure (Assaf, Nov 30): pass/fail agreement per leg, and the mean error of the % when the
knee is out (first target: about 90% agreement). Legs are matched by swimsync.height.agreement.
Frames with the legs pressed together are not scored (Assaf, Nov 30): they are counted and
reported on their own. Hand truth: status from the label, and when "knee out" the score from the
clicks with the same formula.

--flip turns every frame (and the hand points) upside down: the legs then point down like a swimmer
standing on the deck, so the results show whether the measurement still finds which end is the toes.

Usage: python experiments/height/height_eval.py [--knees pose|ours] [--weights PATH] [--ends PATH] [--seg PATH] [--flip]
       (Label Studio running)
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from swimsync.dataset.export_yolo import labeled_frames, project_titles
from swimsync.dataset.facing import _api
from swimsync.dataset.height_labels import TITLE, parse_height
from swimsync.height.agreement import leg_agreement
from swimsync.height.measure import SEG, PoseKnees, measure_frame
from swimsync.dataset.scene import PoolShotClassifier
from swimsync.height.score import frame_legs, height_score

MIN_POOL = 0.7  # CLIP "pool shot" probability; below it, a frame with no leg found has no swimmer to judge
from swimsync.waterline.above_water import pick_device

FOLDERS = ("test", "phone")


def group(name):
    if name.startswith("budapest"):
        return "Budapest 2024"
    if name.startswith(("doha", "paris")):
        return "new pools"
    return "phone videos"


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def flip_points(hand, h):
    """Hand legs with every point turned upside down in a picture `h` pixels high."""
    return {i: {k: (v if k == "status" or v is None else (v[0], h - 1 - v[1])) for k, v in leg.items()}
            for i, leg in hand.items()}


def knee_finder(kind, dev, weights=None, ends=None):
    if kind == "ours":
        from swimsync.height.measure import OurKnees
        kw = {"device": dev, **({"weights": weights} if weights else {}), **({"ends_weights": ends} if ends else {})}
        return OurKnees(**kw)
    return PoseKnees(device=dev)


def image_path(name):
    for f in FOLDERS:
        p = Path("data/raw/frames/m2/images") / f / name
        if p.exists():
            return p
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--knees", choices=("pose", "ours"), default="pose")
    p.add_argument("--weights", help="our knee model's weights (default: OurKnees' own)")
    p.add_argument("--ends", help="our toes / water model's weights (default: OurKnees' own)")
    p.add_argument("--seg", default=SEG, help="outline model weights (default: measure.SEG)")
    p.add_argument("--flip", action="store_true", help="turn frames and hand points upside down")
    a = p.parse_args()
    dev = pick_device()
    api = _api()
    assert TITLE in project_titles(api), f"no project '{TITLE}'"
    lab, n_tasks = labeled_frames(api, TITLE)
    seg, knees, pool = YOLO(a.seg), knee_finder(a.knees, dev, a.weights, a.ends), PoolShotClassifier()
    n = defaultdict(Counter)
    diffs, point_err = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for name, result in sorted(lab.items()):
        path = image_path(name)
        if path is None:
            continue
        hand = parse_height(result)
        img = cv2.imread(str(path))
        pool_shot = pool.score(img) >= MIN_POOL  # on the frame as filmed, also with --flip
        if a.flip:
            img = cv2.flip(img, 0)
            hand = flip_points(hand, img.shape[0])
        pred = [leg for leg in measure_frame(img, seg, knees, dev) if leg.toes is not None]
        pressed = hand[2]["status"] == "pressed to leg 1"
        for g in (group(name), "all"):
            c = n[g]
            c["frames"] += 1
            c["not a pool shot"] += not pool_shot
            if pressed:
                # not scored (Assaf, Nov 30); for the record, how the model does if they were one leg
                c["pressed together"] += 1
                pc, _ = leg_agreement([hand[1]], pred)
                c["pressed: one leg right"] += pc["right pass"] + pc["right fail"] == pc["legs"]
                continue
            legs = [l for l in hand.values() if l["status"] in ("knee out", "knee under water", "not out of the water")]
            c["frames scored"] += 1
            # per leg
            lc, pairs = leg_agreement(legs, pred)
            c.update({"leg " + k: v for k, v in lc.items()})
            for h, m in pairs:
                length = (dist(h["toes"], h["water"]) if h["toes"] is not None and h["water"] is not None
                          else 2 * dist(h["knee"], h["water"]) if h["knee"] is not None and h["water"] is not None
                          else None)
                for part in ("toes", "water", "knee"):
                    if length and h[part] is not None and getattr(m, part) is not None:
                        point_err[g][part].append(dist(h[part], getattr(m, part)) / length)
                if m.status == "pass" and h["knee"] is not None and h["toes"] is not None and h["water"] is not None \
                        and m.score is not None:
                    hs = height_score(h["toes"], h["knee"], h["water"])
                    if hs is not None:
                        diffs[g].append(abs(m.score - hs) * 100)
            # per frame: the number of legs passing / failing (a leg not out of the water is a FAIL too, Nov 25)
            model = frame_legs(pred, pool_shot, expected=len(legs))
            hand_pass = sum(l["status"] == "knee out" for l in legs)
            if model is None:  # not a pool shot and no leg found: the model gives no answer
                c["no swimmer found"] += 1
                c["frame agrees"] += not legs
                continue
            model_pass = sum(q.status == "pass" for q in model)
            c["frame agrees"] += hand_pass == model_pass and len(legs) - hand_pass == sum(q.status == "fail" for q in model)
    print(f"'{TITLE}': {len(lab)} of {n_tasks} frames labeled; knees from: {a.knees} {a.weights or ''}"
          f"{' ends ' + a.ends if a.ends else ''}; outlines: {a.seg}"
          + ("; frames upside down" if a.flip else ""))
    for g, c in sorted(n.items(), key=lambda gc: gc[0] == "all"):
        legs, right = c["leg legs"], c["leg right pass"] + c["leg right fail"]
        print(f"\n{g}: {c['frames']} frames; legs pressed together on {c['pressed together']} "
              f"({100 * c['pressed together'] / max(c['frames'], 1):.0f}%), not scored "
              f"(as one leg the model would be right on {c['pressed: one leg right']}); "
              f"{c['frames scored']} frames scored ({c['not a pool shot']} not a pool shot by CLIP, judged too; "
              f"no swimmer found on {c['no swimmer found']})")
        print(f"  per leg: pass/fail agrees on {right} of {legs} legs ({100 * right / max(legs, 1):.0f}%): "
              f"right pass {c['leg right pass']}, right fail {c['leg right fail']}; wrong: knee-out leg not found "
              f"{c['leg missed: not found']}, found but judged under {c['leg missed: judged under']}, "
              f"knee-under leg passed {c['leg false pass']}, a leg that isn't hers passed {c['leg extra pass']}")
        print(f"  per frame: every leg right on {c['frame agrees']} of {c['frames scored']} frames "
              f"({100 * c['frame agrees'] / max(c['frames scored'], 1):.0f}%)")
        if diffs[g]:
            print(f"  % error when both say knee out: mean {np.mean(diffs[g]):.1f} points, "
                  f"median {np.median(diffs[g]):.1f} ({len(diffs[g])} legs)")
        for part, e in point_err[g].items():
            print(f"  {part}: within 10% of the leg {np.mean(np.array(e) <= 0.1) * 100:.0f}%, "
                  f"within 20% {np.mean(np.array(e) <= 0.2) * 100:.0f}% ({len(e)} legs)")

if __name__ == "__main__":
    main()
