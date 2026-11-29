"""Leg height on one frame: leg outlines (outline model) + knee (a knee finder) + the score rules."""
import cv2
import numpy as np

from swimsync.height.score import judge_leg, leg_ends, toes_cut

SEG = "experiments/limbs/output/seg_m3/weights/best.pt"  # legs only, trained on the leg height frames too (problems #40)
KNEES = (13, 14)  # COCO left / right knee
TOES, WATER = (7, 8), (5, 6)  # the knee model's toes / water points (m3_knees17e: elbow / shoulder slots)
WATER_NEAR = 0.25  # the water point is averaged in when within this share of the leg of the outline's end


def inside_leg(point, mask, grow=15):
    """Is the point on this leg: inside its outline grown by `grow` px?"""
    x, y = int(point[0]), int(point[1])
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return False
    y1, y2, x1, x2 = max(y - grow, 0), min(y + grow + 1, h), max(x - grow, 0), min(x + grow + 1, w)
    return bool(mask[y1:y2, x1:x2].any())


def pick_knee(people, mask, conf_min=0.3, grow=15):
    """(x, y, conf) of the surest COCO knee inside the leg outline (grown by `grow` px), or None."""
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)).astype(bool)
    h, w = mask.shape
    found = [(float(kp[i, 0]), float(kp[i, 1]), float(kp[i, 2])) for kp in people for i in KNEES
             if kp[i, 2] >= conf_min and 0 <= int(kp[i, 0]) < w and 0 <= int(kp[i, 1]) < h
             and grown[int(kp[i, 1]), int(kp[i, 0])]]
    return max(found, key=lambda k: k[2], default=None)


class PoseKnees:
    """Knees from the ready-made pose model (weak on legs-only frames: experiments/height/results.md)."""

    def __init__(self, weights="yolo11m-pose.pt", device=None, zoom=False):
        from ultralytics import YOLO

        self.model, self.device, self.zoom = YOLO(weights), device, zoom

    def knees(self, img, legs):
        from swimsync.limbs.sides import pose_people

        people = pose_people(self.model, img, [b for b, _ in legs] if self.zoom else None, self.device)
        return [pick_knee(people, m) for _, m in legs]


def _covered(a, b):
    """Share of the smaller of two outlines that lies inside the other."""
    small = min(a.sum(), b.sum())
    return float(np.logical_and(a, b).sum() / small) if small else 0.0


def drop_repeats(legs, share=0.5):
    """[(box, mask, conf)] without the legs mostly (> `share`) inside a surer leg's outline.

    The outline model sometimes outlines one leg twice (the whole leg and its lower part), or a
    pressed pair and one of its legs; their boxes overlap too little for YOLO's own check (box
    overlap 0.7), so the video showed a third leg (problems #39).
    """
    kept = []
    for leg in sorted(legs, key=lambda leg: -leg[2]):
        if all(_covered(leg[1], k[1]) <= share for k in kept):
            kept.append(leg)
    return kept


def leg_outlines(img, seg_model, device, conf=0.25):
    """[(box, mask)] of the outline model's legs, masks at image size, sorted left to right."""
    r = seg_model.predict(img, imgsz=960, conf=conf, retina_masks=True, verbose=False, device=device)[0]
    if r.masks is None:
        return []
    legs = [(tuple(b), m.astype(bool), s) for c, b, m, s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(),
                                                               r.masks.data.cpu().numpy(), r.boxes.conf.tolist())
            if seg_model.names[int(c)] == "leg"]
    return sorted(((b, m) for b, m, _ in drop_repeats(legs)), key=lambda bm: bm[0][0] + bm[0][2])


def crop_points(kps, x1, y1, hint_conf=0.3):
    """The knee model's points for one leg crop (17 x [x, y, conf], crop pixels), in image pixels:
    {"knee": (x, y, conf), "toes": (x, y) or None, "water": (x, y) or None}. Each from the surer of
    its two side slots; toes / water only when at least `hint_conf` sure (they name the leg's ends)."""
    def surest(slots):
        return max((list(kps[i]) for i in slots), key=lambda k: k[2])

    if len(kps) != 17:
        kx, ky, kc = list(kps[0])
        return {"knee": (kx + x1, ky + y1, kc), "toes": None, "water": None}
    kx, ky, kc = surest(KNEES)
    out = {"knee": (kx + x1, ky + y1, kc)}
    for name, slots in (("toes", TOES), ("water", WATER)):
        x, y, c = surest(slots)
        out[name] = (x + x1, y + y1) if c >= hint_conf else None
    return out


def judge_outline(mask, points):
    """LegHeight of one leg outline from the knee model's points {"knee": (x, y, conf) or None,
    "toes" / "water": (x, y) or None}. The water point decides which end of the outline is which
    (a swimmer standing on the deck has her feet down), and where the leg enters the water is the
    average of the outline's end and the water point. The toes point is not used: upside down the
    model puts it at the upper end too (problems #43)."""
    knee, hint = points.get("knee"), points.get("water")
    ends = leg_ends(mask, water_hint=hint)
    toes, water = ends if ends else (None, None)
    cut = ends is not None and toes_cut(mask, toes, water)
    if ends is not None and hint is not None:
        # the outline's end and the water point are each about 6% of the leg off; their average is
        # closer (problems #50). A point far from the outline's end is likely wrong: not used.
        leg = np.hypot(water[0] - toes[0], water[1] - toes[1])
        if np.hypot(hint[0] - water[0], hint[1] - water[1]) <= WATER_NEAR * leg:
            water = ((water[0] + hint[0]) / 2, (water[1] + hint[1]) / 2)
    return judge_leg(toes, water, knee[:2] if knee else None, knee[2] if knee else None, toes_cut=cut)


def feet_down(mask, water):
    """Does this leg outline point down (toes end lower than the water end), going by the knee
    model's water point? False without an outline or a water point."""
    ends = None if mask is None or water is None else leg_ends(mask, water_hint=water)
    return ends is not None and ends[0][1] > ends[1][1]


def measure_frame(img, seg_model, knee_finder, device, conf=0.25):
    """LegHeight per leg the outline model finds, left to right (with its box and outline)."""
    legs = leg_outlines(img, seg_model, device, conf)
    if not legs:
        return []
    points = (knee_finder.points(img, legs) if hasattr(knee_finder, "points")
              else [{"knee": k} for k in knee_finder.knees(img, legs)])
    out = []
    for (box, mask), p in zip(legs, points):
        leg = judge_outline(mask, p)
        leg.box, leg.mask = box, mask
        out.append(leg)
    return out


class OurKnees:
    """Knees from our knee model, one crop per leg box (plan Task 8). knees17h: the M2 knee crops +
    Fadi's "M3 leg height - train" legs + "no leg here" crops (arms, bodies), trained with the
    "is the knee visible" loss weighted up (kobj 8), so a shin whose knee is under water gets no
    knee (problems #47); experiments/height/results.md. conf_min 0.6: best on its check crops.

    The toes / water points come from a second model (`ends_weights`, knees17g: the same crops + Fadi's
    toes and water clicks). Training those points with the knee made the knee worse (problems #41, #43),
    and pass/fail needs only the knee. ends_weights=None: the knee model gives every point.
    weights / ends_weights: a weights path, or a loaded model.
    """

    def __init__(self, weights="experiments/limbs/output/knees17h/weights/best.pt", device=None, conf_min=0.6,
                 hint_conf=0.3, ends_weights="experiments/limbs/output/knees17g/weights/best.pt"):
        from ultralytics import YOLO

        def load(w):
            return w if hasattr(w, "predict") else YOLO(w)

        self.model, self.device = load(weights), device
        self.ends_model = None if ends_weights is None else load(ends_weights)
        self.conf_min, self.hint_conf = conf_min, hint_conf

    def _crop_points(self, model, crop, x1, y1):
        r = model.predict(crop, imgsz=320, conf=0.1, verbose=False, device=self.device)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return {"knee": None, "toes": None, "water": None}
        return crop_points(r.keypoints.data[int(r.boxes.conf.argmax())].tolist(), x1, y1, self.hint_conf)

    def points(self, img, legs):
        """Per leg: crop_points, the knee kept only when sure (conf_min) and on this leg."""
        from swimsync.dataset.export_knees import leg_crop

        h, w = img.shape[:2]
        out = []
        for box, mask in legs:
            x1, y1, x2, y2 = leg_crop(box, w, h)
            crop = img[y1:y2, x1:x2]
            ends = None if self.ends_model is None else self._crop_points(self.ends_model, crop, x1, y1)
            if ends is not None and feet_down(mask, ends["water"]):
                # she is standing (feet down): the knee model, better on legs pointing up, sees the
                # crop upside down and its knee is turned back (problems #43)
                p = self._crop_points(self.model, np.ascontiguousarray(crop[::-1]), x1, 0)
                if p["knee"] is not None:
                    p["knee"] = (p["knee"][0], y2 - p["knee"][1], p["knee"][2])
            else:
                p = self._crop_points(self.model, crop, x1, y1)
            if ends is not None:
                p["toes"], p["water"] = ends["toes"], ends["water"]
            knee = p["knee"]
            if knee is None:
                out.append(p)
                continue
            # the crop may show the other leg too: keep the knee only if it is on this leg
            grow = max(15, round(0.05 * max(box[2] - box[0], box[3] - box[1])))  # 5% of the leg, at least 15 px
            if not (knee[2] >= self.conf_min and (mask is None or inside_leg(knee, mask, grow))):
                p["knee"] = None
            out.append(p)
        return out

    def knees(self, img, legs):
        return [p["knee"] for p in self.points(img, legs)]
