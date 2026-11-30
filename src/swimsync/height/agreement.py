"""Pass/fail per leg against the hand labels (Assaf, Nov 30: report pass/fail agreement per leg and
the mean error of the % when the knee is out; a first target of about 90% agreement).

Her knee-out legs have clicks, so each is matched to the model's leg nearest its toes (its water
point when the toes are off the picture), one model leg per hand leg; failing that, to a model leg
whose outline lies on her leg (covers at least two of her clicks), even if its end is off: pass/fail
is that outline's answer for her leg, and how far its points are off shows in the % error and the
point errors.

Her knee-under legs have no clicks: they are paired with the model's other legs by count. A leg the
model doesn't see is a FAIL (whole leg under, Nov 25), so a knee-under leg agrees unless the model
passes a leg that isn't matched to a knee-out leg. A passed leg left over when her legs run out is not hers (an arm, a
lane line, the same leg twice): it counts as one more leg, judged wrong.
"""
from collections import Counter

import numpy as np

from swimsync.height.measure import inside_leg

NEAR = 0.25  # a model leg is this hand leg when its point is within this share of the leg's length
GROW = 15  # px: a click this close to an outline is on it


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _anchor(leg):
    """(part, length) the hand leg is matched on: its toes, or the water point when the toes are
    off the picture; length = toes to water, or twice knee to water / toes to knee. None if it has
    too few clicks."""
    t, k, w = leg["toes"], leg["knee"], leg["water"]
    if t is not None:
        length = _dist(t, w) if w is not None else 2 * _dist(t, k) if k is not None else 0
        return ("toes", length) if length else None
    if w is not None and k is not None and _dist(k, w):
        return "water", 2 * _dist(k, w)
    return None


def leg_agreement(hand, model, near=NEAR):
    """(Counter, pairs) for one frame.

    hand: her legs, [{"status": "knee out" | "knee under water" | "not out of the water", "toes",
    "knee", "water"}] (pixels or None). model: [LegHeight]; only pass / fail legs count.
    Counter: "legs", "right pass", "right fail", "missed: not found", "missed: judged under",
    "false pass", "extra pass". pairs: [(hand leg, model leg)] for the matched knee-out legs, in
    hand order.
    """
    judged = [m for m in model if m.status in ("pass", "fail") and m.toes is not None]
    outs = [(i, leg, _anchor(leg)) for i, leg in enumerate(hand) if leg["status"] == "knee out"]
    clicked = [(i, leg, a) for i, leg, a in outs if a is not None]
    n_under = sum(leg["status"] != "knee out" for leg in hand)
    # one-to-one: near ends first (nearest first), then outlines lying on her leg
    cand = []
    for i, leg, (part, length) in clicked:
        clicks = [leg[k] for k in ("toes", "knee", "water") if leg[k] is not None]
        for j, m in enumerate(judged):
            r = _dist(getattr(m, part), leg[part]) / length if getattr(m, part) is not None else np.inf
            if r <= near:
                cand.append((0, r, i, j))
            elif m.mask is not None and sum(inside_leg(p, m.mask, GROW) for p in clicks) >= min(2, len(clicks)):
                cand.append((1, r, i, j))
    match, used = {}, set()
    for _, r, i, j in sorted(cand):
        if i not in match and j not in used:
            match[i] = j
            used.add(j)
    c = Counter()
    for i, leg, _ in clicked:
        if i not in match:
            c["missed: not found"] += 1
        elif judged[match[i]].status == "pass":
            c["right pass"] += 1
        else:
            c["missed: judged under"] += 1
    left_pass = sum(1 for j, m in enumerate(judged) if j not in used and m.status == "pass")
    unclicked_out = len(outs) - len(clicked)  # knee out but too few clicks to match: by count
    c["right pass"] += min(unclicked_out, left_pass)
    c["missed: not found"] += unclicked_out - min(unclicked_out, left_pass)
    left_pass -= min(unclicked_out, left_pass)
    c["false pass"] += min(n_under, left_pass)
    c["right fail"] += n_under - min(n_under, left_pass)
    c["extra pass"] += left_pass - min(n_under, left_pass)
    c["legs"] += len(hand) + c["extra pass"]
    pairs = [(hand[i], judged[match[i]]) for i in sorted(match)]
    return c, pairs
