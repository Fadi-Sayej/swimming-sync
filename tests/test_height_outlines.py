import numpy as np

from swimsync.dataset.height_outlines import leg_only_lines, leg_prompt, outline_ok, usable_legs


def _pt(name, x, y, w=1000, h=500):
    return {"type": "keypointlabels", "original_width": w, "original_height": h,
            "value": {"x": 100 * x / w, "y": 100 * y / h, "keypointlabels": [name]}}


def _ans(leg, answer):
    return {"type": "choices", "from_name": leg, "value": {"choices": [answer]}}


def test_leg_only_lines_drop_the_arms():
    text = "0 0.1 0.1 0.2 0.2 0.3 0.1\n1 0.5 0.5 0.6 0.6 0.7 0.5\n0 0.8 0.8 0.9 0.9 0.95 0.8"
    assert leg_only_lines(text) == ["0 0.1 0.1 0.2 0.2 0.3 0.1", "0 0.8 0.8 0.9 0.9 0.95 0.8"]


def test_leg_prompt_box_holds_the_clicks_padded():
    box, points, labels = leg_prompt(((100, 50), (120, 150), (100, 250)), [], 1000, 500)
    x1, y1, x2, y2 = box
    assert x1 < 100 and y1 < 50 and x2 > 120 and y2 > 250   # padded beyond every click
    assert (x1, y1) == (76, 26) and (x2, y2) == (144, 274)   # 12% of the 200 px leg
    assert labels == [1] * len(points)


def test_leg_prompt_keeps_the_end_points_on_the_leg():
    # toes and water clicks sit on the leg's ends: the prompt points move 5% inward
    _, points, _ = leg_prompt(((100, 0), None, (100, 200)), [], 1000, 500)
    assert (100, 10) in points and (100, 190) in points
    assert (100, 100) in points                               # middle of the leg


def test_leg_prompt_marks_the_other_legs_toes_and_knee_as_not_this_leg():
    other = ((400, 50), (410, 150), (420, 250))
    _, points, labels = leg_prompt(((100, 50), (120, 150), (100, 250)), [other], 1000, 500)
    assert [p for p, lab in zip(points, labels) if lab == 0] == [(400, 50), (410, 150)]


def test_outline_ok_needs_the_clicks_inside_and_little_spill():
    mask = np.zeros((300, 300), bool)
    mask[40:260, 90:130] = True
    box = (80, 30, 140, 270)
    assert outline_ok(mask, [(100, 60), (110, 150), (100, 240)], box)
    assert not outline_ok(mask, [(100, 60), (200, 150)], box)            # a click off the outline
    spill = mask.copy()
    spill[40:260, 130:300] = True                                         # SAM took the water too
    assert not outline_ok(spill, [(100, 60), (110, 150)], box)
    assert not outline_ok(np.zeros((300, 300), bool), [(100, 60)], box)


def test_usable_legs_skip_frames_with_pressed_or_unusable_legs():
    out = [_pt("1 toes", 100, 50), _pt("1 knee", 120, 150), _pt("1 water", 140, 250), _ans("leg1", "knee out")]
    assert usable_legs(out + [_ans("leg2", "not out of the water")]) == [((100, 50), (120, 150), (140, 250))]
    assert usable_legs(out + [_ans("leg2", "pressed to leg 1")]) is None
    no_toes = [_pt("2 water", 420, 200), _ans("leg2", "knee out")]     # toes off the picture
    assert usable_legs(out + no_toes) is None
    assert usable_legs(out) is None                                     # leg 2 not answered


from swimsync.dataset.height_outlines import clip_at_water  # noqa: E402


def test_clip_at_water_cuts_the_leg_under_the_water_click():
    mask = np.zeros((300, 100), bool)
    mask[0:300, 40:60] = True                          # SAM also took the leg seen under the water
    clipped = clip_at_water(mask, (50, 0), (50, 200))
    assert clipped[:200].sum() == mask[:200].sum()     # above the water: kept
    assert not clipped[205:].any()                     # past the water click (plus 1%): gone
