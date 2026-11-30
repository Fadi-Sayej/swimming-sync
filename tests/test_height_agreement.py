import numpy as np

from swimsync.height.agreement import leg_agreement
from swimsync.height.score import LegHeight


def hand(status, toes=None, knee=None, water=None):
    return {"status": status, "toes": toes, "knee": knee, "water": water}


def out_leg(x):
    """A knee-out hand leg standing up at x: toes at the top, water 100 px lower."""
    return hand("knee out", (x, 0), (x, 40), (x, 100))


UNDER = hand("knee under water")


def model(status, x, dy=0):
    return LegHeight(status, toes=(x, dy), knee=(x, 40), water=(x, 100 + dy))


def test_two_legs_out_both_passed_agree():
    c, pairs = leg_agreement([out_leg(0), out_leg(200)], [model("pass", 205), model("pass", 3)])
    assert c["legs"] == 2 and c["right pass"] == 2
    assert [(h["toes"][0], m.toes[0]) for h, m in pairs] == [(0, 3), (200, 205)]


def test_a_knee_under_leg_the_model_fails_or_does_not_see_agrees():
    c, _ = leg_agreement([out_leg(0), UNDER], [model("pass", 0)])
    assert c["right pass"] == 1 and c["right fail"] == 1 and c["legs"] == 2
    c, _ = leg_agreement([out_leg(0), UNDER], [model("pass", 0), model("fail", 300)])
    assert c["right fail"] == 1


def test_the_model_passing_a_second_leg_when_hers_is_under_is_a_false_pass():
    c, _ = leg_agreement([out_leg(0), UNDER], [model("pass", 0), model("pass", 300)])
    assert c["right pass"] == 1 and c["false pass"] == 1 and c["right fail"] == 0


def test_a_knee_out_leg_with_no_model_leg_near_it_is_missed():
    # the model's leg is 50 px from the toes, more than 25% of the 100 px leg: not this leg
    c, pairs = leg_agreement([out_leg(0)], [model("pass", 50)])
    assert c["missed: not found"] == 1 and c["extra pass"] == 1 and not pairs
    assert c["legs"] == 2   # her leg, plus the leg the model passed that is not hers


def test_a_found_leg_judged_under_is_missed():
    c, pairs = leg_agreement([out_leg(0), UNDER], [model("fail", 0)])
    assert c["missed: judged under"] == 1 and c["right fail"] == 1 and len(pairs) == 1


def test_a_third_leg_passed_counts_as_a_wrong_leg():
    c, _ = leg_agreement([out_leg(0), out_leg(200)], [model("pass", 0), model("pass", 200), model("pass", 400)])
    assert c["right pass"] == 2 and c["extra pass"] == 1 and c["legs"] == 3


def test_each_model_leg_matches_one_hand_leg():
    # two legs side by side, one model leg between them: it is one of them, not both
    c, pairs = leg_agreement([out_leg(0), out_leg(10)], [model("pass", 6)])
    assert c["right pass"] == 1 and c["missed: not found"] == 1 and len(pairs) == 1
    assert pairs[0][0]["toes"][0] == 10


def test_a_leg_with_its_toes_off_the_picture_is_matched_on_the_water_point():
    toes_off = hand("knee out", None, (0, 40), (0, 100))
    c, _ = leg_agreement([toes_off], [model("pass", 0, dy=-20)])   # its water point 20 px off
    assert c["right pass"] == 1


def test_legs_too_small_to_judge_are_not_counted():
    c, _ = leg_agreement([UNDER, UNDER], [LegHeight("no score")])
    assert c["right fail"] == 2 and c["legs"] == 2 and c["extra pass"] == 0


def _mask_on(x, y1, y2, shape=(300, 600), half=8):
    m = np.zeros(shape, bool)
    m[y1:y2, max(x - half, 0):x + half] = True
    return m


def test_an_outline_on_her_leg_is_that_leg_even_when_its_end_is_off():
    # the outline lies on her leg (covers her toes, knee and water clicks) but its toes end is 50 px
    # off, more than 25% of the leg: still the model's answer for this leg
    m = LegHeight("pass", toes=(0, 50), knee=(0, 60), water=(0, 100), mask=_mask_on(0, 0, 110))
    c, pairs = leg_agreement([out_leg(0), UNDER], [m])
    assert c["right pass"] == 1 and c["right fail"] == 1 and c["extra pass"] == 0 and len(pairs) == 1


def test_an_outline_covering_only_one_click_is_not_that_leg():
    m = LegHeight("pass", toes=(0, 150), knee=(0, 180), water=(0, 250), mask=_mask_on(0, 95, 260))
    c, pairs = leg_agreement([out_leg(0)], [m])                 # covers only her water click
    assert c["missed: not found"] == 1 and c["extra pass"] == 1 and not pairs


def test_a_near_end_is_preferred_to_a_covering_outline():
    near = model("pass", 3)
    cover = LegHeight("fail", toes=(0, 60), knee=(0, 70), water=(0, 110), mask=_mask_on(0, 0, 110))
    c, pairs = leg_agreement([out_leg(0), UNDER], [cover, near])
    assert c["right pass"] == 1 and c["right fail"] == 1 and pairs[0][1] is near
