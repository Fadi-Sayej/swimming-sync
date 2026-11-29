import numpy as np
import pytest

from swimsync.height.score import height_score, judge_leg, knee_is_out, leg_ends


# toes to knee 90 px: the thigh is taken as 2/3 of it, 60 px (the pointed foot makes toes-to-knee
# longer than the thigh, problems #49)

def test_water_at_knee_is_half():
    assert height_score((0, 0), (0, 90), (0, 90)) == pytest.approx(0.5)


def test_water_mid_thigh_is_three_quarters():
    assert height_score((0, 0), (0, 90), (0, 120)) == pytest.approx(0.75)


def test_water_at_the_hip_is_full():
    assert height_score((0, 0), (0, 90), (0, 150)) == pytest.approx(1.0)


def test_whole_leg_out_is_capped_at_full():
    assert height_score((0, 0), (0, 90), (0, 260)) == pytest.approx(1.0)


def test_bent_leg_measures_along_the_leg():
    assert height_score((0, 0), (90, 0), (90, 30)) == pytest.approx(0.75)


def test_zero_shin_gives_no_score():
    assert height_score((5, 5), (5, 5), (5, 100)) is None


def test_knee_past_the_water_is_under():
    assert not knee_is_out((0, 0), (0, 120), (0, 100))
    assert judge_leg((0, 0), (0, 100), (0, 120), 0.9).status == "fail"


def test_knee_between_toes_and_water_is_out():
    leg = judge_leg((0, 0), (0, 120), (0, 90), 0.9)
    assert knee_is_out((0, 0), (0, 90), (0, 120))
    assert leg.status == "pass" and leg.score == pytest.approx(0.75)


def test_no_knee_found_is_a_fail():
    leg = judge_leg((0, 0), (0, 100), None, None)
    assert leg.status == "fail" and leg.knee is None


def test_no_ends_is_no_score():
    assert judge_leg(None, None, (0, 50), 0.9).status == "no score"


def test_vertical_mask_ends():
    m = np.zeros((300, 100), bool)
    m[50:250, 40:60] = True
    toes, water = leg_ends(m)
    assert toes[1] < 60 and water[1] > 240


def test_flat_leg_takes_lower_end_as_water():
    m = np.zeros((300, 400), bool)
    for x in range(50, 350):  # bar rising to the right, about 10 degrees
        y = int(200 - (x - 50) * 0.18)
        m[y - 8:y + 8, x] = True
    toes, water = leg_ends(m)
    assert water[0] < toes[0]  # the left end is lower in the image


def test_tiny_mask_gives_no_ends():
    m = np.zeros((100, 100), bool)
    m[10:15, 10:20] = True
    assert leg_ends(m) is None


from swimsync.height.score import toes_cut  # noqa: E402


def test_toes_cut_by_the_frame_edge():
    m = np.zeros((300, 100), bool)
    m[0:200, 40:60] = True  # leg runs off the top of the picture
    toes, water = leg_ends(m)
    assert toes_cut(m, toes, water)


def test_toes_inside_the_frame():
    m = np.zeros((300, 100), bool)
    m[50:250, 40:60] = True
    toes, water = leg_ends(m)
    assert not toes_cut(m, toes, water)


def test_cut_toes_still_pass_but_without_a_score():
    leg = judge_leg((0, 0), (0, 150), (0, 100), 0.9, toes_cut=True)
    assert leg.status == "pass" and leg.score is None


from swimsync.height.score import LegHeight, with_unseen_legs  # noqa: E402


def test_a_leg_not_seen_out_of_the_water_is_a_fail():
    legs = with_unseen_legs([LegHeight("pass", 0.7, (0, 0), (0, 100), (0, 150), 0.9)])
    assert [leg.status for leg in legs] == ["pass", "fail"]
    assert legs[1].toes is None and legs[1].knee is None


def test_no_leg_seen_is_two_fails():
    assert [leg.status for leg in with_unseen_legs([])] == ["fail", "fail"]


def test_legs_without_a_score_do_not_count_as_seen():
    legs = with_unseen_legs([LegHeight("no score")])
    assert [leg.status for leg in legs] == ["no score", "fail", "fail"]


def _standing_leg():
    mask = np.zeros((300, 100), bool)
    mask[20:280, 40:60] = True
    return mask


def test_a_toes_hint_at_the_bottom_names_the_lower_end_toes():
    # a swimmer standing on the deck: the feet are the lower end, the water point is at her hip
    toes, water = leg_ends(_standing_leg(), toes_hint=(50, 270))
    assert toes[1] > 250 and water[1] < 50


def test_a_water_hint_at_the_top_names_the_upper_end_water():
    toes, water = leg_ends(_standing_leg(), water_hint=(52, 30))
    assert toes[1] > 250 and water[1] < 50


def test_hints_that_agree_with_upside_down_keep_the_usual_ends():
    toes, water = leg_ends(_standing_leg(), toes_hint=(50, 25), water_hint=(50, 275))
    assert toes[1] < 50 and water[1] > 250


def test_no_hints_keep_the_lower_end_as_water():
    toes, water = leg_ends(_standing_leg())
    assert toes[1] < 50 and water[1] > 250


from swimsync.height.score import frame_legs  # noqa: E402


def test_a_pool_shot_with_no_leg_found_is_two_fails():
    assert [leg.status for leg in frame_legs([], pool_shot=True)] == ["fail", "fail"]


def test_no_pool_and_no_leg_found_means_no_swimmer_to_judge():
    # a logo screen or an empty room: no score, not two fails
    assert frame_legs([], pool_shot=False) is None
    assert frame_legs([LegHeight("no score")], pool_shot=False) is None


def test_legs_found_off_the_pool_are_judged():
    # a swimmer on the deck (Fadi, Nov 28: whole leg out), or a pool the pool-shot check misses
    # (filmed through the underwater window)
    deck = [LegHeight("pass", 1.0, (0, 300), (0, 150), (0, 0), 0.9)] * 2
    assert [leg.status for leg in frame_legs(deck, pool_shot=False)] == ["pass", "pass"]
    one = frame_legs(deck[:1], pool_shot=False, expected=2)
    assert [leg.status for leg in one] == ["pass", "fail"]
