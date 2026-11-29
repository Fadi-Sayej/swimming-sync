import numpy as np
import pytest

from swimsync.height.measure import pick_knee


def person(knees):
    """COCO keypoints (17, 3) with the given (x, y, conf) at the knees (13, 14)."""
    kp = np.zeros((17, 3))
    for i, k in zip((13, 14), knees):
        kp[i] = k
    return kp


def leg_mask():
    m = np.zeros((300, 300), bool)
    m[50:250, 100:140] = True
    return m


def test_pick_knee_takes_the_surest_knee_inside_the_leg():
    people = [person([(120, 150, 0.5)]), person([(118, 160, 0.9)])]
    assert pick_knee(people, leg_mask()) == (118, 160, 0.9)


def test_pick_knee_ignores_knees_outside_the_leg():
    assert pick_knee([person([(250, 150, 0.9)])], leg_mask()) is None


def test_pick_knee_ignores_unsure_knees():
    assert pick_knee([person([(120, 150, 0.2)])], leg_mask()) is None


from swimsync.height.measure import inside_leg  # noqa: E402


def test_a_knee_on_the_other_leg_is_not_this_legs_knee():
    m = leg_mask()  # columns 100-140
    assert inside_leg((120, 150), m)
    assert not inside_leg((200, 150), m)       # the other leg, 60 px away
    assert inside_leg((150, 150), m, grow=15)  # just outside the outline: still this leg


from swimsync.height.measure import drop_repeats  # noqa: E402


def _rect_mask(x1, y1, x2, y2, h=100, w=100):
    m = np.zeros((h, w), bool)
    m[y1:y2, x1:x2] = True
    return m


def test_a_leg_outlined_twice_keeps_the_surer_outline():
    whole = ((10, 10, 30, 90), _rect_mask(10, 10, 30, 90), 0.9)
    lower_part = ((10, 50, 30, 90), _rect_mask(10, 50, 30, 90), 0.7)   # inside the whole leg
    other_leg = ((60, 10, 80, 90), _rect_mask(60, 10, 80, 90), 0.8)
    kept = drop_repeats([lower_part, whole, other_leg])
    assert [conf for _, _, conf in kept] == [0.9, 0.8]


def test_pressed_pair_and_one_of_its_legs_keeps_two_legs_when_a_single_leg_is_surer():
    pair = ((10, 10, 50, 90), _rect_mask(10, 10, 50, 90), 0.6)
    left = ((10, 10, 30, 90), _rect_mask(10, 10, 30, 90), 0.9)
    right = ((30, 10, 50, 90), _rect_mask(30, 10, 50, 90), 0.8)
    assert sorted(conf for _, _, conf in drop_repeats([pair, left, right])) == [0.8, 0.9]


def test_legs_that_only_touch_are_both_kept():
    a = ((10, 10, 32, 90), _rect_mask(10, 10, 32, 90), 0.9)
    b = ((28, 10, 50, 90), _rect_mask(28, 10, 50, 90), 0.8)   # 4 px of 22 overlap
    assert len(drop_repeats([a, b])) == 2


from swimsync.height.measure import crop_points, judge_outline  # noqa: E402


def _kps(**slots):
    kps = [[0.0, 0.0, 0.0] for _ in range(17)]
    for i, p in slots.items():
        kps[int(i[1:])] = list(p)
    return kps


def test_crop_points_reads_knee_toes_and_water_in_image_pixels():
    kps = _kps(s13=(10, 50, 0.9), s14=(12, 52, 0.4), s7=(10, 5, 0.6), s6=(11, 95, 0.7), s10=(40, 5, 0.9))
    p = crop_points(kps, 100, 200, hint_conf=0.3)
    assert p["knee"] == (110, 250, 0.9)                  # the surer knee slot, moved to the image
    assert p["toes"] == (110, 205) and p["water"] == (111, 295)


def test_crop_points_drops_unsure_ends():
    p = crop_points(_kps(s13=(10, 50, 0.9), s7=(10, 5, 0.1)), 0, 0, hint_conf=0.3)
    assert p["toes"] is None and p["water"] is None


def test_a_standing_leg_is_measured_feet_down():
    mask = np.zeros((300, 100), bool)
    mask[20:280, 40:60] = True                             # hip at the top, feet at the bottom
    leg = judge_outline(mask, {"knee": (50, 150, 0.9), "toes": (50, 275), "water": (50, 25)})
    assert leg.toes[1] > 250 and leg.water[1] < 50
    assert leg.status == "pass" and leg.score == 1.0       # whole leg out of the water


def test_the_ends_follow_the_water_point_not_the_toes_point():
    # upside down the knee model puts its toes point at the upper end too, next to the water point
    # (problems #43); only the water point names the ends
    mask = np.zeros((300, 100), bool)
    mask[20:280, 40:60] = True                             # standing: hip at the top, feet at the bottom
    leg = judge_outline(mask, {"knee": (50, 150, 0.9), "toes": (50, 20), "water": (50, 40)})
    assert leg.toes[1] > 250 and leg.water[1] < 50


def _upright_leg():
    mask = np.zeros((400, 100), bool)
    mask[20:280, 40:60] = True                             # toes at the top, water end at about y 273
    return mask


def test_the_water_end_is_the_average_of_the_outline_end_and_the_water_point():
    # the outline and the toes/water model each place the water about 6% of the leg off, and
    # their average is closer (problems #50)
    end = judge_outline(_upright_leg(), {"knee": None, "water": None}).water
    leg = judge_outline(_upright_leg(), {"knee": None, "water": (50, 300)})
    assert leg.water[1] == pytest.approx((end[1] + 300) / 2)


def test_a_water_point_far_from_the_outline_end_is_not_averaged_in():
    end = judge_outline(_upright_leg(), {"knee": None, "water": None}).water
    leg = judge_outline(_upright_leg(), {"knee": None, "water": (50, 190)})   # a third of the leg up
    assert leg.water == pytest.approx(end)


class _Boxes:
    conf = np.array([0.9])

    def __len__(self):
        return 1


class _Model:
    """Stands in for a YOLO pose model: the same 17 points (crop pixels) for every crop."""

    def __init__(self, kps):
        self.kps = np.array([kps], float)
        self.seen = []

    def predict(self, crop, **kw):
        self.seen.append(crop.copy())
        r = type("R", (), {})()
        r.boxes, r.keypoints = _Boxes(), type("K", (), {"data": self.kps})()
        return [r]


def test_knee_from_the_knee_model_and_the_water_end_from_the_ends_model():
    from swimsync.height.measure import OurKnees

    knee_model = _Model(_kps(s13=(20, 40, 0.9), s5=(5, 5, 0.9)))           # its water point is ignored
    ends_model = _Model(_kps(s13=(90, 90, 0.9), s7=(20, 10, 0.6), s5=(20, 70, 0.8)))
    finder = OurKnees(knee_model, ends_weights=ends_model)
    mask = np.zeros((100, 100), bool)
    mask[0:100, 10:30] = True
    (p,) = finder.points(np.zeros((100, 100, 3), np.uint8), [((10, 0, 30, 100), mask)])
    assert p["knee"] == (20, 40, 0.9)                     # leg_crop of this box starts at (0, 0)
    assert p["water"] == (20, 70) and p["toes"] == (20, 10)


def test_without_an_ends_model_the_knee_model_gives_every_point():
    from swimsync.height.measure import OurKnees

    finder = OurKnees(_Model(_kps(s13=(20, 40, 0.9), s5=(20, 70, 0.8))), ends_weights=None)
    mask = np.zeros((100, 100), bool)
    mask[0:100, 10:30] = True
    (p,) = finder.points(np.zeros((100, 100, 3), np.uint8), [((10, 0, 30, 100), mask)])
    assert p["knee"] == (20, 40, 0.9) and p["water"] == (20, 70)


def _rows_image():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :, 0] = np.arange(100)[:, None]                  # each row its own value: shows a flip
    return img


def test_a_leg_pointing_down_is_turned_feet_up_for_the_knee_model():
    from swimsync.height.measure import OurKnees

    knee_model = _Model(_kps(s13=(20, 40, 0.9)))            # always sees its knee at y 40 of the crop
    ends_model = _Model(_kps(s5=(20, 10, 0.8)))             # water point at the top: she is standing
    finder = OurKnees(knee_model, ends_weights=ends_model)
    mask = np.zeros((100, 100), bool)
    mask[0:100, 10:30] = True
    (p,) = finder.points(_rows_image(), [((10, 0, 30, 100), mask)])
    assert knee_model.seen[0][0, 0, 0] == 99                # the knee model got the crop upside down
    assert p["knee"] == (20, 60, 0.9)                       # its knee turned back: 100 - 40
    assert p["water"] == (20, 10)


def test_a_leg_pointing_up_goes_to_the_knee_model_as_it_is():
    from swimsync.height.measure import OurKnees

    knee_model = _Model(_kps(s13=(20, 40, 0.9)))
    finder = OurKnees(knee_model, ends_weights=_Model(_kps(s5=(20, 90, 0.8))))   # water at the bottom
    mask = np.zeros((100, 100), bool)
    mask[0:100, 10:30] = True
    (p,) = finder.points(_rows_image(), [((10, 0, 30, 100), mask)])
    assert knee_model.seen[0][0, 0, 0] == 0
    assert p["knee"] == (20, 40, 0.9)
