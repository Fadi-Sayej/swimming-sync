# Leg height (milestone 3): results

Goal and score: `docs/superpowers/specs/2026-11-24-leg-height-design.md`. Plan:
`docs/superpowers/plans/2026-11-24-leg-height.md`.

## Ready-made knees, 2026-11-24

`python experiments/height/knee_check.py`. Existing labels only: the knee clicks of "M2 keypoints -
test" and the hand-drawn leg boxes of the 4-class test set (114 leg boxes, 105 knees clicked; a
leg box "has its knee out" when a hand knee click is inside it). yolo11m-pose, knees with
confidence >= 0.3, sides ignored.

| | Full frame | Zoomed on the legs |
|---|---|---|
| Knee out / not, agrees with the hand labels | 66 / 114 (58%) | 56 / 114 (49%) |
| Model knee within 10% of the leg's size from the hand knee | 22 / 105 (21%) | 16 / 105 (15%) |
| Within 20% | 37 / 105 (35%) | 39 / 105 (37%) |

**Reading:** the ready-made knees are far too weak for the leg height score (the bar was 80%
within 20% and 85% agreement): on legs-only frames the pose model invents a body and puts its
knees in the wrong place, as it did for leg sides. **We train our own knee model (plan Task 8)**,
starting from the 192 frames with hand knee clicks in "M2 keypoints - train".

## Our knee model, 2026-11-24

Training crops: one per hand-drawn leg box of the 192 "M2 keypoints - train" frames (239 train +
50 val crops, padded 30%), the knee clicked inside the box or none (`python -m
swimsync.dataset.export_knees`). Same check as above (114 test leg boxes, 105 knees).

| Knee finder | Knee within 10% | Within 20% | Knee out / not agrees |
|---|---|---|---|
| Ready-made, full frame | 21% | 35% | 58% |
| Ours, 1 keypoint (YOLO11s-pose, `knees`) | 7% | 24% | 72% |
| **Ours, 17-point layout** (YOLO11m-pose, low rate, `knees17`) | **48%** | **76%** | **76%** |

- One keypoint: the point part of the model starts from scratch, and with 239 crops it learns
  "the middle of the box" (the knee sits mid-shin on almost every crop).
- Keeping the ready-made model's 17-point layout (knee, ankle, hip put in both side slots, sides
  don't matter) keeps what it knows about knees, and a 10x lower learning rate
  (`optimizer=AdamW lr0=0.0002`, 60 rounds) keeps it from being wiped: knees within 20% go from 35%
  to 76%. This is the knee finder now (`OurKnees` default).
- It says "knee out" on 19 legs where none was clicked (94 vs 83): too eager; the confidence cut
  (0.5) gets checked on the new leg-height labels.

```bash
.venv/bin/yolo pose train data=data/raw/datasets/m3_knees17/data.yaml model=yolo11m-pose.pt imgsz=384 \
  epochs=60 patience=20 batch=16 fliplr=0.5 flipud=0.5 optimizer=AdamW lr0=0.0002 seed=0 device=mps \
  project=$PWD/experiments/limbs/output name=knees17
```

## Leg height on the test frames, 2026-11-25

`python experiments/height/height_eval.py --knees ours` against "M3 leg height - test" (85 of 91
frames labeled: 61 test frames from the 4 test videos + 30 phone-video frames; 4 skipped as not a
pool shot by the CLIP check, `MIN_POOL = 0.7`). Raw output: `experiments/height/output/eval_ours.txt`.

**Each leg you clicked** (toes/knee/water), matched to the nearest leg the outline model found:

| | New pools | Budapest | Phone videos |
|---|---|---|---|
| Legs out of the water (with points) | 45 | 18 | 15 |
| Found by the outline model | 35 (78%) | 17 | 14 |
| Knee out / under agrees with you | **29 / 35 (83%)** | 12 / 17 (71%) | **13 / 14 (93%)** |
| (same with the ready-made knees) | 16 / 35 (46%) | 6 / 17 (35%) | 7 / 14 (50%) |
| Score difference when both say knee out | 7.5 points (22 legs) | 3.4 (9) | 4.7 (9) |
| Toes within 20% of the leg | 96% | 100% | 100% |
| Water point within 20% | 91% | 94% | 93% |
| Knee within 20% | 76% | 100% | 93% |

All the mistakes on these legs are false FAILs (knee out by hand, under by the model); all the
hand FAILs were answered without points (legs under water, or knee under with only shins up), so
false passes only show per frame:

**Per frame, number of legs passing agrees with you: 36 of 81 frames (44%)** (a leg not seen out
of the water counts as FAIL). Why the others disagree (`scratchpad` diagnosis):
- 21 frames: the model passes a leg you failed. Mostly legs standing at about knee height: the
  shins are up, the knee just under the surface, and the knee model puts a knee just above the
  waterline. Twice the "leg" is an arm next to her head.
- 15 frames: the model finds one leg where you clicked two (legs pressed together become one
  outline; the second leg then counts as FAIL). This is the open "legs pressed together" question.

**Tried, no help:** a higher knee-confidence cut (0.5 to 0.95) or requiring the knee to sit further
above the water (5% to 45% of the leg): every setting trades false passes for false fails; chosen on
half the frames, the other half scores 62% / 39% (cut) and 62% / 39% (position). The model's knee
sits at the same place on passed and failed legs (median 84% vs 89% of the way from toes to water):
the boundary (water at knee height) is exactly where most of these legs are.

**Reading:** where a knee is clearly out, the model finds it and the percentage is within ~3-8
points of yours; the phone videos are as good as the broadcasts. What fails is the boundary case
(water at the knee), which needs training examples of it: legs with the knee just under the
surface. Next: label such frames from the training videos (Fri/Sat) and retrain the knee model.

### Knee on the wrong leg, 2026-11-25

In the phone videos both legs' lines sometimes met at one knee: the crop around one leg also shows
the other, and our knee model took that leg's knee. A knee now counts only on its own leg (inside
its outline grown by 5% of the leg, at least 15 px; `measure.inside_leg`). Same test frames:
knee out / under 83% / 71% / 86% (new pools / Budapest / phone; one phone leg fewer), per frame 36 of
81 as before. A 15 px margin alone cost Budapest 71% -> 65% (the knee sits at the outline's edge).

### Next: labels at the boundary

"M3 leg height - train" (`python -m swimsync.dataset.height_labels train`): 215 frames from the 18
training videos (about 8 per video near the boundary: the model FAILs a leg or puts the knee in
the last 30% before the water), pre-filled with the model's points and answers.

## Knee model retrained on Fadi's boundary labels, 2026-11-28

Fadi checked and submitted 178 of the 215 frames (Claude pre-filled them; 37 skipped as unsure).
Usable legs: 160 "knee out" with the knee clicked, 65 "knee under water" (`python -m
swimsync.dataset.export_knees height`). Each is cropped around the outline model's leg box that holds
its toes and water points (as when the knee model runs), or around the clicks if the model missed it.

- `knees17b`: the 289 M2 knee crops + these 225 legs.
- `knees17c`: the same + 47 "no leg here" crops (`export_knees height noleg`): the outline model's
  other boxes on frames where Fadi accounted for every leg: arms, hands, bodies, legs under water.

Same training as `knees17` (yolo11m-pose, 17-point layout, `optimizer=AdamW lr0=0.0002`, 60 rounds,
`name=knees17b` / `knees17c`). Checked on the same test frames (raw output:
`experiments/height/output/eval_knees17*.txt`, `knee_check_17c.txt`):

| | `knees17` | `knees17b` | **`knees17c`** |
|---|---|---|---|
| Per frame, legs passing / failing agree | 36 / 81 | 38 / 81 | **39 / 81** |
| ... new pools / Budapest / phone | 20/42, 8/17, 8/22 | 23/42, 6/17, 9/22 | 25/42, 5/17, 9/22 |
| Frames where the model passes a leg Fadi failed | 23 | 22 | **20** |
| Per leg, knee out / under agrees (new pools / Budapest / phone) | 29/35, 12/17, 12/14 | 29/35, 12/17, 11/14 | 31/35, 10/17, 11/14 |
| Score difference when both say knee out (new pools / Budapest / phone) | 7.5 / 3.4 / 4.7 | 5.8 / 2.8 / 3.6 | 4.7 / 3.4 / 4.3 |
| Knee check (114 M2 test legs): knee out / not agrees | 76% | 78% | **82%** |
| ... knee within 10% / 20% of the leg | 48% / 76% | 60% / 83% | 56% / 85% |

**Reading:** the new labels mostly made the knee more accurate; pass/fail per frame moved a little
(36 -> 39 of 81). `knees17c` is now the default (`OurKnees`); Budapest (close-ups, 17 frames) lost 2 legs
and 3 frames, new pools gained 2 legs and 5 frames. The frames where the model passes a leg Fadi
failed (22 with `knees17b`) are: 8 not a leg (an arm, a body flat at the surface, a far swimmer),
6 a knee at the waterline, 4 legs pressed together (counted as one leg by hand, two by the model:
the open question for Assaf), 3 an extra "leg" from the outline model, 1 the same leg found twice.
So the outline model's arms-as-legs now cost about as much as the knee itself.

Videos re-rendered with `knees17c` (`height_video.py`, and `--video data/raw/phone/bWPW03Z_pHw.mp4`
/ `voraAnhHc10.mp4 --start 40 --seconds 12`).

### Three legs: one leg outlined twice, 2026-11-28

The videos sometimes showed 3 legs. In the 6 clips (every 2nd frame, 756 frames) 49 frames had 3 or
more legs; in 48 of them two outlines overlap: the same leg outlined twice (whole leg + lower part)
or a pressed pair plus one of its legs. YOLO's own repeat check needs boxes overlapping 0.7. Now a leg
mostly inside a surer leg's outline is dropped (`measure.drop_repeats`): 49 -> 1 frame with 3+ legs.

Same test frames, `knees17c` (raw output `experiments/height/output/eval_knees17c_norepeat.txt`):

| | New pools | Budapest | Phone | All |
|---|---|---|---|---|
| Per frame, legs passing / failing agree | 28/42 (was 25) | 7/17 (5) | 11/22 (9) | **46/81 (57%)** (39) |
| Frames where the model passes a leg Fadi failed | 5 | 3 | 7 | 15 (20) |
| Per leg, knee out / under agrees | 31/35 | 10/17 | 11/14 | 52/66 (79%) |

**Why the other 35 frames disagree** (one frame can have several causes):

| Cause | Frames | What it needs |
|---|---|---|
| The model passes something Fadi didn't click: an arm, a body, or a leg Fadi failed | 12 | a better outline model (arms vs legs); no rule found (problems #39) |
| Knee out by hand, the model says under: 10 legs with the knee placed at or past the water (a few pixels; Budapest close-ups), 4 with no knee | 10 | the half-knee rule (Assaf), more boundary labels |
| Legs pressed together: 6 labeled "pressed", 3 labeled as two touching legs that the outline model sees as one | 9 | Assaf's answer on pressed legs |
| The outline model missed a leg that is out (one bent leg next to a straight one) | 6 | a better outline model |

## Outline model trained on the leg height frames, 2026-11-28

The outline model (`seg_b3`) had only seen the milestone 2 frames (leg/arm boxes), never a leg height
or phone frame (problems #40). New model `seg_m3`: YOLO11s-seg, legs only, 960 px, 100 rounds. It was
trained on the milestone 2 leg outlines plus 109 of Fadi's "M3 leg height - train" frames (141 legs;
29 more frames held back to check it).
SAM 2 outlined each leg from his clicks and cut it at his water click (`dataset/height_outlines.py`).
Arms and bodies on those frames count as "not a leg". Knees still from `knees17c`.

Raw output: `experiments/height/output/eval_seg_m3.txt` (upright), `eval_seg_m3_flip.txt` (upside down).

| | New pools | Budapest | Phone | All |
|---|---|---|---|---|
| Per frame, legs passing / failing agree | 29/42 (was 28) | 8/17 (7) | 15/22 (11) | **52/81 (64%)** (46) |
| Frames where the model passes a leg Fadi failed | 3 | 3 | 2 | **8** (15) |
| Frames where it passes fewer legs than Fadi | 7 | 6 | 5 | 18 (19) |
| Legs found by the outline model | 34/45 | 16/18 | 11/15 | 61/78 (66) |

Against Fadi's clicks (legs the outline model found):

| | Test, old (`seg_b3`) | Test, `seg_m3` | Train-val, `seg_m3` (29 legs it never saw) |
|---|---|---|---|
| Water end error, median share of the leg | 5.9% | **5.0%** | 1.4% |
| ... more than 10% off | 31% | **20%** | 10% |
| Knee error, median | 6.8% | 5.9% | 4.1% |

**Reading:** most of the gain is arms and bodies no longer taken as legs (false passes 15 -> 8 frames,
phone frames 7 -> 2). It finds 5 fewer legs (phone 14 -> 11), so those legs count as FAIL. The water
end is better but test frames are still off 3x more than train-val frames, so new kinds of frames
still cost. The 80 phone training frames being labeled are meant for that.

**Upside down** (every test frame and its points turned over, `--flip`): 42/81 frames, outline legs
matched 1 of 78. Without the toes / water points from the knee model the lower end is taken as the
water, so every upside-down leg is measured from the wrong end. That's what `knees17d` is for.

## Standing or upside down: which end of the leg is the water, 2026-11-28

Fadi's ruling (Nov 28): a swimmer standing on the deck counts as whole leg out (100%). Her legs
point down there, so "the water is the lower end of the outline" names the ends the wrong way
round. Test for this: every test frame and its hand points turned upside down (`--flip`).

1. **Knee model with toes and water points.** `knees17d` (water point in the COCO wrist slots):
   the water point never learned and sat on the toes (problems #41). `knees17e` (water in the
   shoulder slots): water point off by 7% of the leg upright, 6% upside down. Its toes point works
   only upright (#43), and its knee is worse than `knees17c`'s.
2. **Knee from `knees17c`, water point from `knees17e`** (`OurKnees(ends_weights=...)`). The end
   nearer the water point is the water: right on 49 of 50 upright test legs and 40 of 42 upside
   down ("lower end": 1 of 42). Pass/fail doesn't depend on which end is which, so it only fixes the %.
3. **Legs pointing down are turned over for the knee model** (`measure.feet_down`): `knees17c`
   finds knees worse on legs pointing down, so it always sees the leg feet up.

All 85 labeled test frames (4 more than before: the pool-shot check no longer skips a frame with a
leg found, problems #42), outline model `seg_m3`. Raw output: `experiments/height/output/eval85_*.txt`.

| | Upright | Upside down |
|---|---|---|
| `knees17c` alone | 53/85 | 42/85 |
| `knees17e` alone | 48/85 (false passes 17 frames) | 47/85 |
| knee `knees17c` + water end `knees17e` | 53/85 | 42/85 (% now measured: 48 legs, was 1) |
| + legs pointing down turned over (**now the default**) | **53/85** (false passes 8) | **48/85** |

Upside down the knee is now about as close as upright (within 10% of the leg: phone 86%, Budapest
93%, new pools 68%). What still costs upside down is the outline model: on new pools it finds 23 of
45 legs (36 upright). It was trained without upside-down copies (`flipud 0`); the next retrain
(with the phone frames) tries `flipud 0.5`.

## Retrained with the phone frames, 2026-11-29

Fadi labeled 68 of the 80 phone/handheld training frames (12 too blurry, left out). Before
training, every labeled training leg was checked (problems #44): 4 legs from the model's
pre-fill had the toes and water swapped on swimmers standing or diving in from the deck, and
Fadi fixed them. Training sets now: outline frames 138 -> 206; knee crops from Fadi's legs 286;
"no leg here" crops 60 (from `seg_m3` and the older `seg_b3`; a bystander's legs left out).

Knee models, same recipe as before (60 epochs, flips up/down and left/right), on the 85 test frames
with outline model `seg_m3`:

| Knee / toes-water models | Upright | Upside down |
|---|---|---|
| `knees17c` + `knees17e` (before) | 53/85 (false passes 8) | 48/85 |
| `knees17f` + `knees17g` (both retrained) | 50/85 (false passes 12) | 47/85 |
| `knees17c` + `knees17g` (**now the default**) | **53/85** (false passes 8) | **49/85** |

The retrained knee model (`knees17f`) changes only 5 frames (1 fixed, 4 broken, all at the
boundary: knee right at the water, or a knee given to a leg under it). That is as much as two
trainings differ, so the extra labels didn't move it; `knees17c` stays. The retrained toes/water
model (`knees17g`) is at least as good and is the only one trained on swimmers standing on the deck.

Outline model, same recipe as `seg_m3` (100 epochs, 960 px), now with the 68 phone frames
(206 frames with legs; 232 of 527 training frames have no leg). Knees: the defaults above
(`knees17c` + `knees17g`).

| Outline model | Upright | Upside down | Legs found (upright / upside down) |
|---|---|---|---|
| `seg_m3` (before, **stays the default**) | **53/85** (false passes 8) | **49/85** | 64/82, 49/78 |
| `seg_m4` (+ phone frames) | 47/85 (false passes 14) | 51/85 | 68/83, 56/83 |
| `seg_m4f` (+ phone frames, upside-down copies `flipud 0.5`) | 45/85 (false passes 20) | 42/85 | 69/83, 67/83 |

Both new models find more legs, most of all upside down (`seg_m4f`: 67 of 83 against 49), but
they also take more things that aren't legs for legs, and those get passed. Frame by frame against
`seg_m3` (each changed frame looked at):

- `seg_m4`: 6 frames fixed, 10 broken. Broken: an arm, a hip, a foot split off as a 3rd leg (3);
  a shin out with the knee under, now found, gets a knee mid-shin from the knee model (3); a
  knee just above the water judged under because the leg box moved a few pixels (4).
- `seg_m4f`: 6 fixed, 14 broken; 9 of the 14 are frames with both knees under where it outlines
  something else and passes it: a black stripe on the pool wall, arms, a leg seen under the
  water, small specks.

The upside-down copies teach "a leg-shaped thing pointing any way is a leg", so it accepts more
non-legs. Without them the changes are about as many as two trainings differ (16 of 85 frames
flip). `seg_m3` stays.

## A shin with its knee under water gets no knee, 2026-11-29

The knee model put a knee on shins whose knee is under water. On its check crops (never trained
on), 15 of 35 such shins got a knee at the 0.5 cut-off (median sureness 0.45, real knees 0.83).
The cause is in training: "is this point visible" is averaged over all 17 point slots, the knee
fills 2 of them (the other 15 are always empty and easy), and it weighs 1 against 12 for placing
the points. `knees17h`: same data and recipe as `knees17f`, with that weight at 8 (`kobj=8`).

Check crops (114: 67 knee visible, 35 shin only, 12 not a leg), knee kept / right:

| Knee model | Cut-off | Visible kept | Shin given a knee | Right |
|---|---|---|---|---|
| `knees17c` (before) | 0.5 | 65/67 | 15/35 | 89 |
| `knees17c` | 0.7 (its best) | 59/67 | 5/35 | 94 |
| `knees17f` (new data, weight 1) | 0.5 | 62/67 | 9/35 | 93 |
| `knees17h` (weight 8) | 0.5 | 62/67 | 6/35 | 96 |
| `knees17h` (**now the default**) | **0.6** (its best) | 61/67 | **4/35** | **98** |

The 85 test frames (toes/water model `knees17g`, frames agreeing / frames with a false pass):

| Setup | Upright | Upside down |
|---|---|---|
| `knees17c` 0.5, outline `seg_m3` (before) | 53 (8) | 49 (9) |
| `knees17c` 0.7, `seg_m3` | 49 (4) | 42 (7) |
| `knees17h` 0.5, `seg_m3` | 50 (10) | 49 (9) |
| `knees17h` 0.6, `seg_m3` (**now the default**) | **52 (7)** | **50 (7)** |
| `knees17h` 0.6, `seg_m4` | 50 (13) | 54 (10) |
| knee averaged from `knees17c` and `knees17h`, `seg_m3` | 53 (9) | 50 (10) |

Against the old default, 11 test frames change (5 fixed, 6 broken). Fixed: two frames with a
shin up and the knee under (doha 123, budapest 145) and three with a knee now found. Broken: 5
knee-out legs with the knee just above the water now judged under, 1 shin with the knee at the
water. What's left is mostly the knee right at the waterline, both ways: the rule compares the
knee point with the outline's water end, each off by about 5% of the leg.

Also tried: a separate yes/no model "is the knee out" on the same crops (`yolo11s-cls`): 68% right
on the check crops, below the knee model's 86%. Running the knee model at its training size
(384 px, not 320): no closer knee (median 5.4% vs 4.9% of the leg box), so left at 320.

## Score formula: a leg out to the hip now scores 100%, 2026-11-29

The formula took the hidden thigh as long as toes-to-knee, but toes-to-knee includes the pointed
foot: the thigh is only about 2/3 of it. A leg out to the hip scored about 80-85%, never 100%
(with Fadi's own clicks, none of the 64 knee-out test legs reached 100%). Now the thigh is
2/3 of toes-to-knee (problems #49). Pass/fail is unchanged (52 and 50 of 85 test frames).

| Model % vs Fadi's clicks (same formula), knee out by both | Upright | Upside down |
|---|---|---|
| Thigh = toes-to-knee (before) | mean 3.4 points (34 legs) | 4.9 (28 legs) |
| Thigh = 2/3 of toes-to-knee (**now**) | mean 4.4 points | 6.8 |

The gap grows because the thigh's 50 points now span a shorter length, so the same knee or
water error counts 1.5 times more.

## Where the leg enters the water: two estimates averaged, 2026-11-29

The outline's end and the toes/water model's water point each place the water about 6% of the
leg from Fadi's click (median 6.0% and 5.7% on the upright test legs). Now the water end is their
average, when the point is within 1/4 of the leg of the outline's end (problems #50).

| 85 test frames | Before | Averaged |
|---|---|---|
| Frames agreeing, upright | 52 (false passes 7) | **54** (6) |
| Frames agreeing, upside down | 50 (7) | **51** (7) |
| Water within 10% of the leg, upright | 74% | **78%** |
| Water within 10% of the leg, upside down | 61% | **67%** |
| Knee-out legs passed (of those found), upright | 49/64 | 50/64 |

Also looked at: the 19 knee-out test legs the model "misses". 4 are found but miss the test's
match by a few pixels, 4 are outlines that stop short of the water, 11 are not found (legs against
an advertising board 5, tangled or flat 3, far swimmer 2, deck 1).

## Experiment: one whole-frame "leg pose" model instead of the outline model, 2026-11-29

One YOLO11s-pose model on the whole frame: a box per leg with its toes, knee and water points (the
17-slot layout of the knee models), trained on Fadi's clicks only (150 frames, 179 legs; each leg's
box from its SAM outline; `kobj=8`, `flipud 0`, 100 epochs, `legpose_a`). The milestone 2 frames
the outline model also learns from have no toes or water clicks, so they can't be used. Knee
cut-off 0.5 (its best on its 42 check legs: 33 right).

| 85 test frames | Now (outline + knee models) | Leg pose alone | Leg pose + `knees17h` on its boxes |
|---|---|---|---|
| Frames agreeing, upright | **54** (false passes 6) | 39 (26) | 42 (14) |
| Knee-out legs found, upright | 64/82 | 68/83 | 68/83 |
| Frames agreeing, upside down | **51** | 34 | 38 |
| Legs found, upside down | 48/78 | 2/83 | 2/83 |

It finds a few more legs upright, but: the same leg is often boxed 2-3 times (with outlines a
repeat is dropped, `measure.drop_repeats`; nested boxes overlap too little for YOLO's own check),
black stripes on the pool wall are taken for legs, its own knee is given to half the knee-under
check legs (7 of 14), and upside down it finds almost no legs. The outline model stays. To give it
a fair chance it would need the milestone 2 legs with toes and water points, a repeat check on
boxes, and upside-down copies.

## Assaf's measure: pass/fail agreement per leg, pressed frames not scored, 2026-12-01

Assaf (email, Nov 30, 22:00): report **pass/fail agreement per leg** with the hand labels on frames
the model never saw, and the **mean error of the % when the knee is out**; a first target of
**about 90%** agreement. Frames with the legs pressed together are **not scored for now**: counted
and reported on their own. (`height_eval.py` now reports this first; per-frame agreement second.)

**Pressed together:** 12 of 85 test frames (14%: phone 3 of 24, Budapest 2 of 17, new pools 7 of
44), 39 of 246 training frames (16%). If they were scored as one leg, the model would be right on
5 of the 12.

**How a leg is judged** (`swimsync.height.agreement`): each of her knee-out legs is matched to one
model leg, by its toes (water point when the toes are off the picture) within 1/4 of the leg, or
else to an outline lying on it (covering at least 2 of her clicks). Her knee-under legs have no
clicks: they are paired with the model's other legs by count. A leg the model doesn't see is a
FAIL (whole leg under). A leg the model passes that isn't hers (an arm, the same leg twice) counts
as one more leg, judged wrong.

| 73 test frames (pressed left out) | Upright | Upside down |
|---|---|---|
| **Per leg: pass/fail agrees** | **115 of 147 (78%)** | 104 of 148 (70%) |
| Per frame: every leg right | 50 of 73 (68%) | 46 of 73 (63%) |
| % off when both say knee out | 4.8 points (30 legs) | 8.5 points (25 legs) |
| Phone videos / Budapest / new pools, per leg | 79% / 71% / 81% | |

The first version of the matching gave 110 of 150 (73%). It had two flaws: one model leg could be
matched to both of her legs, and close-ups with the toes off the picture were matched within 1/4 of
2 x knee-to-water (tiny when the knee is near the water), so a leg found and passed counted as
"not found" and as "a leg that isn't hers" (problems #51).

**The 32 wrong legs, upright:**

| Why | Legs | Fix |
|---|---|---|
| Knee-out leg with no outline on it | 11 | training frames of the kinds missed (ad boards, tangled / flat legs, far swimmers) |
| Outline covers only one of her clicks | 4 | same |
| Two legs in one outline | 2 | same |
| Found, but no knee found | 7 | knee model |
| Found, knee placed below the water | 2 | knee model |
| Knee-under leg passed | 5 | knee model / arms |
| A leg that isn't hers passed | 1 | arms as their own class |

**Cut-offs don't close the gap** (outline model cut-off x knee cut-off, per leg, upright; the models
run once and every cut-off is replayed):

| Outline cut-off | knee 0.4 | knee 0.6 (now) | knee 0.7 |
|---|---|---|---|
| 0.10 | 114/149 | 114/148 | 110/148 |
| 0.25 (now) | 115/148 | **115/147** | 111/147 |
| 0.35 | 116/148 | 116/147 | 112/147 |
| 0.25, pictures at 1280 px | 109/147 | 108/147 | 103/147 |

Upside down the best is 109/149 (cut-offs 0.10 / 0.4) vs 104/148 now. Defaults unchanged.

**The retrained outline models, again** (problems #46), now per leg, cut-offs 0.25 / 0.6:

| Outline model | Upright | Upside down | Not found / found but judged under, upright |
|---|---|---|---|
| `seg_m3` (now) | **115/147 (78%)** | 104/148 (70%) | 17 / 9 |
| `seg_m4` (+ phone frames) | 109/149 (73%) | 110/150 (73%) | 10 / 16 |
| `seg_m4f` (+ upside-down copies) | 113/151 (75%) | 110/150 (73%) | 12 / 12 |

They find 5-7 more legs, but on most of them the knee model finds no knee, and they pass more legs
that aren't hers. `seg_m3` stays. Reaching 90% needs the outline and knee models better together:
more training legs of the kinds missed, and bigger models trained on the college GPU (the medium
outline model only fits 3 images per step on the Mac, Nov 12).
