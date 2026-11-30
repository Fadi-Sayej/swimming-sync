# Problems and fixes

One entry per problem: what went wrong, why, how we fixed it. Newest at the bottom.

## Setup

### 1. Python too old (2026-10-30)
- **Problem:** The Mac's system Python is 3.9; the project needs 3.10+.
- **Fix:** Built `.venv` from Miniconda's Python 3.13 (`~/miniconda3/bin/python3 -m venv .venv`).

### 2. yt-dlp not installed (2026-10-30)
- **Problem:** `yt-dlp` command not found.
- **Fix:** Installed it inside the venv (`pip install yt-dlp`).
- **Note:** It warns about a missing JavaScript runtime and ffmpeg. The download still worked (1080p, 25 fps).

## Milestone 1: waterline and % above water

Video: Worlds 2025 Singapore solo, underwater side camera that pans sideways (`data/raw/solo.mp4`).

### 3. Waterline found on the blue wall, not the water (2026-10-30)
- **Problem:** Auto waterline came out at y≈170 px instead of y≈420 px. The swimmer looked 100% underwater in every frame.
- **Why:** The detector took the *first* blue area from the top of each column. The dark-blue wall behind the judges is also blue.
- **Fix:** Take the start of the *tallest* blue area in each column instead (that is the pool).
- **Result:** Line now at y≈422 px; 90% of frames within 417–426 px.

### 4. Waterline tilted by blue ad banners (2026-10-30)
- **Problem:** Some frames gave a tilted line (up to ~120 px difference left to right).
- **Why:** Navy banners (SONY, World Aquatics) touch the water, so in those columns the "water" starts too high. The old line fit let them pull the line.
- **Fix:** RANSAC line fit: keep only the columns that agree with each other and ignore the rest.

### 5. Judges/spectators measured instead of the swimmer (2026-10-30)
- **Problem:** "% of body above water" jumped to 100% in 1,434 frames, so the average came out at 50% instead of ~23%.
- **Why:** The script picked the biggest person in the frame. When the model missed the swimmer underwater, the biggest person was a judge or spectator above the water.
- **Fix:** Pick the biggest person whose box reaches *below* the waterline. If none, the frame counts as "swimmer not found".
- **Result:** 100% frames went from 1,434 to 5. Body-mask average is now 23.2%, which agrees with the keypoint average (22.5%).

### 8. Labeling tool: pressing `n` did nothing (2026-11-02)
- **Problem:** Clicks worked in the labeling window, but `n` (next) did nothing, so no labels were saved.
- **Why (likely):** The tool only accepted a lowercase English `n`. A Hebrew/Arabic keyboard layout or Caps Lock sends a different key, and on macOS the window can also miss keyboard focus.
- **Fix:** Right-click = save and next (right-click with no points = skip), so the mouse alone is enough. Enter/Space also mean next, and keys work with Caps Lock. Unrecognized keys are printed in the terminal.

### 9. The waterline is a band, not a line (2026-11-02)
- **Problem:** While labeling, the water surface shows as a thin strip (~15 px), not a sharp line, so it was unclear where to click.
- **Why:** The camera sits right at the surface and sees it almost edge-on.
- **Decision:** Click the real water surface. Usually that is the bottom edge of the strip, where the solid blue starts. Frames where a splash hides the line are skipped.
- **Catch (found by Fadi):** In the start/end shots the water is higher than the blue tiles, so the top of the water is clear, not blue. The real surface is ~10 px above the blue there (see #11).

### 10. Smoothing carried a bad line across a scene cut (2026-11-02)
- **Problem:** Evaluation showed one frame (4051) off by 285 px.
- **Why:** The detector smooths the line over time. The logo screen just before frame 4051 gave a line at y=5, and the smoothing averaged it into the next pool shot (y=131 instead of ~426).
- **First wrong guess:** We thought 4051 was the logo screen and the label was a mistake. It wasn't: 4051 is a pool shot and the label was correct.
- **Fix (2nd try):** A line far (>40 px) from the current one is never averaged in. If most columns agree on it (confidence >= 0.5), it is a scene cut and the line restarts there at once. If few agree (e.g. splash, ~0.2), it is ignored unless it lasts 10 frames.
- **1st try failed:** "Restart if the new height holds 3 frames" missed frame 4051 (a 1-frame pool shot at the very end) and was fooled by a splash that held for 3 frames.
- **Result (all 50 labels):** 4.1 px mean error, 9.6 px max, 99.0% above/below agreement. Splash frames at 3.5 s are fixed too.

### 6. Waterline drawn on the end logo screen (fixed 2026-11-02)
- **Problem:** The last 3 s (frames 3976-4050) are an all-blue logo screen with no pool, but the detector put a line at the top (y=5) with high confidence.
- **Why:** The whole screen is blue, so in every column the "water" starts at the top row.
- **1st try (not enough):** Ignore columns whose water reaches the top edge (no surface in view). The logo screen then gave a weak line at y≈555 from the few columns under the logo text (5-9% of columns).
- **Fix:** (1) columns with water up to the top edge are skipped; (2) a line that fewer than 15% of columns agree on counts as "no waterline" (pool frames are always >= 21%, the logo <= 9%); (3) after 1 s (25 frames) with no waterline, the smoothing forgets the old line.
- **Result:** No line on frames 4000-4050. The first second of the logo still shows the last pool line (held on purpose so short misses like splashes keep a line). Pool frames, averages and the 50-label evaluation are unchanged.
- **Side note:** In 6 of those held frames (3987-3992) the pose model sees a "person" in the logo pattern and measures it at 0% above water. Same as before the fix; effect on the average is ~0.05 points.

## Milestone 2: leg and hand detectors

### 12. Long video downloads stopped halfway (2026-11-09)
- **Problem:** The 2-hour broadcast downloads (4-5 GB each) stopped at 3.4 GB with "Failed to resolve ... googlevideo.com".
- **Why:** The internet connection dropped for a few minutes; yt-dlp gave up after its default 10 retries.
- **Fix:** Re-ran with `--continue --retries 50 --fragment-retries 50`. It resumes from the `.part` file instead of starting over.
- **Also:** The fan-channel titles ("Solo Free 2026-5.The Netherlands") name the swimmer's country, not the pool. Checked each video's description for the real event before using it as a different-pool test video (see `docs/videos.md`).

### 13. A "different pool" test video was from the training city (2026-11-09)
- **Problem:** The Budapest 2024 World Cup video was picked as a test video from another pool, but the Junior Worlds 2026 training videos turned out to be from Budapest too (a "HUNGARY" banner in the broadcast; confirmed in the video description).
- **Why it matters:** Testing on the same pool as training makes the score look better than it would be on a new pool.
- **Fix:** Budapest 2024 stays as a test video but its score is reported separately. The main "new pool" test set is Doha 2024 + Paris 2025/2026.

### 14. Finding "swimmer in the pool" frames in a full broadcast (2026-11-09)
- **Problem:** Broadcasts mix pool shots with sofa, walk-on, interview and score-graphic shots. The frame picker must keep only the pool shots with the swimmer.
- **1st idea dropped:** Reuse the milestone 1 waterline detector to skip underwater views. From above, the pool edge also looks like a "waterline", so it would have dropped the wide shots too.
- **2nd idea dropped:** Share of blue in the frame. The navy sofa backdrop counts as "water" (0.81).
- **Fix:** Keep the biggest person whose surroundings (box grown by 50%) are at least 30% pool water. Pool water is a narrower colour range: hue 80-102 (cyan/teal), so the navy backdrop (hue ~106) is out.
- **Then:** That range was first tuned on the bright Junior Worlds pool only and missed the darker Paris and Budapest water (brightness ~125 vs a 140 cut). Lowered to saturation >= 50, brightness >= 90 after measuring all five pools; the sofa still fails. On 98 sample frames: no sofa/deck/interview shot kept, swimmer found in 44/50 pool frames where the model saw a person.
- **Known gap:** In the widest shots the swimmer is ~20-40 px tall and the pose model rarely finds her, so those shots are rare in the picks.
- **Still 16% junk:** Looking at all 400 first picks, 64 were not pool shots: presenters in front of a cyan stage backdrop, the empty arena before the session, countdown clocks, medals, sofa shots. The cyan backdrop has the same colour as the water.
- **3rd idea dropped:** Also require pool water just below the person's box. It kept 52 of the 64 (most boxes touch the bottom of the frame, and below the presenters is more cyan backdrop).
- **Final fix:** CLIP (an image-text model, no training) scores each frame against "a swimmer in a swimming pool"-type prompts vs "a person on a stage", "people on a sofa", "an empty arena", "a TV graphic" etc. Frames under 0.3 "pool" are not picked. On the same 400: removed 56 of 64 junk frames, dropped 5 of 336 good ones. After the re-pick ~5% junk is left (mostly animated transitions that show swimmers); those get skipped while labeling.

### 15. Label Studio rejected the API token (2026-11-09)
- **Problem:** Every API call to Label Studio returned "Invalid token.", even though the token was in its database.
- **Wrong guesses:** (1) new versions turn off old-style tokens, so I turned them on; (2) the server only reads that at start, so I restarted it. Neither helped.
- **Why:** `label-studio --version` (run to check the install) doesn't just print the version in 1.23: it starts a server on port 8080 with a default database. That stray server held the port, so my real server never started and every request went to the empty one.
- **Fix:** Stopped the stray server, deleted its empty default database, started the real one with `scripts/labelstudio.sh`. Don't run `label-studio --version`; use `pip show label-studio`.

### 16. Labeling: many small boxes per leg, and 42% of frames skipped (2026-11-09)
- **Problem 1:** Some frames had a leg labeled with 3-4 small boxes along it instead of one box. The model would learn that a leg is a short piece.
- **Fix:** Rule made explicit: one box per limb, from where it leaves the water to the toes / fingertips. Found the 6 frames with doubled boxes through the Label Studio API; Fadi merged them.
- **Problem 2:** 170 of 401 training frames were skipped (no limbs, TV graphics, or left/right unclear), leaving 231 labeled frames.
- **Response:** Upside-down rule for left/right (front of the legs visible = her left is on your left; back visible = on your right). Frames with no limbs should be submitted with no boxes, not skipped. Train both a 4-class (left/right) and a 2-class (leg/arm) model to see if the sides should come from the detector at all.

### 17. Image mirroring would teach the wrong side (2026-11-09)
- **Problem:** YOLO training mirrors images left-right by default (`fliplr=0.5`). A mirrored left leg looks like a right leg but keeps the `left_leg` label.
- **Fix:** `fliplr=0.0` in `scripts/train_limbs.sh`, for both versions so the comparison is fair.

### 18. Training results saved in the wrong folder (2026-11-09)
- **Problem:** `project=experiments/limbs/output` saved to `runs/detect/experiments/limbs/output/` instead.
- **Why:** Newer Ultralytics puts relative `project` paths inside `runs/<task>/`.
- **Fix:** Moved the results; `scripts/train_limbs.sh` now passes an absolute path.

### 20. Outline model's box score not comparable with the detector's (2026-11-10)
- **Problem:** The seg model's box mAP50 (val 0.63) looked much better than the detector's (0.49).
- **Why:** YOLO-seg scores its boxes against boxes around the SAM outlines, which are tighter than the hand-drawn boxes the detector is scored on.
- **Fix:** `experiments/limbs/box_vs_hand.py` scores both against the hand-drawn boxes. Real gap: 0.56 vs 0.50 on val, 0.41 vs 0.36 on new pools.

### 21. A limb cut in two keeps only its biggest piece (2026-11-10)
- **Problem:** When something covers the middle of a limb (e.g. the face in front of an arm), SAM's outline comes in two pieces and `mask_polygon` keeps only the bigger one, so the hand is left out.
- **How often:** 29 of 867 limbs (3%), 4 of them in the test frames.
- **Fix:** `mask_polygon` keeps every piece at least 10% of the biggest, joined by thin lines into one outline (Ultralytics' `merge_multi_segment`). Checked all 29 by eye: 12 better (hand or foot now included), 6 worse (an extra bit of face or splash), 11 about the same. The reviewed test outlines are unchanged.

### 22. Picking "frames the detector misses" from the training videos gave the wrong frames (2026-11-10)
- **Problem:** To get more frames like the test misses, a picker ran the detector on the training videos and kept frames where the pose model sees a limb the detector misses. The 44 picks were mostly wide TV shots with small swimmers and scoreboards, and the 5 short videos gave none (their 40 earlier picks already cover them).
- **Why:** The test misses are close-ups of arms at the surface (Paris). The training videos are TV broadcasts with few close-ups, so there is nothing like them to pick. "Missed" also fired on 75% of frames, because pose boxes and detector boxes rarely line up on small limbs.
- **Fix:** Dropped the picker and the 44 frames (never labeled). Downloaded 9 close-up solo videos from 5 new pools (Munich, Sweden, Delfin Cup, Singapore, Junior Worlds 2024) instead: `docs/videos.md`, batch 3.

### 23. Training the outline model longer made it a bit worse (2026-11-11)
- **Problem:** 200 rounds (with the #21 outlines) scored lower than the 100-round model: boxes vs hand boxes on new pools 0.34 vs 0.41, Budapest arm outlines 0.25 vs 0.75. Training stopped itself at round 129.
- **Why:** The 100-round model's best round was 78, so it had already stopped improving; more rounds only add noise. Not yet known whether the #21 outline change also played a part.
- **Result (2026-11-11):** The check run (`seg_fix21`) was stopped (#24). The batch-3 outline model (100 rounds, #21 outlines) is the best model on new pools, so longer training was the problem, not #21. One open doubt: both #21 runs drop Budapest arm outlines (0.75 -> 0.49 / 0.25), on ~12 arms.

### 24. Two trainings at once: the outline model nearly froze (2026-11-11)
- **Problem:** The outline check run (`seg_fix21`) went from ~40 s per round to over a minute per *step* and stalled at round 37 after 2 hours.
- **Why:** It ran next to the box detector training. The seg model alone uses ~11 GB at 960 px; both together needed more than the Mac's 24 GB, so it swapped to disk.
- **Fix:** Stopped the check run. One training at a time on the Mac (`scripts/train_limbs.sh` takes several versions and runs them one after another).

### 26. The medium outline model doesn't fit in memory at batch 8 (2026-11-11)
- **Problem:** YOLO11m-seg at 960 px with 8 images per step used ~20 GB and swapped; no step finished in 90 s.
- **Fix:** `BATCH=4` (new option in `scripts/train_limbs.sh`, with `SIZE=m`): ~12 GB, ~2 min per round. Fewer images per step changes training a little, so the small model's runs (batch 8) aren't an exact like-for-like.
- **Result (2026-11-12):** The medium model scored lower than the small one (boxes on new pools 0.36 vs 0.45, outlines 0.58 vs 0.70). Too few training frames for a bigger model; the small model stays.

### 27. Stray keypoints from extra clicks (2026-11-14)
- **Problem:** 8 of the 192 labeled keypoint frames had a point given twice (e.g. two left ankles); in most, the extra one sits out in the water, away from her.
- **Why:** In Label Studio a point label stays selected after placing a point, so every later click on the image adds another point of that kind.
- **Fix:** `swimsync.dataset.export_pose` leaves out any frame with a point given twice and lists it; those frames go back for fixing. A check for points far outside their limb's box flagged 2 more frames to look at. Tip added to the labeling guide.

### 28. Pose training at 16 images per step slowed to a crawl (2026-11-14)
- **Problem:** YOLO11m-pose (640 px, batch 16) went from ~2 s to 15-20 s per step by round 11; the Mac was using 13.7 GB of swap.
- **Why:** The training alone took ~16.5 GB, too much next to Label Studio, the browser and the editor on a 24 GB Mac (same as #26).
- **Fix:** Stopped it; `BATCH=8`: 9.6 GB, ~30 s per round.

### 29. Label Studio stopped showing images mid-labeling (2026-11-17)
- **Problem:** While labeling front/back, a frame showed "There was an issue loading URL from $image value" and "Authentication credentials were not provided".
- **Why:** The browser's login had run out. Every request (images included) got 401; the server, the image file and the 315 saved labels were fine.
- **Fix:** Reload the page and log in again (credentials in `data/raw/labelstudio/credentials.txt`); redo the frame that was open.

## Still open

### 51. Assaf's measure: pass/fail per leg agrees on 78%, the target is about 90% (2026-12-01)

- **Problem:** Assaf (email, Nov 30) set how success is measured: pass/fail agreement **per leg** with Fadi's test labels, and the mean error of the % when the knee is out; a first target of about 90%. Frames with the legs pressed together are not scored for now, only counted. Per leg the model agrees on 115 of 147 legs (78%) upright, 104 of 148 (70%) upside down; the % is 4.8 points off on average (30 legs). Pressed frames: 12 of 85 test frames (14%), 39 of 246 training frames (16%).
- **Two flaws in the test's leg matching, fixed first** (`swimsync.height.agreement`, 12 tests): (1) one model leg could be matched to both of her legs; now one model leg per hand leg. (2) A close-up with the toes off the picture was matched on 1/4 of 2 x knee-to-water, tiny when the knee is near the water, so a leg the model found and passed counted as "not found" plus "a leg that isn't hers passed" (the 4 "found but miss the test's match" of #50). Now an outline lying on her leg (covering at least 2 of her clicks) is that leg's answer. 110 of 150 (73%) -> 115 of 147 (78%).
- **Why the 32 wrong legs are wrong:** knee-out leg not found 17 (no outline on it 11, the outline covers only one of her clicks 4, two legs in one outline 2); found but no knee 7, knee below the water 2; a knee-under leg passed 5; a leg that isn't hers passed 1.
- **Not the cut-offs:** every outline cut-off (0.1-0.35) x knee cut-off (0.3-0.7) gives 110-116 of 147 upright; the outline model on bigger pictures (1280 px) is worse (at most 111). Defaults unchanged.
- **Still to do:** find more legs (training frames of the kinds it misses: ad boards, tangled and flat legs, far swimmers) and fewer wrong knees; legs upside down (28 not found).

### 50. About 1 in 5 knee-out test legs "not found"; the water end is off by about 6% of the leg (2026-11-29)

- **Problem:** Of the 82 test legs Fadi marked "knee out", the test finds 64. Each missed leg counts as a FAIL.
- **Why (each of the 19 looked at):**
  - 4 are found, but miss the test's match by a few pixels: close-ups with the toes off the picture, where the match uses 1/4 of 2 x knee-to-water (small when the knee is near the water), and a sharply bent leg. The test's match, not the model.
  - 4 are outlines that stop short of the water (close-ups where splash hides the leg's base, bent legs).
  - 11 are not found, or only a small piece: legs against an advertising board (5), tangled or flat legs (3), a far swimmer (2), the deck (1). Needs training frames of these kinds.
- **Fix (code only):** where the leg enters the water is now the average of the outline's end and the toes/water model's water point, when the point is within 1/4 of the leg of the outline's end (`measure.judge_outline`, `WATER_NEAR`, 2 tests). The two are about equally good alone (median 6.0% and 5.7% of the leg off) and the average is closer. Test frames: water within 10% of the leg 74% -> 78% upright, 61% -> 67% upside down; frames agreeing 52 -> 54 upright, 50 -> 51 upside down; false-pass frames 7 -> 6 upright. "Use the point only when the outline stops short" was tried too: it changes 2-4 legs.
- **Still open:** the 11 legs not found; the test's match for close-ups.

### 49. A leg out to the hip scores about 80%, not 100% (2026-11-29)

- **Problem:** voraAnhHc10, 40.7 s: one leg out of the water up to the hip, scored 72%. A ready-made pose model puts the hip at the water point.
- **Why:** Two things. (1) The score formula: the hip is hidden, so the thigh is taken as long as toes-to-knee. But toes-to-knee includes the pointed foot; the thigh is only about 2/3 of it (body proportions; 0.68 on this leg). So a leg out to the hip scores about 84%, never 100%. With Fadi's own clicks, none of the 64 knee-out test legs reaches 100% (max 97%). (2) The knee model's knee is about 35 px (10% of the leg) below the pose model's knee here: another 12 points.
- **Fix:** The formula takes the thigh as 2/3 of toes-to-knee (`score.THIGH`, test `test_water_at_the_hip_is_full`; design doc updated). This leg: 72% -> 84% with our knee, 100% with the pose model's knee. Pass/fail unchanged (52 and 50 of 85 test frames).
- **Cost:** the % is now more sensitive to where the knee and water points are (the thigh's 50 points span a shorter length): model vs Fadi's clicks, same formula, mean 3.4 -> 4.4 points upright, 4.9 -> 6.8 upside down. The knee placed low (2) is still open.

### 48. Black lane lines on the pool floor outlined as legs (overhead camera) (2026-11-29)

- **Problem:** In the Doha video, for about 10 frames (0.4 s) after the cut to the overhead camera, the outline model takes the black lane lines on the pool floor for legs (sure 0.25-0.52; the cut-off is 0.25). Her own legs, bent at the surface, are not found. The knee model gives the lines no knee, so they show as "no knee found: FAIL" and there is no false pass, but her legs are not judged.
- **Why:** The outline model never saw an overhead shot or lane lines from above: Doha is a test pool, never trained on. Seen through rippling water, a lane line is long, narrow and wavy-edged like a leg. After 0.4 s its sureness drops under the cut-off.
- **Fix:** Not yet. Needs overhead frames from training videos (not the test pools), with her legs outlined and the lines as "not a leg".

### 47. A shin with its knee under water gets a knee from the knee model (2026-11-29)

- **Problem:** On shins sticking out with the knee under water, the knee model puts a knee mid-shin or at the water, sure enough to pass the leg (vora 82, thean 43, thean 162 in #46). On its check crops (never trained on), 15 of 35 such shins got a knee at the 0.5 cut-off.
- **Why:** Not missing examples (148 of 473 training legs are shin only). YOLO's "is this point visible" loss is averaged over all 17 point slots; the knee fills 2 (the other 15 are always empty and easy), and that loss weighs 1 against 12 for placing the points. So the model barely learned "no knee here".
- **Fix:** `knees17h`, same data and recipe with that loss weighted 8 (`kobj=8`), now the default, with the cut-off at 0.6 (its best on the check crops). Check crops: shins given a knee 15 -> 4 of 35, right 89 -> 98 of 114. Test frames: 53 -> 52 upright, 49 -> 50 upside down, false-pass frames 17 -> 14 (both). Fixed doha 123, budapest 145; thean 43 also fixed with `seg_m4`.
- **Still open:** the knee right at the waterline, both ways (5 knee-out legs now judged under, 1 shin passed). A separate yes/no "knee out" model did worse (68% on the check crops). The knee model runs at 320 px but was trained at 384; checked, no difference.

### 46. Retrained outline model finds more legs but passes more non-legs (2026-11-29)

- **Problem:** Trained again with the 68 phone frames, the outline model finds more legs (upright 64 -> 68 of 83, upside down 49 -> 56; with upside-down copies 67), but fewer test frames agree: 53 -> 47 upright (`seg_m4`), 45 with upside-down copies (`seg_m4f`). False-pass frames 8 -> 14 and 20.
- **Why (each changed frame looked at):** it outlines non-legs and the knee model passes them: arms, a hip, a foot split off as a 3rd leg, and with upside-down copies also a black stripe on the pool wall, a leg seen under the water and small specks (9 frames where both knees are under). It also now finds shins out with the knee under, where the knee model puts a knee mid-shin (3 frames). 4 more are knees just above the water that flip with a few pixels of box. Not a lack of "no leg" frames: 232 of 527 training frames have none.
- **Fix:** Not adopted: `seg_m3` stays the default. Without upside-down copies the change (6 fixed, 10 broken) is about as big as two trainings differ.
- **Still to do:** the knee model must give no knee on a shin with its knee under: done in #47.

### 45. Sharply bent legs: the knee-out rule says FAIL with the knee clearly out (2026-11-29)

- **Problem:** On 2 of Fadi's training legs (tasks 2896, 2923: knee bent, shin folded back toward the water) the knee is clearly above the water, but the rule puts it at 1.03 and 1.09 of the way from the toes to the water: a FAIL even with perfect points.
- **Why:** `knee_is_out` measures the knee along the straight toes -> water line. When the shin folds back, the toes end up beside the water point and the knee falls past the line's end.
- **Fix:** Not changed yet (rare). Needs a rule that asks whether the knee is above the water, not where it falls along the toes -> water line.

### 44. Pre-filled toes / water left swapped on swimmers going in from the deck (2026-11-29)

- **Problem:** Checking the training labels before retraining, 4 legs are wrong. On 3 the toes point is on the hip and the water point on the foot: 3091 (standing on the deck), 3076 (diving off the block), 3061 (going in from the deck edge). On 3004 (diving in), the knee point is on the hip and the water point mid-thigh, answered "knee out". Training on these would teach the model to put the water end on a standing swimmer's feet.
- **Why:** These tasks were pre-filled by the model before #43, when the water was "the lower end of the leg"; on a standing or diving swimmer that is the foot. The swapped points were kept as the model put them.
- **How found:** All 246 labeled frames checked:
  - every leg with its feet down looked at (17; 13 of them in the new phone batch);
  - the knee checked against the answer (out / under);
  - a ready-made pose model's hip / ankle compared with the water / toes clicks. It caught all 3 swaps; its other 2 flags were upside-down legs in the pool, labeled right.
- **Fix:** Fadi corrected the 4 legs in Label Studio (checked again: all right). 3034 leg 1 ("knee out" with no knee point, so unused) is now "knee under water".
- **Also found while rebuilding the training sets:**
  - The "no leg here" crops dropped from 47 to 11. They come from the outline model's false legs, and `seg_m3` learned not to take arms for legs on these very frames. They now come from both `seg_m3` and the older `seg_b3` (`export_knees.merge_boxes`, 1 test): 60 crops, all looked at.
  - One of the 60 was a girl standing on the deck beside the pool (not the swimmer). Her legs would teach "a standing leg is no leg", against the deck frames. That frame gives no "no leg here" crops (`BYSTANDER_FRAMES`, 1 test).

### 43. Upside down, the knee model's toes point goes to the wrong end (2026-11-28)

- **Problem:** `knees17e` learned the water point (off by 7% of the leg upright, 6% upside down), but its toes point works only upright (5% off). Upside down it lands at the upper end, next to the water point (94% of the leg off). Its knee is also worse than `knees17c`'s upright: 48 of 85 test frames agree, against 53, and it wrongly passes a leg on 17 frames, against 8.
- **Why:** Same saturating loss as #41. Training flips half the crops upside down; on those, the ready-made model's first toes guess is too far from the click to be pulled. The knee shares each crop's loss with 4 more points.
- **Fix:** Knee from `knees17c`, toes / water points from `knees17e` (`OurKnees(ends_weights=...)`, a second pass on the same crop). Which end is the water now comes from the water point alone (`judge_outline`): right on 49 of 50 upright test legs and 40 of 42 upside down ("water is the lower end": 1 of 42). Pass/fail doesn't depend on which end is which, so upright pass/fail stays exactly `knees17c`'s; the ends fix the %. 3 tests.
- **Also:** `knees17c` finds knees worse on legs pointing down (it learned mostly legs pointing up). A leg the water point says points down is now turned over for it and its knee turned back (`measure.feet_down`, 2 tests). Test frames turned upside down: 42 -> 48 of 85 agree; upright unchanged at 53. The rest of the gap is the outline model, never trained upside down.

### 42. The pool-shot check skips swimmers: the deck frame and underwater-window shots (2026-11-28)

- **Problem:** The leg height test skipped 4 of 85 labeled test frames as "not a pool shot", and all 4 have a swimmer: two Doha frames filmed through the underwater window (legs out, CLIP 0.67 and 0.45), an underwater view (legs under), and a swimmer on the deck (CLIP 0.00), which Fadi ruled 100% (Nov 28). The video skipped such frames too. So the "81 test frames" left out 4 frames where the model gave no answer.
- **Why:** The check (#32) was there so that logo and backstage frames would not get two FAILs. But it decides on the whole picture ("is this a pool?"), not on whether a swimmer is in it.
- **Fix:** `score.frame_legs`: a frame is left unjudged only when it is not a pool shot **and** no leg is found; legs found anywhere are judged (3 tests). The test script now judges all 85 frames and counts "no answer" as a disagreement; the video uses the same rule. Still open: the training-frame picker keeps pool shots only, so the model has no deck or underwater-window training frames.

### 41. The knee model's water point never learned: it sits on the toes (2026-11-28)

- **Problem:** `knees17d` (knee model that also gives the toes and the water point) puts its water point on the toes, about a whole leg from Fadi's water click. That happens even on its own training crops (median 0.95 of the leg off; 0.08 from the toes click). Its toes point is fine (5% off), and it names the right end on 48 of 50 upright test legs. But upright frames got worse: 47 of 81 agree (52 with `knees17c`), and the knee is placed worse (median 8.2% vs 5.9% of the leg).
- **Why:** The water point used the COCO wrist slots. The ready-made pose model starts the wrist near the toes end of a leg crop. The training loss for a point (OKS, 1 - exp(-e)) gives almost no pull when the guess starts far away (e median 42 for the wrist vs the water click), so it never moved. Each crop's loss is also shared across its marked points, so the two stuck water points cut the knee's share to a third; that is likely why the knee got worse.
- **Fix:** Water moved to the shoulder slots, which the ready-made model starts near the leg's water end (e under 3 on half the crops; `JOINTS17`, `measure.WATER`, 2 tests changed). Retraining as `knees17e`.

### 40. Leg height still wrong on 35 of 81 test frames: the outline model never saw a leg height or phone frame (2026-11-28)

- **Problem:** Looking at each failing frame: ~16 have the knee right at the waterline, both ways (10 "knee out" legs judged under; 6 shin-only legs given a knee); ~6 are arms or far-away swimmers taken as legs, almost all in phone frames; 10 have the legs together; 5 have a leg missed (unusual poses, or an outline that stops short of the water).
- **Why:** The outline model learned only from the milestone 2 frames (leg/arm boxes), never from a leg height frame or a phone video. Its water end is off by a median 6% of the leg (short more often than long), and the knee by 7%. Both are as big as the gap being judged. Also, the rule's 5% margin fails 6 of Fadi's own 55 "knee out" test legs (his knee click less than 5% of the leg above his water click).
- **Fix in progress:**
  - Outline model retrained, legs only (`seg_m3`), with 109 of Fadi's training frames (29 more held back). Each leg is outlined by SAM from his clicks and cut at his water click (`dataset/height_outlines.py`, 7 tests). Arms and bodies on those frames count as "not a leg".
  - 80 frames from 10 more phone/handheld club videos added to "M3 leg height - train" for labeling (`height_labels train-add`, `data/raw/phone_train`). None come from the test videos' uploaders.
  - Knee model that also gives the water point (`m3_knees17d`), so the knee and the water come from one look at the leg.
  - Legs together: waiting for Assaf's answer.
- **Result so far (`seg_m3`):** frames agreeing 46 -> 52 of 81, frames with a false pass 15 -> 8 (phone 7 -> 2). Water end error median 5.9% -> 5.0% of the leg. It finds 5 fewer legs (66 -> 61 of 78). Upside down still wrong (1 of 78 legs matched) until the knee model gives the toes / water points.

### 39. Three legs in the video: the same leg outlined twice (2026-11-28)

- **Problem:** The leg height videos sometimes showed 3 legs. In the 6 video clips, 49 of 756 frames had 3 or more "legs", and in 48 of them two outlines overlap: the same leg outlined twice (the whole leg and its lower part), or a pressed pair plus one of its legs.
- **Why:** YOLO drops a repeated detection only when the two boxes overlap by 0.7 or more; a partial outline's box overlaps the whole leg's box less than that.
- **Fix:** `measure.drop_repeats`: a leg mostly (over half) inside a surer leg's outline is dropped (3 tests). Clips: 49 -> 1 frame with 3+ legs. Test frames: legs passing/failing agree on 46 of 81 (39 before), false passes 20 -> 15 frames.
- **Tried, no help (arms taken as legs):** letting the arm label win when the outline model is surer it's an arm fixes 4 arms but drops 2 real legs (the model gives both labels to one limb); the knee model's own "this is a leg" confidence overlaps too (real legs median 0.68, others 0.60). Telling arms from legs needs a better outline model (more arm examples).

### 38. A leg cut off at the bottom of the picture gets the picture edge as its water point (2026-11-28)

- **Problem:** In close-ups (paris2026 video, 44-54 s) the legs run off the bottom of the picture before they reach the water. The outline's lowest point is the picture edge, so that becomes "enters the water", and the knee near it is judged under water: a FAIL for a leg that may be out.
- **Why:** `leg_ends` takes the outline's end farthest from the toes as the water point; only a cut at the toes end is checked (`toes_cut`).
- **Fix:** Not changed. On the test frames only 11 of 126 legs have their water end at the picture edge: 8 pass anyway (the knee is found above the edge) and of the 2 FAILs one is right (Fadi: knee under water) and one is an arm. A "can't tell" rule would turn that right FAIL into no answer. Revisit if close-up videos matter.

### 37. Most false passes are arms, not knees; a clicked leg exported as "no leg" (2026-11-28)

- **Problem:** Retrained on Fadi's 225 boundary legs (`knees17b`), the knee is placed better (within 10% of the leg: 48% -> 60%) but the model still passes a leg Fadi failed on 22 of 81 test frames (23 before). On 8 of the 15 where a leg is out, the "leg" is an arm, a body flat at the surface or a far swimmer. While adding "no leg here" crops for those, 3 legs Fadi clicked were exported as "no leg": the outline model framed them short, so the crop used a box around the clicks and the model's box counted as unused.
- **Why:** The outline model confuses arms with legs, and the knee model then finds an elbow. In the export, only the model's own boxes were marked as used.
- **Fix:** Every leg's box counts as used, whichever it came from (`test_no_leg_crops_skip_a_model_box_over_a_clicked_leg`). 47 "no leg here" crops (arms, hands, bodies, legs under water) go into `m3_knees17c`, so the knee model learns to give no knee there.

### 36. Guide boxes get in the way of clicking points (2026-11-28)

- **Problem:** In "M3 leg height - train" the grey leg boxes from the model catch clicks meant for the toes, knee and water points.
- **Fix:** Removed the boxes from the 158 frames not yet opened. They're not needed: the leg is found from the toes and water points, and the model's boxes are kept in the pre-fill backup.

### 35. "Knee out" legs with no knee point, unseen legs marked "knee under water" (2026-11-28)

- **Problem:** On straight or blurry legs (2868, 2901) the knee point was deleted but the answer stayed "knee out", so no score can be measured. The first pass also marked legs the model never found as "knee under water" with no points (12 submitted frames).
- **Why:** On a straight leg no knee bend can be seen. A missing second leg got the model's default answer.
- **Fix:** A "knee out" leg always gets a knee point, guessed about halfway between the toes and the hip. Reading the labels: "knee under water" with no toes or water point counts as "not out of the water" (FAIL either way); a "knee out" leg with no knee is left out of training. The 32 frames not yet opened now say "not out of the water".

### 34. Many training-frame "legs" are arms, or can't be judged (2026-11-27)

- **Problem:** In "M3 leg height - train" (213 frames, first pass by Claude, checked by Fadi), 23 of the model's "legs" were her arm or body, and 61 frames can't be judged (far or blurry 29, flat at the surface 5, deck 5, team part 7, other 15). The model's knee was moved on 69 frames, mostly when it sat at the water.
- **Why:** The outline model confuses a raised arm with a leg; the picker chose frames near the water on purpose.
- **Fix (partial):** These labels train the knee model on exactly these cases. A Label Studio pre-fill only shows with the project's model version, so the first pass keeps the model's name and marks my confidence in the score.

### 33. Training frames with more than one swimmer (2026-11-25)

- **Problem:** "M3 leg height - train" took frames from the Funchal video's team part (after 3:05), left out when picking box-label frames on Nov 9 but forgotten here: 7 team frames. 3 more frames show 2-3 people (maybe a coach or judges).
- **Fix:** Fadi skips them (tasks listed); the picker now leaves out the team part (`TEAM_PART_FROM`).

### 32. Phone videos include deck, backstage and logo frames (2026-11-25)

- **Problem:** 7 of the 30 phone-video frames picked for leg-height labels are not in the water (standing on the deck, in front of a flag, backstage, a logo screen, one underwater view). The outline model finds legs there, so they would be measured as legs out of the water (or FAIL).
- **Fix:** the CLIP pool-shot check from the frame picker (`dataset/scene.py`) now runs in the leg-height check and video; frames under 0.7 are not measured (all 7 were 0.00-0.64, real pool frames 0.88-1.00).

### 31. Instagram can't be browsed without a login (2026-11-24)

- **Problem:** to find phone videos (leg height goal) on Instagram, web search only returns account pages, not reel links, and yt-dlp can't list an account's reels or a hashtag (`instagram:user` marked broken, `instagram:tag` "Unable to extract data"). Single reel links do download.
- **Fix:** pending: browse with Fadi's Instagram login (yt-dlp `--cookies-from-browser`), only with his OK.

### 30. Color rules can't find splash or keep banners out of the water (2026-11-21)
- **Problem:** First try at water/splash/swimmer masks (step 4). Swimmer is fine (SAM 2 on her box). Splash as "white pixels in the water" marks sun reflections and white banners as splash and misses grey foam. Water from SAM 2 (points on blue pixels) also takes blue or bright banners above the pool.
- **Why:** Foam, reflections and banners have the same colors. SAM 2 needs a box or points and doesn't know what "splash" is.
- **Plan:** SAM 3, which finds things from a text prompt ("splash", "water"). Its weights are behind a Meta sign-up on Hugging Face (facebook/sam3).

### 25. Pose model's left/right for legs is a coin flip on legs-only frames (2026-11-11)
- **Problem:** Taking each leg box's side from the pose skeleton (step 3) is right 36-42% of the time on new pools (arms: ~80%).
- **Why:** Most leg frames show only the legs (verticals, splits). The COCO pose model needs the torso and face to know left from right; without them it invents a body and often puts both its left and right leg on the same real leg.
- **Tried:** Zooming on the swimmer (42% with model boxes) and running the pose upside down (35-50%). No help.
- **Labels are fine (2026-11-11):** relabeling 30 test frames blind gave the same leg side 58 of 60 times (97%).
- **Tried (2026-11-11):** Following the legs through the video from the nearest frame with the torso in view (`src/swimsync/limbs/track.py`): 48-50%. The pose model claims a confident torso on legs-only frames too, so those frames are no better.
- **Tried (2026-11-12):** 4-class detector trained with mirrored copies (image flipped, left/right labels swapped), so it can't learn "her left leg is on the image's left": leg sides 44% on new pools (24/54; before 25/50), Budapest 40% (before 68%: the old model had learned the camera side there). It finds boxes better (4-class mAP50 0.26 -> 0.34) but still can't tell sides.
- **Tried (2026-11-13, quick test):** A classifier (YOLO11s-cls) on one crop around both legs, asked "is the image-left leg her left?", trained with mirrored copies (answer flipped): val 50-63% over training, test new pools 62% (23/37), Budapest 75% (12/16). On so few frames that is not clearly better than a coin flip.
- **Tried (2026-11-14):** Pose model fine-tuned on 192 keypoint-labeled frames (sides from the hand boxes): leg sides 41-52% on new pools, arm sides down from ~80% to 52-58%, points slightly worse than the ready-made model. Too few labels to learn sides from legs alone.
- **How a person tells (2026-11-14):** toes point to her front, the inside of the foot faces the other foot, kneecaps vs backs of the knees. Small details: the both-legs classifier at 512 px (feet ~4x bigger) is still a coin flip (54%), so ~170 training frames are too few.
- **Root cause (2026-11-14):** "her left or right?" flips in a mirror; ready-made image models see an image and its mirror as nearly the same, so with mirrored training copies the loss stays at a coin flip (0.693) even on training images. 4x more frames from nearby video frames: still 54%. Front/back of the legs (doesn't flip in a mirror; sides then follow by geometry) is learnable but 88 frames gave 43% on test.
- **Next:** Arm sides from the pose model. Legs: label front/back (one click per frame, ~1000 frames, about an hour) and retrain the front/back classifier; or ask Assaf on Nov 24 first.
- **Front/back result (2026-11-21):** 884 + 148 frames labeled. Front/back carries over to new pools (78% on 79 test frames when forced to choose). The geometry is right: on 59 frames labeled both ways, front/back + "feet up" gives the hand-drawn sides on 52 (88%). With "can't tell" as a third answer and a 0.8 confidence cut (chosen on val): front/back 91% right on test (21/23), leg sides right on 6 of 6 test frames, but it answers on only 6 of 53 two-leg frames.
- **Tried (2026-11-21):** Carrying sure frames' sides through the video by following the two leg boxes: right 65% from < 0.5 s away, 31% from >= 1.5 s (she spins and the legs overlap, so the boxes swap). Kept to 0.1 s: sides right 11 of 12, given on 12 of 53 test frames (23%).
- **Where it stands:** leg sides ~92% right on ~23% of frames, unknown on the rest. More front/back labels would make more frames sure; following the legs through spins would need more than box positions.
- **Tried (2026-11-21):** SAM 2's video mode following each leg from the sure frame: 57% right on new pools (box carry 50%), both near chance past 0.1 s. With the legs together one mask takes both legs (19 of 45 frames); with clean masks it still swaps crossing legs (14 of 24 right). Not a fix.
- **Fix in progress (2026-11-21):** side views (half the frames) get sides from two hand answers, which way the front of her legs faces and which leg is nearer: 91% right on the test frames (40 of 44 given; side views 25 of 26). Training labels next ("M2 side view - train", 473 frames), then models.
- **Checked (2026-11-22, Assaf):** no training mirrored images without swapping the side labels. Every left/right box detector and the "is the left leg her left?" classifiers ran with fliplr=0; the pose runs mirror with flip_idx (left/right points swap); front/back mirrors safely. So flips are not the cause.
- **Tried (2026-11-23):** a "which leg is nearer, A or B?" model on both legs with mirrored copies (A/B swapped) never learned: training error stayed at a coin flip, answers flipped between all-A and all-B. A mirrored copy looks almost the same with the opposite answer; only the box colors differ. Next: one leg at a time, "is this leg nearer or farther?", which doesn't change in a mirror.
- **Tried (2026-11-23):** one leg at a time ("nearer or farther?") learned nothing with the default training augmentation; with it off, 74% on held-back legs, but on the test frames no better than always answering A (the box on the image's left), which is the nearer leg on ~75% of the labels. The direction model is fine (85% sides with hand nearer answers). Best automatic: 77% on 89% of test frames (results.md, 2026-11-23).
- **Fixed (2026-11-23):** the side rules guessed on crossed legs (two boxes almost on top of each other, "further left" by a few pixels; wrong on 2 of 3 such test frames). Now they answer can't tell (`facing.apart`). Your answers + rule: 95% (38 of 40).

### 7. Pose model misses the swimmer underwater
- **Problem:** Swimmer found in only 74% of frames, mostly missed when fully underwater.
- **Impact:** This is the main problem the project is meant to solve (fine-tuning pose models for the pool).
- **Tried (2026-11-04):** The largest model of the same family (YOLO11x-pose, ~3x bigger) instead of YOLO11m-pose. No better: swimmer found 73.7% vs 74.1%. Each finds ~270 frames the other misses, but 714 pool frames (18%) are missed by both.
- **What the misses look like:** she lies flat at the surface (seen edge-on), dives under water in bubbles, or hasn't entered the pool yet (opening walk-on; that "miss" is correct).
- **Conclusion:** model size isn't the issue; the model has to be fine-tuned on pool frames.

### 11. Detector misses clear water above the blue (2026-11-02)
- **Problem:** In the start/end shots the detector puts the line ~10 px below the real surface.
- **Why:** It only looks for blue. Where the water rises above the blue tiles, the top of the water is clear, so it isn't counted.
- **Impact:** Small effect (~10 px, a few % of body height). A trained water segmentation model (pipeline step 3) should fix it.

### 19. Leg/arm detector doesn't carry over to new pools (2026-11-09)
- **Problem:** Trained on one pool (Junior Worlds 2026, Budapest), the 2-class detector scores mAP50 0.55 on held-out frames from that pool but 0.23 on Doha + Paris (legs 0.71 -> 0.37, arms 0.38 -> 0.09). It mostly misses limbs there.
- **Why (likely):** All 184 training frames come from one pool, one broadcast style and one water colour. Budapest 2024 (same city, close-up fan video) still scores 0.47, so it is the pool, not the close-ups.
- **Tried:** Stronger colour augmentation (hue/saturation/brightness) to imitate other water colours: new pools 0.21 vs 0.23, no gain. Colour alone isn't the gap.
- **Fix (partial, 2026-11-10):** Labeled 141 frames from 4 more pools (Fukuoka, Markham, Rome, Funchal). New pools: 0.23 -> 0.40 (legs 0.37 -> 0.56, arms 0.09 -> 0.24); Budapest pool unchanged or better.
- **Still open:** Arms stay weak (0.24) and legs' left/right is still a coin flip on new pools. Details: `experiments/limbs/results.md`.
- **Tried (2026-11-11):** Outline model trained 200 rounds: no gain (new pools boxes 0.34 vs 0.41), see #23.
- **Fix (partial, 2026-11-11):** Batch 3, 114 close-up frames from 5 more pools. Best model is now the outline model: boxes on new pools 0.45 (first detector 0.36, batch-2 detector 0.40 by Ultralytics' scorer); Paris 2025 0.28 -> 0.47 (detector). Doha stays ~0.33 (through-the-wall shots).
- **Diagnosis (2026-11-10):** mostly missed limbs, not loose boxes (62% of arms missed). Half of Doha's limbs are in underwater-window and very wide shots, which training doesn't have (2 of 27 found). Paris 2025 misses arms at the surface near the face/body. Both models were still improving at round 100.
- **Tried (2026-11-21):** Arm boxes from the pose model's points (alone 0.15-0.19 on new pools, merged 0.31), the outline model at 1280 px (0.28) and zoomed on her (0.23): no gain over 0.30. Paris arms are mostly found (25 of 31 at overlap >= 0.3; box edges in splash disagree); Doha's misses are through-the-wall shots, which need their own labeled frames.
