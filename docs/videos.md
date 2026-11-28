# Videos

Downloaded with yt-dlp into `data/raw/` (not in git). 1080p, video only.

## Milestone 1 (waterline)

| File | Source | Event | Camera |
|------|--------|-------|--------|
| `solo.mp4` | [etyS7HGUXR8](https://youtu.be/etyS7HGUXR8) | Worlds 2025 Singapore, women's solo free (Iris Tió Casas) | underwater, at the water line |

## Milestone 2 (leg / hand detectors), camera above the water

**Train** (label frames from these). All three are the same event and pool: Junior Worlds 2026, Budapest.

| File | Source | Event | Length |
|------|--------|-------|--------|
| `jr2026_w_solo_free_prelim.mp4` | [HdSVdwObn2Y](https://www.youtube.com/live/HdSVdwObn2Y) | Junior Worlds 2026 (Budapest), women's solo free, prelims | 1:57:45 |
| `jr2026_w_solo_tech_final.mp4` | [1XsDoMfpUgQ](https://www.youtube.com/live/1XsDoMfpUgQ) | Junior Worlds 2026, women's solo tech, final | 2:18:35 |
| `jr2026_m_solo_tech_final.mp4` | [vlESM6gJ804](https://www.youtube.com/live/vlESM6gJ804) | Junior Worlds 2026, men's solo tech, final | 1:27:25 |

**Train, batch 2: more pools** (`data/raw/train2/`, 40 frames picked per video, project `M2 legs+arms - train2`).
Added because the batch-1 detector didn't carry over to new pools (docs/problems.md #19).

| File | Source | Event | Pool |
|------|--------|-------|------|
| `fukuoka2023_w_solo_free_final.mp4` | [EX2sh7m25kA](https://youtu.be/EX2sh7m25kA) | Worlds 2023, women's solo free final (Korean broadcast, 22 min) | Fukuoka, indoor |
| `fukuoka2023_tiocasas.mp4` | [cyb_aAoAbh0](https://youtu.be/cyb_aAoAbh0) | Worlds 2023, solo free final (Iris Tió Casas) | Fukuoka, indoor |
| `markham2025_alexandri.mp4` | [a7nBgowwgTg](https://youtu.be/a7nBgowwgTg) | World Cup 2025, solo tech (Vasiliki Alexandri) | Markham, green water |
| `rome2022_cerruti.mp4` | [v56xt7SuqYk](https://youtu.be/v56xt7SuqYk) | European Championships 2022, solo free (Linda Cerruti) | Rome, outdoor |
| `rome2022_planeix.mp4` | [T9h6n-FMsV0](https://youtu.be/T9h6n-FMsV0) | European Championships 2022, solo free (Eve Planeix) | Rome, outdoor |
| `funchal2025_men_solo_team.mp4` | [8_PY-4lLbgE](https://youtu.be/8_PY-4lLbgE) | European Championships 2025, men's solo + team free highlights (team part from 3:05 left out: 8 swimmers per frame) | Funchal, outdoor |

**Train, batch 3: close-ups from more pools** (`data/raw/train3/`, 15 frames per video, project
`M2 legs+arms - train3`). Added because the detector misses arms at the surface in close-ups
(Paris test videos), and the broadcasts above have few close-ups (docs/problems.md #19, #22).
Paris uploads from the same channel were left out (Paris is a test pool).

| File | Source | Event | Pool |
|------|--------|-------|------|
| `munich2026_jr_hungary.mp4` | [MNwUhidWpOo](https://youtu.be/MNwUhidWpOo) | European Junior Championships 2026, junior solo free (Blanka Barbócz), fan close-up | Munich |
| `munich2026_jr_men_spain.mp4` | [I4Y4JDRPhDQ](https://youtu.be/I4Y4JDRPhDQ) | same, junior men's solo tech (Eneko Sanchez Aguilar) | Munich |
| `munich2026_jr_ain.mp4` | [7vzB6eaeagk](https://youtu.be/7vzB6eaeagk) | same, solo free (Ekaterina Shtatnova) | Munich |
| `sweden2026_svalkvist.mp4` | [9v_IK7h_Olw](https://youtu.be/9v_IK7h_Olw) | Swedish Championship 2026, senior solo free (My Svalkvist), fan close-up | Sweden |
| `sweden2026_stellwall.mp4` | [FTWxTeYIL5c](https://youtu.be/FTWxTeYIL5c) | same, senior solo tech (Elvira Stellwall) | Sweden |
| `delfin2026_solo1.mp4` | [e_EmzTYc8Jo](https://youtu.be/e_EmzTYc8Jo) | Delfin Cup 2026, solo, fan close-up | Delfin Cup |
| `delfin2026_solo2.mp4` | [rdAXC80DcnE](https://youtu.be/rdAXC80DcnE) | same, another solo | Delfin Cup |
| `singapore2025_xu.mp4` | [wAr94OoALX4](https://youtu.be/wAr94OoALX4) | World Championships 2025, solo (Xu Huiyan), broadcast edit | Singapore |
| `jrworlds2024_krajcovicova.mp4` | [5hANWwnLR3U](https://youtu.be/5hANWwnLR3U) | Junior World Championships 2024, solo free final (Ana Krajcovicova), highlights | Junior Worlds 2024 |

Downloaded but not used: `fukuoka2023_platanioti.mp4` (MOwu3FoDJrg; Platanioti is the Doha test
swimmer), `markham2025_event.mp4` (VLn8r_WC_fc; mostly teams and ceremonies). Note: Platanioti
probably also swims in the 22-min Fukuoka final, a small swimmer overlap with the Doha test video.

**Test** (held out, never used for training). Doha and Paris are different pools from the training videos.

| File | Source | Event | Pool |
|------|--------|-------|------|
| `test/doha2024_worlds_platanioti.mp4` | [W5mwapLlD7I](https://youtu.be/W5mwapLlD7I) | Worlds 2024, solo free final (Evangelia Platanioti) | Doha |
| `test/budapest2024_wc_hoevertsz.mp4` | [fLRuDNBki-w](https://youtu.be/fLRuDNBki-w) | World Cup Super Final 2024, solo free (Kyra Hoevertsz) | Budapest (same city as training, maybe same pool: report its score separately) |
| `test/paris2025_wc_thean.mp4` | [OLUmdnntr7A](https://youtu.be/OLUmdnntr7A) | World Cup 2025, solo free (Rachel Thean) | Paris |
| `test/paris2026_wc_reijnen.mp4` | [EXtTiO2arfU](https://youtu.be/EXtTiO2arfU) | World Cup 2026, solo free (Noortje Reijnen) | Paris |

Note: the test videos are close-ups (fan uploads and a highlights clip); the training videos are
full broadcasts with wider shots. Doha has one underwater shot.

## Milestone 3 (leg height): phone videos from outside the water

Club solos filmed by spectators (phones / handheld cameras from the stands or pool deck), from
YouTube search (Instagram needs a login for browsing, docs/problems.md #31). `data/raw/phone/`,
test only. Used only for testing the model, not re-published.

| File | Source | What | Camera |
|------|--------|------|--------|
| `phone/bWPW03Z_pHw.mp4` | [bWPW03Z_pHw](https://youtu.be/bWPW03Z_pHw) | Artistic Swimming Solo Free 2026, Germany | close, from the stands |
| `phone/YKuoj-y0xeU.mp4` | [YKuoj-y0xeU](https://youtu.be/YKuoj-y0xeU) | Artistic Swimming Solo Free 2025, Germany | close, from the stands |
| `phone/voraAnhHc10.mp4` | [voraAnhHc10](https://youtu.be/voraAnhHc10) | Bianca Hofstatter (Westside), solo tech, 2022 French Open | from the stands, green water |
| `phone/gG9zbu-2TME.mp4` | [gG9zbu-2TME](https://youtu.be/gG9zbu-2TME) | 2018 NDB Aquacades, solo swim | pool deck, outdoor |
| `phone/zG_-YIK1p10.mp4` | [zG_-YIK1p10](https://youtu.be/zG_-YIK1p10) | Amy Campbell, solo (Chandelier) | far, across the pool (small swimmer) |

### Phone videos for training (2026-11-28)

10 more club solos filmed from the stands or pool deck, `data/raw/phone_train/`, for the leg height
training labels ("M3 leg height - train", ~8 frames each). None from the uploaders of the test
phone videos above (two of those are from the same uploader, kimsingu, whose other videos are left out).

| File | Source | What |
|------|--------|------|
| `phone_train/2b6jrYCv5BM.mp4` | [2b6jrYCv5BM](https://youtu.be/2b6jrYCv5BM) | Royal City club, 11-12 solo, Spring Watershow 2019 |
| `phone_train/2myBw3vqICE.mp4` | [2myBw3vqICE](https://youtu.be/2myBw3vqICE) | UK 12 and under solo, NAGS 2023 (far, across the pool) |
| `phone_train/Gtf7jPH99f8.mp4` | [Gtf7jPH99f8](https://youtu.be/Gtf7jPH99f8) | NZ Championships 2016, 12 & under solo |
| `phone_train/Hxl-6i8tr6A.mp4` | [Hxl-6i8tr6A](https://youtu.be/Hxl-6i8tr6A) | Toronto Synchro, 11-12 solo, 2016 |
| `phone_train/IIzgIJAb8q8.mp4` | [IIzgIJAb8q8](https://youtu.be/IIzgIJAb8q8) | Belgium solo, 2014 (far) |
| `phone_train/R2WhzpCG0x0.mp4` | [R2WhzpCG0x0](https://youtu.be/R2WhzpCG0x0) | French junior championships 2023, solo free |
| `phone_train/RoEYqmPtfio.mp4` | [RoEYqmPtfio](https://youtu.be/RoEYqmPtfio) | USA Junior Olympics 2023, 12U solo |
| `phone_train/eHiJ2q0TMIU.mp4` | [eHiJ2q0TMIU](https://youtu.be/eHiJ2q0TMIU) | Gardens Synchro, 9-10 solo |
| `phone_train/hn2fO7ODjgI.mp4` | [hn2fO7ODjgI](https://youtu.be/hn2fO7ODjgI) | Intermediate solos 10 & under (graphic overlay) |
| `phone_train/jDKQ8JIUKgY.mp4` | [jDKQ8JIUKgY](https://youtu.be/jDKQ8JIUKgY) | USA Junior Olympics 2016, solo |
