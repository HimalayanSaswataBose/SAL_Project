# Run list (2026-10-29 14:12)

2026-10-30 03:35: the old pilot (section A, A', d512_L16) moved out of home to /share6/saswata.bose/SAL_Project/runs/old_pilots (README.txt there), with the crashed first attempt of the front-end pilot's fbank r256 SSL+VICReg run; home runs/ keeps only the current runs (front-end pilot = B2/B9, then B1/B3/B4/B8/B10/B11).

2026-10-31 00:56: the user: "Keep lr = 1e-3", "no requirement of no-pitch controls". LR pilot cancelled before it ran (no runs). Final chains restarted: --tasks emotion:pitch,intonation:pitch,speaker_id, settle 0, all four (fbank r64-256: 24 runs; others 36 each; 132 in all). The remaining no-pitch control runs (fbank intonation r8 base/vicreg) are not run. README 07d5594 committed locally (not pushed yet).
2026-10-31 00:54: the user: "Add pitch to emotion and repilot". All 4 final chains stopped 00:31 (no GPUs held). 3c3bdcc (pushed + synced on the user's OK): sweep task emotion:pitch (final emotion; plain emotion = fbank no-pitch control) and --lr. LR pilot (runs_pilot_lr / runs/pilot_lr): fbank, base, r16+r256, lr 1e-3/3e-4/1e-4, for emotion:pitch, intonation:pitch, speaker_id (18 runs); 2 chains (--lr-pilot). Reason: at 1e-3 the utterance-level runs fell apart after warmup (train loss back to ln K). Final sweeps wait for the user's LR choice; after it: emotion:pitch (both front ends), intonation:pitch + controls, speaker_id at the chosen LR.
2026-10-30 20:06: intonation with pitch (the user: option 2, then "Pitch branch"). --use-pitch was a no-op on fbank (Conv2dSubsampling4 never reaches input bins 79-81); 3f1e21e adds PitchEmbedding4 (frozen random, own seed stream, added to the front end's output; W0 unchanged, all recorded fingerprints rebuild), pushed to GitHub + home on the user's OK. New sweep task intonation:pitch (runs lora_r*_s0_pitch*, log sweep_pitch.log); plain intonation = no-pitch fbank control (at chance, 0.27-0.38 macro-F1). All 4 chains restarted: fbank emotion, intonation (control), intonation:pitch, speaker_id; patch emotion, intonation:pitch, speaker_id (patch no-pitch intonation never run).
2026-10-30 17:05: early-stopping patience 5 -> 20 for emotion, intonation and speaker ID (5b165e3, pushed to GitHub + home on the user's OK; the user: "yes, rerun after raising early-stopping patience"). Patience-5 runs that stopped before max_steps are retired to /share6/saswata.bose/SAL_Project/runs/old_pilots/patience5/ by the chains and rerun; those that reached max_steps stay. Affected so far: fbank emotion r64-r256 (10 of 12), fbank emotion r8-r32 (most), fbank intonation r64-r256 (the 6 started before 16:59:33). fbank chains restarted at 17:02 (adopting steps 48364.0, 48228.0).
2026-10-30 15:23: gnode097 drained (Kill task failed): a finished fbank r8 run hung in CUDA/UVM teardown from 14:10; session 47932 cancelled; no results lost.

Order = execution order (within a sweep: SSL conditions first, highest rank first; two runs per GPU).

## A. Pilot (phoneme, d1024_L4, fbank, seed 0, old code 4019cf3, LoRA scale 1 (alpha = r) for r8-r64; home: ~/SAL_Project/runs/phoneme/d1024_L4 -> runs/pilot/... at ~12:46)

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 1 | lora_r16_s0 | 16 | base | done, test macro-F1 0.8335 |
| 2 | lora_r16_s0_vicreg | 16 | vicreg | done, test macro-F1 0.8306 |
| 3 | lora_r16_s0_mrec | 16 | ssl | done, test macro-F1 0.8357 |
| 4 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | done, test macro-F1 0.8313 |
| 5 | lora_r64_s0_mrec | 64 | ssl | done, test macro-F1 0.8649 |
| 6 | lora_r32_s0_mrec | 32 | ssl | done, test macro-F1 0.8519 |
| 7 | lora_r8_s0_mrec | 8 | ssl | done, test macro-F1 0.8026 |
| 8 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | done, test macro-F1 0.8681 |
| 9 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | done, test macro-F1 0.8530 |
| 10 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | done, test macro-F1 0.7975 |
| 11 | lora_r64_s0 | 64 | base | done, test macro-F1 0.8603 |
| 12 | lora_r32_s0 | 32 | base | done, test macro-F1 0.8514 |
| 13 | lora_r8_s0 | 8 | base | done, test macro-F1 0.8033 |
| 14 | lora_r64_s0_vicreg | 64 | vicreg | done, test macro-F1 0.8666 |
| 15 | lora_r32_s0_vicreg | 32 | vicreg | done, test macro-F1 0.8512 |
| 16 | lora_r8_s0_vicreg | 8 | vicreg | done, test macro-F1 0.7984 |
| 17 | lora_r256_s0_mrec | 256 | ssl | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 18 | lora_r128_s0_mrec | 128 | ssl | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 19 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 20 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 21 | lora_r256_s0 | 256 | base | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 22 | lora_r128_s0 | 128 | base | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 23 | lora_r256_s0_vicreg | 256 | vicreg | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |
| 24 | lora_r128_s0_vicreg | 128 | vicreg | A' rerun, rsLoRA scale 4/sqrt(r), session 46296 (gnode097, 1 GPU) from 13:55 |

## A''. Front-end pilot (the user, 14:08-14:10): phoneme, current code 7ee19c8 (rsLoRA 4/sqrt(r), new seeding, epoch logs), seed 0, r16-r256 x 4 conditions on both front ends = 40 runs

Runs on scratch `/scratch/saswata.bose/SAL_Project/runs_pilot_frontends`, mirrored to `~/SAL_Project/runs/pilot_frontends`. A pilot only: it never counts toward B1-B14. Starts after A' (A' SSL runs finish ~18:35 in 46296; A' no-SSL runs then go first in the next session). ~35 GPU-hours: ~9 h on 4 GPUs.

2026-10-30 03:01: the user allows two sessions at once. One chain per front end now: fbank continues in 47251 (gnode105), patch started in 47407 (gnode103); at most 2 sessions and 4 GPUs in all.

2026-10-30 03:10: the user allows any number of sessions within 4 GPUs in all. Four chains: fbank r64-256 (47251, gnode105) and patch r64-256 (47407, gnode103) keep the final sweeps (held for GO); fbank r16,32 (47418, gnode097) and patch r16,32 (waiting for a GPU) are pilot only.

2026-10-30 03:23: r8 added (the user asked why r8 was missing): 8 more runs, r8 x 4 conditions x 2 front ends, in the B chains (now r8,16,32). A'' is 48 runs.

| # | Front end | Run | Rank | Condition | Status |
|---|---|---|---|---|---|
| P1 | fbank | lora_r256_s0_mrec | 256 | ssl | queued |
| P2 | fbank | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| P3 | fbank | lora_r128_s0_mrec | 128 | ssl | queued |
| P4 | fbank | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| P5 | fbank | lora_r64_s0_mrec | 64 | ssl | queued |
| P6 | fbank | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| P7 | fbank | lora_r32_s0_mrec | 32 | ssl | queued |
| P8 | fbank | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| P9 | fbank | lora_r16_s0_mrec | 16 | ssl | queued |
| P10 | fbank | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| P11 | fbank | lora_r256_s0 | 256 | base | queued |
| P12 | fbank | lora_r256_s0_vicreg | 256 | vicreg | queued |
| P13 | fbank | lora_r128_s0 | 128 | base | queued |
| P14 | fbank | lora_r128_s0_vicreg | 128 | vicreg | queued |
| P15 | fbank | lora_r64_s0 | 64 | base | queued |
| P16 | fbank | lora_r64_s0_vicreg | 64 | vicreg | queued |
| P17 | fbank | lora_r32_s0 | 32 | base | queued |
| P18 | fbank | lora_r32_s0_vicreg | 32 | vicreg | queued |
| P19 | fbank | lora_r16_s0 | 16 | base | queued |
| P20 | fbank | lora_r16_s0_vicreg | 16 | vicreg | queued |
| P21 | patch | lora_r256_s0_mrec | 256 | ssl | queued |
| P22 | patch | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| P23 | patch | lora_r128_s0_mrec | 128 | ssl | queued |
| P24 | patch | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| P25 | patch | lora_r64_s0_mrec | 64 | ssl | queued |
| P26 | patch | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| P27 | patch | lora_r32_s0_mrec | 32 | ssl | queued |
| P28 | patch | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| P29 | patch | lora_r16_s0_mrec | 16 | ssl | queued |
| P30 | patch | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| P31 | patch | lora_r256_s0 | 256 | base | queued |
| P32 | patch | lora_r256_s0_vicreg | 256 | vicreg | queued |
| P33 | patch | lora_r128_s0 | 128 | base | queued |
| P34 | patch | lora_r128_s0_vicreg | 128 | vicreg | queued |
| P35 | patch | lora_r64_s0 | 64 | base | queued |
| P36 | patch | lora_r64_s0_vicreg | 64 | vicreg | queued |
| P37 | patch | lora_r32_s0 | 32 | base | queued |
| P38 | patch | lora_r32_s0_vicreg | 32 | vicreg | queued |
| P39 | patch | lora_r16_s0 | 16 | base | queued |
| P40 | patch | lora_r16_s0_vicreg | 16 | vicreg | queued |

## HOLD: B1-B14 (every final sweep) start only after the user's approval (/share6/saswata.bose/SAL_Project/analysis/results/chain.go); no session is held meanwhile. They use rsLoRA (7ee19c8).

2026-10-30 03:28: the user approved B1, B3, B4, B8, B10, B11 (chain.go created); each runs split by rank across the four chains (r8,16,32 / r64,128,256). B2 and B9 = the front-end pilot A'' (runs/pilot_frontends, now r8-r256, the final phoneme results). B5-B7, B12-B14 (place_manner) skipped for now.

## B1. Final: emotion, fbank front end, seed 0 (24 runs) — APPROVED 2026-10-30 03:28

Runs: `/scratch/saswata.bose/SAL_Project/runs/emotion/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/emotion/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 25 | lora_r256_s0_mrec | 256 | ssl | queued |
| 26 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 27 | lora_r128_s0_mrec | 128 | ssl | queued |
| 28 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 29 | lora_r64_s0_mrec | 64 | ssl | queued |
| 30 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 31 | lora_r32_s0_mrec | 32 | ssl | queued |
| 32 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 33 | lora_r16_s0_mrec | 16 | ssl | queued |
| 34 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 35 | lora_r8_s0_mrec | 8 | ssl | queued |
| 36 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 37 | lora_r256_s0 | 256 | base | queued |
| 38 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 39 | lora_r128_s0 | 128 | base | queued |
| 40 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 41 | lora_r64_s0 | 64 | base | queued |
| 42 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 43 | lora_r32_s0 | 32 | base | queued |
| 44 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 45 | lora_r16_s0 | 16 | base | queued |
| 46 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 47 | lora_r8_s0 | 8 | base | queued |
| 48 | lora_r8_s0_vicreg | 8 | vicreg | queued |


## B2. Final: phoneme, fbank front end, seed 0 (24 runs) — = A'' front-end pilot (runs/pilot_frontends), not rerun

Runs: `/scratch/saswata.bose/SAL_Project/runs/phoneme/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/phoneme/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 49 | lora_r256_s0_mrec | 256 | ssl | queued |
| 50 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 51 | lora_r128_s0_mrec | 128 | ssl | queued |
| 52 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 53 | lora_r64_s0_mrec | 64 | ssl | queued |
| 54 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 55 | lora_r32_s0_mrec | 32 | ssl | queued |
| 56 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 57 | lora_r16_s0_mrec | 16 | ssl | done |
| 58 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | done |
| 59 | lora_r8_s0_mrec | 8 | ssl | queued |
| 60 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 61 | lora_r256_s0 | 256 | base | queued |
| 62 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 63 | lora_r128_s0 | 128 | base | queued |
| 64 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 65 | lora_r64_s0 | 64 | base | queued |
| 66 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 67 | lora_r32_s0 | 32 | base | queued |
| 68 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 69 | lora_r16_s0 | 16 | base | done |
| 70 | lora_r16_s0_vicreg | 16 | vicreg | done |
| 71 | lora_r8_s0 | 8 | base | queued |
| 72 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B3. Final: intonation, fbank front end, seed 0 (24 runs) — APPROVED 2026-10-30 03:28

Runs: `/scratch/saswata.bose/SAL_Project/runs/intonation/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/intonation/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 73 | lora_r256_s0_mrec | 256 | ssl | queued |
| 74 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 75 | lora_r128_s0_mrec | 128 | ssl | queued |
| 76 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 77 | lora_r64_s0_mrec | 64 | ssl | queued |
| 78 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 79 | lora_r32_s0_mrec | 32 | ssl | queued |
| 80 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 81 | lora_r16_s0_mrec | 16 | ssl | queued |
| 82 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 83 | lora_r8_s0_mrec | 8 | ssl | queued |
| 84 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 85 | lora_r256_s0 | 256 | base | queued |
| 86 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 87 | lora_r128_s0 | 128 | base | queued |
| 88 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 89 | lora_r64_s0 | 64 | base | queued |
| 90 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 91 | lora_r32_s0 | 32 | base | queued |
| 92 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 93 | lora_r16_s0 | 16 | base | queued |
| 94 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 95 | lora_r8_s0 | 8 | base | queued |
| 96 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B4. Final: speaker_id, fbank front end, seed 0 (24 runs) — APPROVED 2026-10-30 03:28

Runs: `/scratch/saswata.bose/SAL_Project/runs/speaker_id/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/speaker_id/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 97 | lora_r256_s0_mrec | 256 | ssl | queued |
| 98 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 99 | lora_r128_s0_mrec | 128 | ssl | queued |
| 100 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 101 | lora_r64_s0_mrec | 64 | ssl | queued |
| 102 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 103 | lora_r32_s0_mrec | 32 | ssl | queued |
| 104 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 105 | lora_r16_s0_mrec | 16 | ssl | queued |
| 106 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 107 | lora_r8_s0_mrec | 8 | ssl | queued |
| 108 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 109 | lora_r256_s0 | 256 | base | queued |
| 110 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 111 | lora_r128_s0 | 128 | base | queued |
| 112 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 113 | lora_r64_s0 | 64 | base | queued |
| 114 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 115 | lora_r32_s0 | 32 | base | queued |
| 116 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 117 | lora_r16_s0 | 16 | base | queued |
| 118 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 119 | lora_r8_s0 | 8 | base | queued |
| 120 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B5. Final: place_manner:manner, fbank front end, seed 0 (24 runs) — SKIPPED for now (the user, 2026-10-30)

Runs: `/scratch/saswata.bose/SAL_Project/runs/place_manner_manner/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/place_manner_manner/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 121 | lora_r256_s0_mrec | 256 | ssl | queued |
| 122 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 123 | lora_r128_s0_mrec | 128 | ssl | queued |
| 124 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 125 | lora_r64_s0_mrec | 64 | ssl | queued |
| 126 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 127 | lora_r32_s0_mrec | 32 | ssl | queued |
| 128 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 129 | lora_r16_s0_mrec | 16 | ssl | queued |
| 130 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 131 | lora_r8_s0_mrec | 8 | ssl | queued |
| 132 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 133 | lora_r256_s0 | 256 | base | queued |
| 134 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 135 | lora_r128_s0 | 128 | base | queued |
| 136 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 137 | lora_r64_s0 | 64 | base | queued |
| 138 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 139 | lora_r32_s0 | 32 | base | queued |
| 140 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 141 | lora_r16_s0 | 16 | base | queued |
| 142 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 143 | lora_r8_s0 | 8 | base | queued |
| 144 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B6. Final: place_manner:place, fbank front end, seed 0 (24 runs) — SKIPPED for now (the user, 2026-10-30)

Runs: `/scratch/saswata.bose/SAL_Project/runs/place_manner_place/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/place_manner_place/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 145 | lora_r256_s0_mrec | 256 | ssl | queued |
| 146 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 147 | lora_r128_s0_mrec | 128 | ssl | queued |
| 148 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 149 | lora_r64_s0_mrec | 64 | ssl | queued |
| 150 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 151 | lora_r32_s0_mrec | 32 | ssl | queued |
| 152 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 153 | lora_r16_s0_mrec | 16 | ssl | queued |
| 154 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 155 | lora_r8_s0_mrec | 8 | ssl | queued |
| 156 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 157 | lora_r256_s0 | 256 | base | queued |
| 158 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 159 | lora_r128_s0 | 128 | base | queued |
| 160 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 161 | lora_r64_s0 | 64 | base | queued |
| 162 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 163 | lora_r32_s0 | 32 | base | queued |
| 164 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 165 | lora_r16_s0 | 16 | base | queued |
| 166 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 167 | lora_r8_s0 | 8 | base | queued |
| 168 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B7. Final: place_manner:voicing, fbank front end, seed 0 (24 runs) — SKIPPED for now (the user, 2026-10-30)

Runs: `/scratch/saswata.bose/SAL_Project/runs/place_manner_voicing/d1024_L4/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/place_manner_voicing/d1024_L4/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 169 | lora_r256_s0_mrec | 256 | ssl | queued |
| 170 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 171 | lora_r128_s0_mrec | 128 | ssl | queued |
| 172 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 173 | lora_r64_s0_mrec | 64 | ssl | queued |
| 174 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 175 | lora_r32_s0_mrec | 32 | ssl | queued |
| 176 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 177 | lora_r16_s0_mrec | 16 | ssl | queued |
| 178 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 179 | lora_r8_s0_mrec | 8 | ssl | queued |
| 180 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 181 | lora_r256_s0 | 256 | base | queued |
| 182 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 183 | lora_r128_s0 | 128 | base | queued |
| 184 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 185 | lora_r64_s0 | 64 | base | queued |
| 186 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 187 | lora_r32_s0 | 32 | base | queued |
| 188 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 189 | lora_r16_s0 | 16 | base | queued |
| 190 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 191 | lora_r8_s0 | 8 | base | queued |
| 192 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B8. Final: emotion, patch front end, seed 0 (24 runs) — APPROVED 2026-10-30 03:28

Runs: `/scratch/saswata.bose/SAL_Project/runs/emotion/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/emotion/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 193 | lora_r256_s0_mrec | 256 | ssl | queued |
| 194 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 195 | lora_r128_s0_mrec | 128 | ssl | queued |
| 196 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 197 | lora_r64_s0_mrec | 64 | ssl | queued |
| 198 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 199 | lora_r32_s0_mrec | 32 | ssl | queued |
| 200 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 201 | lora_r16_s0_mrec | 16 | ssl | queued |
| 202 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 203 | lora_r8_s0_mrec | 8 | ssl | queued |
| 204 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 205 | lora_r256_s0 | 256 | base | queued |
| 206 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 207 | lora_r128_s0 | 128 | base | queued |
| 208 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 209 | lora_r64_s0 | 64 | base | queued |
| 210 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 211 | lora_r32_s0 | 32 | base | queued |
| 212 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 213 | lora_r16_s0 | 16 | base | queued |
| 214 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 215 | lora_r8_s0 | 8 | base | queued |
| 216 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B9. Final: phoneme, patch front end, seed 0 (24 runs) — = A'' front-end pilot (runs/pilot_frontends), not rerun

Runs: `/scratch/saswata.bose/SAL_Project/runs/phoneme/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/phoneme/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 217 | lora_r256_s0_mrec | 256 | ssl | queued |
| 218 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 219 | lora_r128_s0_mrec | 128 | ssl | queued |
| 220 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 221 | lora_r64_s0_mrec | 64 | ssl | queued |
| 222 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 223 | lora_r32_s0_mrec | 32 | ssl | queued |
| 224 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 225 | lora_r16_s0_mrec | 16 | ssl | queued |
| 226 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 227 | lora_r8_s0_mrec | 8 | ssl | queued |
| 228 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 229 | lora_r256_s0 | 256 | base | queued |
| 230 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 231 | lora_r128_s0 | 128 | base | queued |
| 232 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 233 | lora_r64_s0 | 64 | base | queued |
| 234 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 235 | lora_r32_s0 | 32 | base | queued |
| 236 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 237 | lora_r16_s0 | 16 | base | queued |
| 238 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 239 | lora_r8_s0 | 8 | base | queued |
| 240 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B10. Final: intonation, patch front end, seed 0 (24 runs) — APPROVED 2026-10-30 03:28

Runs: `/scratch/saswata.bose/SAL_Project/runs/intonation/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/intonation/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 241 | lora_r256_s0_mrec | 256 | ssl | queued |
| 242 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 243 | lora_r128_s0_mrec | 128 | ssl | queued |
| 244 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 245 | lora_r64_s0_mrec | 64 | ssl | queued |
| 246 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 247 | lora_r32_s0_mrec | 32 | ssl | queued |
| 248 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 249 | lora_r16_s0_mrec | 16 | ssl | queued |
| 250 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 251 | lora_r8_s0_mrec | 8 | ssl | queued |
| 252 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 253 | lora_r256_s0 | 256 | base | queued |
| 254 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 255 | lora_r128_s0 | 128 | base | queued |
| 256 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 257 | lora_r64_s0 | 64 | base | queued |
| 258 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 259 | lora_r32_s0 | 32 | base | queued |
| 260 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 261 | lora_r16_s0 | 16 | base | queued |
| 262 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 263 | lora_r8_s0 | 8 | base | queued |
| 264 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B11. Final: speaker_id, patch front end, seed 0 (24 runs) — APPROVED 2026-10-30 03:28

Runs: `/scratch/saswata.bose/SAL_Project/runs/speaker_id/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/speaker_id/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 265 | lora_r256_s0_mrec | 256 | ssl | queued |
| 266 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 267 | lora_r128_s0_mrec | 128 | ssl | queued |
| 268 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 269 | lora_r64_s0_mrec | 64 | ssl | queued |
| 270 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 271 | lora_r32_s0_mrec | 32 | ssl | queued |
| 272 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 273 | lora_r16_s0_mrec | 16 | ssl | queued |
| 274 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 275 | lora_r8_s0_mrec | 8 | ssl | queued |
| 276 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 277 | lora_r256_s0 | 256 | base | queued |
| 278 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 279 | lora_r128_s0 | 128 | base | queued |
| 280 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 281 | lora_r64_s0 | 64 | base | queued |
| 282 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 283 | lora_r32_s0 | 32 | base | queued |
| 284 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 285 | lora_r16_s0 | 16 | base | queued |
| 286 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 287 | lora_r8_s0 | 8 | base | queued |
| 288 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B12. Final: place_manner:manner, patch front end, seed 0 (24 runs) — SKIPPED for now (the user, 2026-10-30)

Runs: `/scratch/saswata.bose/SAL_Project/runs/place_manner_manner/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/place_manner_manner/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 289 | lora_r256_s0_mrec | 256 | ssl | queued |
| 290 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 291 | lora_r128_s0_mrec | 128 | ssl | queued |
| 292 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 293 | lora_r64_s0_mrec | 64 | ssl | queued |
| 294 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 295 | lora_r32_s0_mrec | 32 | ssl | queued |
| 296 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 297 | lora_r16_s0_mrec | 16 | ssl | queued |
| 298 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 299 | lora_r8_s0_mrec | 8 | ssl | queued |
| 300 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 301 | lora_r256_s0 | 256 | base | queued |
| 302 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 303 | lora_r128_s0 | 128 | base | queued |
| 304 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 305 | lora_r64_s0 | 64 | base | queued |
| 306 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 307 | lora_r32_s0 | 32 | base | queued |
| 308 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 309 | lora_r16_s0 | 16 | base | queued |
| 310 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 311 | lora_r8_s0 | 8 | base | queued |
| 312 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B13. Final: place_manner:place, patch front end, seed 0 (24 runs) — SKIPPED for now (the user, 2026-10-30)

Runs: `/scratch/saswata.bose/SAL_Project/runs/place_manner_place/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/place_manner_place/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 313 | lora_r256_s0_mrec | 256 | ssl | queued |
| 314 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 315 | lora_r128_s0_mrec | 128 | ssl | queued |
| 316 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 317 | lora_r64_s0_mrec | 64 | ssl | queued |
| 318 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 319 | lora_r32_s0_mrec | 32 | ssl | queued |
| 320 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 321 | lora_r16_s0_mrec | 16 | ssl | queued |
| 322 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 323 | lora_r8_s0_mrec | 8 | ssl | queued |
| 324 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 325 | lora_r256_s0 | 256 | base | queued |
| 326 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 327 | lora_r128_s0 | 128 | base | queued |
| 328 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 329 | lora_r64_s0 | 64 | base | queued |
| 330 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 331 | lora_r32_s0 | 32 | base | queued |
| 332 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 333 | lora_r16_s0 | 16 | base | queued |
| 334 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 335 | lora_r8_s0 | 8 | base | queued |
| 336 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## B14. Final: place_manner:voicing, patch front end, seed 0 (24 runs) — SKIPPED for now (the user, 2026-10-30)

Runs: `/scratch/saswata.bose/SAL_Project/runs/place_manner_voicing/d1024_L4_patch/<run>` on the node that runs them; mirror: `~/SAL_Project/runs/place_manner_voicing/d1024_L4_patch/<run>`

| # | Run | Rank | Condition | Status |
|---|---|---|---|---|
| 337 | lora_r256_s0_mrec | 256 | ssl | queued |
| 338 | lora_r256_s0_vicreg_mrec | 256 | ssl+vicreg | queued |
| 339 | lora_r128_s0_mrec | 128 | ssl | queued |
| 340 | lora_r128_s0_vicreg_mrec | 128 | ssl+vicreg | queued |
| 341 | lora_r64_s0_mrec | 64 | ssl | queued |
| 342 | lora_r64_s0_vicreg_mrec | 64 | ssl+vicreg | queued |
| 343 | lora_r32_s0_mrec | 32 | ssl | queued |
| 344 | lora_r32_s0_vicreg_mrec | 32 | ssl+vicreg | queued |
| 345 | lora_r16_s0_mrec | 16 | ssl | queued |
| 346 | lora_r16_s0_vicreg_mrec | 16 | ssl+vicreg | queued |
| 347 | lora_r8_s0_mrec | 8 | ssl | queued |
| 348 | lora_r8_s0_vicreg_mrec | 8 | ssl+vicreg | queued |
| 349 | lora_r256_s0 | 256 | base | queued |
| 350 | lora_r256_s0_vicreg | 256 | vicreg | queued |
| 351 | lora_r128_s0 | 128 | base | queued |
| 352 | lora_r128_s0_vicreg | 128 | vicreg | queued |
| 353 | lora_r64_s0 | 64 | base | queued |
| 354 | lora_r64_s0_vicreg | 64 | vicreg | queued |
| 355 | lora_r32_s0 | 32 | base | queued |
| 356 | lora_r32_s0_vicreg | 32 | vicreg | queued |
| 357 | lora_r16_s0 | 16 | base | queued |
| 358 | lora_r16_s0_vicreg | 16 | vicreg | queued |
| 359 | lora_r8_s0 | 8 | base | queued |
| 360 | lora_r8_s0_vicreg | 8 | vicreg | queued |

## 2026-10-31 02:28 — lr 3e-4 for the remaining final sweeps (the user: "change LR to 3e-4")
- Stopped the 4 chains (pids 11768-11771) and steps 49577.0 (gnode105) / 49641.0 (gnode096); sessions kept.
  Cancelled the orphaned pending salloc 49680 (a waiting chain's request for gnode096).
- chain.py --lr (backup chain.py.bak-0215): passes --lr to every final sweep; TAG and step names show it.
  Runs are named ..._lr3e-4 (tasks.sweep --lr), so the 1e-3 runs stay beside them under their old names.
- Kept at 1e-3 (finished): emotion:pitch r256 mrec + vicreg_mrec on fbank and patch; intonation:pitch fbank r64-256 (12).
  Cut off at 1e-3: patch emotion:pitch r128 mrec / vicreg_mrec -> *.partial-10310228 (mirror and gnode105 scratch);
  fbank r128 mrec / vicreg_mrec (4 min, never mirrored) -> *.partial-10310228 on gnode096 scratch (02:43).
- Restarted 02:28:52, all with --tasks emotion:pitch,intonation:pitch,speaker_id --no-pilot-ext --settle 0 --lr 3e-4:
  fbank r64-256 --job 49641, patch r64-256 --job 49577, fbank r8-32, patch r8-32 (no session). 144 runs.
- Phoneme stays at 1e-3 (done, stable). README 1439457 (local, not pushed).

## 2026-11-01 02:41 — final sweeps at lr 3e-4 all done (last chain ended 2026-10-31 22:10); no sessions held
- 144/144 results (emotion:pitch, intonation:pitch, speaker_id x fbank/patch x r8-256 x 4 conditions, seed 0).
- Means of test macro-F1 (fbank / patch): emotion CREMA-D .593/.586 (flat in rank and condition); RAVDESS .345/.187
  (VICReg raised RAVDESS F1 in 22/24 pairs); intonation .924/.916 (best steps 7500-10000); speaker ID .747/.747.
- Speaker ID dev (same chapters as train) saturates at 0.99-1.0 by step 1000-1500, test (held-out chapter) ~0.75:
  best_step = first checkpoint to hit 1.0, so checkpoint choice is effectively arbitrary. Raised with the user.

## 2026-11-01 ~03:05 — 1e-3 runs moved; speaker ID final checkpoints
- Moved 64 run dirs + 2 no-pitch sweep.logs (1.1 GB, 510 files) from ~/SAL_Project/runs to
  /share6/.../runs/old_pilots/lr1e-3/ (README.txt section added). Home now holds only the 144 _lr3e-4 runs + sweep logs.
- Speaker ID epochs/epoch_043.pt (step 10000, final weights) + best.pt: gnode105 12/12 present (CPU-only srun 51416).
  gnode095 (36 runs) busy: srun 51415 not granted within 5 min; retry.

## 2026-11-01 ~03:30 — the user: "remove RAVDESS, we are comparing only within dataset systems; make sure splits are non-leaky"
- Cancelled the gnode095 final-checkpoint check (51417): superseded by the speaker-ID dev fix.
- a2ede3c (local): RAVDESS out of download/features/labels/emotion eval/audit/README; speaker-ID split =
  held-out chapter (smallest with >= 25 utts) gives 20 test + 5 dev; train = other chapters (15,465 / 1,045 / 4,180).
  16 speakers' held-out chapter changed; 2,010 of 4,180 test utts unchanged. Audit: dev/test sessions in train 0/0.
- Leak review: LibriSpeech splits speaker-disjoint; books shared via other chapters (14 dev, 14 test books);
  identical transcripts train&test 4, dev&test 20 (other speakers). CREMA-D actor-disjoint, 12 sentences x every
  emotion (IEO has 3 extra intensity levels for non-neutral). Norm stats: train only. Emotion npz unchanged.
- Staged npz: scratchpad staging_tasks/ (deterministic: precompute.labels speaker_id()). NOT yet in
  ~/SAL_Project/data/tasks (nodes read there): needs the user's OK for push + data sync, then speaker-ID rerun.

## 2026-11-01 03:31 — the user: "push, sync, rerun speaker ID; keep the 4 sentences" (RAVDESS files: no answer -> kept)
- a2ede3c pushed (GitHub + home), ~/SAL_Project fast-forwarded 03:31. New speaker_id {train,dev,test}.npz copied
  into ~/SAL_Project/data/tasks/speaker_id/; old ones + old meta in old_pilots/speaker_id_same_session_dev/splits/.
- Old 48 speaker-ID runs (+ sweep.logs) -> old_pilots/speaker_id_same_session_dev/speaker_id/<enc>/.
  chain.py (backup .bak-0332): RETIRED_ROOTS; stale_cmd takes lrs and renames node copies <name>.same-session-dev-<time>
  (old copies: fbank r64-256 + patch on gnode095, fbank r8-32 on gnode105).
- 4 chains started 03:32:15: --tasks speaker_id --no-pilot-ext --settle 0 --lr 3e-4 (fbank/patch x r64-256/r8-32),
  outputs chain_spk_{fbank,patch}_{A,B}.out. fbank r64-256 got session 51441 on gnode105.
- Full audit (CPU-only srun 51442, gnode094): all clean; 4f880cd (local) = new splits_audit.json.

## 2026-11-01 ~04:50 — the user: "queue a full rank run to obtain baselines" -> all four conditions + head-only
- 8da394f (local): tasks.sweep --mode full|head (full_s0..., head_s0...; full: 1 lane, --max-frames 24000).
  Smoke-tested on gnode094 (CPU srun 51458): full 100% encoder trainable, head 0%, lr/conditions as intended.
- chain.py (backup .bak-0445): --tasks entries <task>@full / <task>@head after the plain tasks; FINAL_LR per task
  (3e-4 for emotion:pitch/intonation:pitch/speaker_id, phoneme default) unless --lr; SAL_REPO env for --plan.
- Plan per front end: chain A (r64-256) speaker_id then phoneme@full (4); chain B (r8-32) speaker_id then
  emotion:pitch/intonation:pitch/speaker_id @full (12) + all four @head (4). 40 runs total.
- 8da394f pushed + synced 04:46 (the user OK); 4 chains restarted 04:46:48 with the baselines queued (fbank A: --job 51441 --after-step 51441.0).

## 2026-11-01 23:30 — status
- Speaker-ID rerun (new held-out-chapter dev) done: 48/48, all to step 10000; dev .74-.80 tracks test (no saturation).
  LoRA test mean fbank .763 / patch .765; r8 ~.74-.76 -> r256 ~.77-.79.
- Full-rank speed measured: phoneme 51-89 min/run (SSL runs slower), emotion 11-19, intonation ~27 (1 lane). Far below the 1.5x guess.
- Done: phoneme full fbank 4 (.943-.945), patch 1 (mrec .939); emotion full 8 (.590-.649); intonation full patch 2 (.895/.892).
- Running: 52216 gnode103 (patch phoneme full), 52280 gnode105 (patch intonation full -> speaker full -> head),
  52374 gnode094 2 GPU (fbank intonation full -> speaker full -> head). Total 4 GPUs.

## 2026-11-02 02:25 — all baselines done (40/40); all chains exited, all sessions released (0 GPUs held)
- Last sessions: 52216 gnode103 (patch phoneme full, released 01:48), 52374 gnode094 2 GPU (released 01:43),
  52280 gnode105 (released 02:25).
- Run times: full phoneme 47-89 min, speaker 23-40, intonation 17-30, emotion 11-19; head phoneme 18-19, others 5-11 min.
- Test macro-F1 head | LoRA per-condition mean (r8 -> r256) | full (base/mrec/vicreg/vicreg_mrec):
  phoneme fbank .573 | .845-.847 (.80->.87) | .943/.944/.945/.945 ; patch .609 | .840-.846 | .938/.939/.942/.942
  intonation fbank .554 | .922-.925 | .911/.919/.914/.907 ; patch .572 | .911-.921 | .892/.895/.880/.892
  emotion fbank .528 | .582-.602 | .614/.639/.625/.649 ; patch .499 | .582-.592 | .643/.590/.629/.617
  speaker fbank .528 | .761-.765 (.74->.79) | .782/.785/.790/.802 ; patch .723 | .758-.771 (.73->.78) | .782/.784/.784/.782
- speaker_id fbank head: dev peaks .51 at step 1500 then falls to .38 (decoder overfits the random fbank encoder);
  patch head stable ~.71-.73.

## 2026-11-02 ~03:30 — the user: commit/push/sync; per-rank table; published reference points
- 2074c2b README Results section (head / LoRA r8-r256 / full; published best per corpus with model, params, refs). Pushed GitHub + home, ~/SAL_Project fast-forwarded.
- EmoBox CREMA-D fold_1: all 91 actors in both train and test (speaker-dependent), checked via the repo files.

## 2026-11-02 ~04:20 — phase 2: interpretability (the user: input attribution, Grad-CAM etc.; confusion analysis;
## waveform + wideband/narrowband spectrograms; F1-vs-log2(rank) plots; full-rank-equivalent rank)
- The scratch folder (then ~/sal_scratch, now analysis/results) was moved by the user at ~04:06; contents intact.
  chain.py then still pointed at the old home path (SALLOC_LOCK, GO, logs): fixed 05:2x, see below.
- Code (local commit 2cd1957, /share6 analysis/): attribution.py (IG, Grad-CAM, grad x input, occlusion; --verify
  rebuilds each model and checks test macro-F1), confusion.py, figures.py, summary.py, rank_plot.py.
  Node runs used a copy of the analysis code in the scratch folder (attr_code, PYTHONPATH), outputs to ~/SAL_Project/runs/attribution/.
- panphon 0.22.2 installed into ~/.venvs/sal (+ editdistance, munkres, unicodecsv; nothing upgraded).
- GPU sessions (4, at the limit): 52720, 52721, 52727 on gnode094; 52728 on gnode098. Runners attr_run2.sh: phoneme
  fbank/patch then emotion; speaker fbank/patch then intonation; each releases its session at the end.
- Rebuilt models match saved test macro-F1 within 0.001. IG completeness gap median 0.12-0.30 at 64 midpoint steps;
  testing Gauss-Legendre (analysis/results/ig_test).
- Confusion + rank plots done: analysis/results/phase2/{confusion.json, figures/}.

## 2026-11-02 ~05:20 — phase 2 status (scratch moved by the user to /share6; since 05:3x it is analysis/results)
- Node-side code/logs for this session: ~/.claude/jobs/4d62b6d8/tmp/attr (home, visible on nodes).
- Attribution done for all 40 models (4 tasks x 2 front ends x head/r8/r64/r256/full), outputs
  ~/SAL_Project/runs/attribution (542 MB after shrinking speaker example maps). All GPU sessions released.
- Rebuilt models match saved test macro-F1 within 0.001.
- IG completeness gap: small for full rank (phoneme 0.007/0.046), 0.1-0.5 for head/LoRA. Cause: zero baseline ->
  LayerNorm on zero-bias W0 switches within alpha~1e-3. More midpoint steps / Gauss-Legendre do not help; alpha=t^5
  halves it. Attribution profiles correlate >= 0.98 across quadrature rules, so aggregate profiles are kept; the gap
  is reported and occlusion (causal) is the cross-check.
- Local commits 2cd1957, (this) — NOT pushed.

## 2026-11-02 ~06:00 — phase 2 report committed locally (NOT pushed): 2cd1957, a83eff7, b9b0e4d, + power quadrature
- PHASE-2_FINDINGS.md; reports/phase2/ (attribution.json, confusion.json, 22 summary figs + 10 examples, 16 MB);
  full figure set in ~/SAL_Project/runs/attribution/figures (88 PNGs, 87 MB). Verify max diff .0024.

## 2026-11-02 05:27 — the user: "fix git tracking and chain.py pointing"
- .gitignore: the scratch folder ignored (local commit 8a8d34a; superseded by the analysis/results rules below).
- chain.py (backup chain.py.bak-0527): SCRATCH = the script's own folder;
  GO and SALLOC_LOCK there (login node; flock on /share6 NFSv4 tested OK). PILOT_CODE = SCRATCH/pilot_code, which nodes
  cannot read: run_pilot now refuses with a log line unless PILOT_CODE is under home (pilot finished 2026-10-29).
  --plan runs clean (0 runs to go). Launch: python3 /share6/saswata.bose/SAL_Project/analysis/results/chain.py ...
- Old one-off scripts were updated to the new address in the reorganisation below.

## 2026-11-02 05:35 — the user: "copy only the required code back to home to run pilots; keep figures and report in
## git, not everything; move sal_scratch to analysis/ and rename to results/; change all mentions"
- Scratch folder is now /share6/saswata.bose/SAL_Project/analysis/results (login node only). Git tracks phase2/ and
  this file only (.gitignore whitelist); reports/phase2 moved here (git mv). Local commit 96e41f9, not pushed.
- Home copy of the frozen pilot code: ~/SAL_Project/analysis/results/pilot_code (data -> home data, runs ->
  ~/SAL_Project/runs/pilot). Checked from gnode094 (CPU srun): reads data, sweep --dry-run works.
- chain.py (backup chain.py.bak-<time>): PILOT_CODE = REPO/analysis/results/pilot_code, PILOT_OUT = runs/pilot (new pilot
  runs; pilot_done() checks old_pilots and PILOT_OUT), GO/lock next to the script. --plan clean.
- Mentions updated: chain.py, old one-off scripts (login-side paths -> /share6/.../analysis/results; pilot_code -> the
  home copy), this file, memory notes; .bak-* backups and old logs left as they were.
- Leftover home stub ~/SAL_Project/sal_scratch (two runner logs) folded into analysis/results/*.home-stub.log and removed.

## 2026-11-02 05:58 — the user: redo the example figures (one 4 ms spectrogram, nothing drawn on waveform or
## spectrogram; explain the LoRA rows and Grad-CAM; why different palettes)
- figures.py: *_ig.png / *_gradcam.png per item, model rows on the spectrogram's Hz axis, labelled colour bars.
  132 PNGs in ~/SAL_Project/runs/attribution/figures/examples (old set replaced); 20 curated in the repo.
- Pitfall found: ~/SAL_Project now has analysis/ (synced), and cwd comes before PYTHONPATH, so a node run from
  ~/SAL_Project with PYTHONPATH=<copy> silently imports the synced (older) analysis/. Run from the copy's folder.
- Another instance of this session on ada-gw1 started 4 GPU sessions at 05:19 (52758-52761) and reran the phoneme
  attribution (same results); all released by 05:47. Not started from this (gw2) session.

## 2026-11-02 06:23 — the user: examples must state correct and predicted labels and be correct; include patch;
## the same samples correct across all models (fbank and patch)
- Selection (tmp/attr/select_correct.py): items all 10 models predict correctly, same for fbank and patch; 24-52% of
  sampled items qualify. attribution.py --examples recomputed their maps (GPU session 52793, gnode094, released):
  40 model runs, 0 wrong. 86 figures in ~/SAL_Project/runs/attribution/figures/examples; 20 curated in the repo.

## 2026-11-02 08:40 — the user: IG with non-degenerate baselines + per-item segment profiles; speaker pause test;
## update the report, commit, push, sync
- GPU: 4 sessions 52799-52802 (gnode094 x3, gnode098), 06:39-08:32, all released. 80 *_ig_{silence,blur}.npz written
  to ~/SAL_Project/runs/attribution (per-item profiles + example maps); pause test for 16 speaker models.
- IG gap head/LoRA <= .005 with silence/blur (zero: .12-1.25); full rank .01-.23 on intonation/emotion/speaker.
- Pause test: pauses-only 6-10% acc (fbank full 23%, chance .5%); removing pauses ~ removing equal speech
  (except patch head -.037); failing speakers stay failing. Channel hypothesis not supported.
- Example figures redrawn with blur-baseline IG (86 in home, 20 curated).

## 2026-11-02 19:22 — the user: "Delve deeper to explain the Speaker-ID performance"
- speaker_deep.py stats (CPU): session shift predicts failure (LTAS AUC .86); recall consistent across 58 runs (.90).
- speaker_deep.py probe: GPU session 53360 (gnode098) started 19:04 (estimate had said next day), done 19:20,
  released. Reduced CPU duplicate 53386 cancelled once the GPU run finished. u22 / u22-cpu: account hai not allowed.
- Findings: 5 new-session enrolment utterances -> .98-.997 for every model; LTAS removal .01-.31; oracle LTAS .82-.97;
  other speaker's LTAS -> 45-90% predicted as donor.

## 2026-11-02 21:23 — the user: t-SNE plots of the test and train sets per task for every model
- GPU sessions 54200 (gnode096, fbank) and 54201 (gnode098, patch), 20:53-20:58, released. Representations for
  64 models in ~/SAL_Project/runs/tsne (365 MB). t-SNE on CPU (ihub, 8 cores). 16 figures + tsne_knn.json in the repo.
