# F003: With 20 tasks the loss is clear

- **Date:** 2026-12-18
- **Run:** 003 (`003_stage0_gate_probe1_tasks20`, config `configs/stage0_probe1_tasks20.json`, code tag `exp-stage0-v3`)
- **Status:** Solid

## What we saw

All 10 seeds passed. The largest gap per seed lies between 33.0 and 58.4 points.

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Largest gap | 48.1 | 46.6 | 33.8 | 37.7 | 41.1 | 49.6 | 33.0 | 58.4 | 49.8 | 38.8 |

A check is one measurement after one task in one seed.

| Tasks | Checks with a gap of 10 or more |
| --- | --- |
| 0 to 9 | 2 of 100 |
| 10 to 19 | 68 of 100 |

Example: seed 7, after task 18: old network 32.4, new network 90.8, gap 58.4.

## Why this is not luck

- In tasks 0 to 8 the largest gap in any seed is 9.8 points. In tasks 10 to 19 every seed reaches 33 or more.
- The pattern repeats in every seed.
- The first ten tasks give exactly the same numbers as run 002, so the code repeats its results.

## Source

The run log of run 003, counted by hand. To confirm from the saved files, run `experiments/stage0_trend.py`. Its table goes to `trends/stage0_probe1_tasks20.md`.

## What it means

The Stage 0 gate is passed with this setup: 1 epoch test lesson, 20 tasks. This differs from the plan, which says 5 epochs and ten tasks. The plan must be updated before `PREREG.md` is written.
