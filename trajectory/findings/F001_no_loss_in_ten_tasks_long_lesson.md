# F001: No loss in ten tasks with a 5 epoch test lesson

- **Date:** 2026-12-17
- **Run:** 001 (`001_stage0_gate_probe5`, config `configs/stage0.json`, code tag `exp-stage0-v1`)
- **Status:** Solid for the 6 seeds seen

## What we saw

The old network learned the next task as well as a new network, and often a little better.
The largest gap in any finished seed was 2.2 points. The gate needs 10.

| Seed | Largest gap |
| --- | --- |
| 0 | +2.2 |
| 1 | +0.8 |
| 2 | +0.2 |
| 3 | +1.7 |
| 4 | +1.8 |
| 5 | -0.1 |

Most gaps were negative. Example: seed 5, after task 9: old network 89.5, new network 80.7.

## Source

The run log of seeds 0 to 5, and 9 of 10 tasks of seed 6. The final table of this run was not recorded.

## What it means

The gate as written in the plan (5 epoch lesson, ten tasks) fails. Either there is no loss in ten tasks, or a 5 epoch lesson is long enough to hide it.

Speculative: the pictures never change, so the old network already knows how to see them. It only has to relearn which label goes with which class.

## What came next

F002 tested a shorter lesson.
