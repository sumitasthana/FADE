# F002: A 1 epoch test lesson shows the first drops, but single values are noisy

- **Date:** 2026-12-17
- **Run:** 002 (`002_stage0_gate_probe1`, config `configs/stage0_probe1.json`, code tag `exp-stage0-v2`)
- **Status:** Tentative

## What we saw

Only 2 of 10 seeds passed (seeds 4 and 5), so the gate failed again.
But the old network began to drop in the late tasks, in seeds 0, 2, 3, 4 and 5.

Example: seed 5. The old network scores 85 to 90 in tasks 0 to 5. After task 9 it scores 66.0, while the new network scores 84.0.

The measurement is noisy with a 1 epoch lesson. The new network alone swings from 59.9 to 94.2.
Example: seed 3 has a gap of -23.5 after task 0 and +9.8 after task 8.

## Source

The run log of seeds 0 to 8. The seed 9 values are read from run 003, whose first ten tasks give the same numbers.

## What it means

- The loss may build up slowly, and ten tasks may be too few.
- The pass rule "gap of 10 at any one task" can be met by luck when values swing this much. Trends across seeds are safer than single values.

## What came next

F003 tested 20 tasks.
