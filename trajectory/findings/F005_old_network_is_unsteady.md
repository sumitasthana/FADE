# F005: After the loss starts, the old network is unsteady, not steadily worse

- **Date:** 2026-12-18
- **Run:** 003
- **Status:** Solid

## What we saw

After the loss starts, the score of the old network jumps up and down from one task to the next.

| Seed | Tasks | Old network score |
| --- | --- | --- |
| 0 | 16, 17, 18 | 51.7, 34.2, 67.5 |
| 1 | 16, 17, 18, 19 | 29.9, 57.4, 36.6, 78.2 |
| 8 | 17, 18, 19 | 34.8, 85.4, 47.4 |

In the same tasks, the new network stays within about 10 points of its usual score.

Seed 9 even recovers at the end: gaps of 3.1, 9.4, 6.7 and 3.5 in tasks 16 to 19.

## Source

The run log of run 003.

## What it means

One measurement at one task says little. Example: seed 8 looks healthy after task 18 and badly damaged after tasks 17 and 19.

The main measurement of the project, called P, is taken once after a repair. With swings this large, one value could make a repair look good or bad by luck. P needs to be steadier: an average over several tasks, or over several repeats of the test lesson with different picture order.

## Open question

Is the swing caused by the label change itself (some changes are harder than others) or by the picture order in the 1 epoch lesson? Repeating the test lesson with a different order at the same task would separate the two.
