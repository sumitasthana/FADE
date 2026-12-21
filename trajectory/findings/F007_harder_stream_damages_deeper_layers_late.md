# F007: The harder stream damages the deeper layers, but only late

- **Date:** 2026-12-18
- **Runs:** 004
- **Status:** Solid, confirmed by run 005. See F009.

## What we saw

Run 004 uses the harder stream: in training, every picture of a volatile class gets its own random label, new at every task.
The gate has two rules that must hold at the same task:

1. The new network beats the old network by 10 points or more.
2. The new network beats the "new last layer" network by 10 points or more.

Rule 2 checks that a new last layer alone does not repair the loss.

The gate passed with 8 of 10 seeds. This is exactly the number needed. Seeds 6 and 8 did not pass.

| Seed | First task with rule 1 | First task with both rules | Tasks with both rules, of 20 | Largest gap | Largest last layer gap |
| --- | --- | --- | --- | --- | --- |
| 0 | 4 | 13 | 6 | 36.4 | 21.1 |
| 1 | 6 | 14 | 5 | 53.6 | 24.9 |
| 2 | 3 | 9 | 6 | 53.9 | 30.9 |
| 3 | 5 | 12 | 5 | 42.5 | 29.1 |
| 4 | 7 | 14 | 3 | 45.7 | 15.9 |
| 5 | 6 | 17 | 3 | 42.0 | 15.8 |
| 6 | 16 | never | 0 | 14.7 | 3.3 |
| 7 | 7 | 16 | 3 | 47.4 | 20.8 |
| 8 | 11 | never | 0 | 31.8 | 6.3 |
| 9 | 7 | 17 | 3 | 52.9 | 16.8 |

"Last layer gap" is the new network minus the "new last layer" network, in points.

At the last task, task 19, the last layer gap is 10 or more in 8 of 10 seeds:
16.9, 12.2, 23.2, 27.3, 15.9, 11.9, 0.3, 19.4, 5.9, 16.8 for seeds 0 to 9.

## Source

The run log of run 004 and the result table of notebook 004. The first-task columns are counted by hand from the log.

## What it means

- The first loss comes earlier than in run 003. There it started between task 9 and task 12 (F004). Here it starts between task 3 and task 7 in 8 of 10 seeds.
- The early loss is still repaired by a new last layer, as in F006.
- Later, the "new last layer" network also falls behind the new network. So the damage now reaches the layers before the last one. This is what run 004 was built to show.
- The deeper damage comes late, between task 9 and task 17, and it is still growing at task 19.

## Why the status is only Tentative

- 8 of 10 is the lowest passing count.
- One value at one task is noisy. Example: in seed 3 the new network scores 59.8 at task 0 and 76.6 at task 1. A swing like this can make a last layer gap of 10 by chance.
- Seeds 4, 5, 7 and 9 pass at only 3 of 20 tasks, and the largest last layer gap of seeds 4 and 5 is near 16.
- The stronger sign is the end of the run: 8 of 10 seeds have a last layer gap of 10 or more at task 19.

## Effect on the plan

- The repair point of Stage 1 must come after the deeper damage starts. With 20 tasks that leaves very few tasks.
- A longer stream, for example 30 tasks, would show if the deeper damage keeps growing and if seeds 6 and 8 follow.
- The measurement needs an average over several new networks or several tasks, as F005 already says.
