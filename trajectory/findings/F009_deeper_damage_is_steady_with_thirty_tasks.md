# F009: With 30 tasks the deeper damage is steady in every seed

- **Date:** 2026-12-21
- **Runs:** 005
- **Status:** Solid

## What we saw

Run 005 is the harder stream of run 004 with 30 tasks. The gate rules are the same:
a task counts when the new network beats the old network by 10 points or more,
and also beats the "new last layer" network by 10 points or more.

The gate passed with 10 of 10 seeds. Seeds 6 and 8, which did not pass in run 004, pass now.

| Seed | First task with rule 1 | First task with both rules | Tasks with both rules, of 30 | In tasks 20 to 29, of 10 | Largest gap | Largest last layer gap |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 4 | 11 | 17 | 10 | 57.8 | 66.5 |
| 1 | 7 | 13 | 17 | 10 | 66.2 | 52.3 |
| 2 | 4 | 9 | 17 | 10 | 52.2 | 53.0 |
| 3 | 6 | 15 | 12 | 9 | 48.4 | 40.6 |
| 4 | 7 | 14 | 15 | 10 | 44.6 | 46.8 |
| 5 | 6 | 15 | 14 | 10 | 53.5 | 54.0 |
| 6 | 16 | 20 | 9 | 9 | 44.5 | 46.0 |
| 7 | 12 | 21 | 9 | 9 | 72.8 | 58.0 |
| 8 | 8 | 17 | 11 | 9 | 60.0 | 52.6 |
| 9 | 6 | 13 | 13 | 9 | 65.4 | 62.3 |

Both rules hold, counted over all 10 seeds:

| Tasks | Checks where both rules hold |
| --- | --- |
| 0 to 9 | 1 of 100 |
| 10 to 19 | 38 of 100 |
| 20 to 29 | 95 of 100 |

At the last task, task 29:

| Seed | Old network | New last layer | New network |
| --- | --- | --- | --- |
| 0 | 25.4 | 16.7 | 83.2 |
| 1 | 36.1 | 36.2 | 76.7 |
| 2 | 23.4 | 36.4 | 70.7 |
| 3 | 37.3 | 48.3 | 72.9 |
| 4 | 36.3 | 34.2 | 80.9 |
| 5 | 28.4 | 35.7 | 79.9 |
| 6 | 44.5 | 29.4 | 75.4 |
| 7 | 32.9 | 35.0 | 92.4 |
| 8 | 31.2 | 47.2 | 91.2 |
| 9 | 30.0 | 20.8 | 83.2 |

"Memorized" is 21 to 25 percent at task 29 in every seed, where 20 means guessing.

## Source

The run log of run 005 and the result table of notebook 005. The first-task columns and the counts per ten tasks are counted by hand from the log.
The count per seed agrees with the column "tasks that pass" of the result table: 134 of 300 in total.

## What it means

- The deeper damage is real and steady. It is not a chance result of noisy single values, since it holds in 95 of 100 checks in the last ten tasks.
- This confirms F007, which rested on a thin result.
- The damage comes in two steps. First the old network falls behind, and a new last layer still repairs it. This starts between task 4 and task 16. Later the new last layer stops helping. This starts between task 9 and task 21.
- At the end a new last layer gives almost no repair. At task 29 the "new last layer" network is about as weak as the old network.
- F008 holds with more tasks: the network ends close to guessing on the random labels.

## Limits

- At the end the damage may be close to total. A test lesson of 1 epoch brings the old network to only 23 to 45 percent. If no repair method can help a network in this state, the comparison of methods has no room again, this time at the other end.
- We do not log the accuracy on the stable classes, the weight size or the share of dead units. So we cannot say what is broken inside the network.

## Effect on the plan

- Stage 0 is done. The stream for Stage 1 is the harder stream with 30 tasks and a 1 epoch test lesson.
- The repair point should sit where the deeper damage has started in most seeds, but is not yet total. Tasks 15 to 20 are the candidates. This needs a decision before `PREREG.md`.
