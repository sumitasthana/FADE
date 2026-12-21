# F011: Dead units and weights grow steadily, but the stable classes stay fine

- **Date:** 2026-12-21
- **Runs:** 006
- **Status:** Tentative

## What we saw

Run 006 is the harder stream with 30 tasks, as in run 005. It also saves numbers about the inside of the old network.
All numbers below are averages over the finished seeds, taken from the table "Inside the old network" of notebook 006.

| Task | Old network | New last layer | New network | Memorized | Stable | Dead L1 | Dead L2 | Dead L3 | Weight L1 | Weight L4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 82.7 | 84.1 | 78.2 | 44.2 | 87.8 | 35.0 | 7.3 | 11.4 | 0.114 | 0.238 |
| 5 | 72.5 | 83.1 | 82.1 | 44.7 | 85.4 | 37.5 | 10.5 | 28.1 | 0.263 | 0.576 |
| 10 | 68.0 | 78.2 | 80.4 | 34.2 | 85.1 | 40.2 | 26.2 | 42.3 | 0.356 | 0.743 |
| 15 | 55.3 | 74.5 | 78.8 | 29.7 | 86.0 | 43.4 | 35.1 | 51.4 | 0.424 | 0.912 |
| 20 | 44.8 | 64.2 | 80.5 | 25.0 | 85.3 | 45.2 | 39.7 | 56.5 | 0.474 | 1.048 |
| 25 | 34.6 | 49.8 | 80.7 | 22.1 | 85.3 | 46.3 | 41.7 | 60.7 | 0.510 | 1.110 |
| 29 | 31.0 | 40.1 | 80.7 | 21.7 | 85.1 | 46.4 | 43.4 | 62.2 | 0.534 | 1.143 |

Words: "Dead L1" is the share of dead units in hidden layer 1, in percent. A dead unit gives zero for every validation picture.
"Weight L4" is the typical weight size in layer 4, the last layer. "Stable" is the accuracy on unseen pictures of the stable classes.

1. **Stable classes:** between 84.5 and 87.8 at every task. No fall.
2. **Dead units:** they grow in all three hidden layers, most in layer 3 (11 to 62) and layer 2 (7 to 43). Layer 3 grows fastest in tasks 3 to 8, layer 2 in tasks 6 to 13.
3. **Weight size:** it grows in all four layers. From task 0 to task 29: layer 1 by 4.7 times, layer 2 by 3.6 times, layer 3 by 2.4 times, layer 4 by 4.8 times. The growth slows down but does not stop.
4. **Two steps of damage, on the averages:** the new network is 10 points ahead of the old network from task 6 on. It is 10 points ahead of the "new last layer" network from task 17 on.

## Per seed, from the run log

The gate passed with 10 of 10 seeds. Largest gap per seed: 40.5 to 66.7.

| Seed | First task with both gate rules | Tasks 20 to 29 with both rules, of 10 |
| --- | --- | --- |
| 0 | 13 | 10 |
| 1 | 14 | 9 |
| 2 | 9 | 10 |
| 3 | 12 | 10 |
| 4 | 14 | 9 |
| 5 | 17 | 10 |
| 6 | 24 | 5 |
| 7 | 16 | 6 |
| 8 | 23 | 6 |
| 9 | 17 | 10 |

Both rules hold in 85 of 100 checks in tasks 20 to 29. Run 005 had 95 of 100.

Number of seeds, of 10, where both rules hold at one task:

| Task | Run 006 | Run 005 |
| --- | --- | --- |
| 20 | 6 | 8 |
| 21 | 6 | 10 |
| 22 | 8 | 10 |
| 23 | 8 | 9 |
| 24 | 9 | 8 |
| 25 | 10 | 10 |

The seeds differ a lot in timing. The deeper damage starts at task 9 in seed 2 and at task 24 in seed 6.

## Source

The table "Inside the old network" and the run log of notebook 006. The per-seed columns are counted by hand from the log. The full per-seed numbers are in the bucket under `fade/exp-stage0-v6/stage0_randlabels_tasks30/`.

## What it means

- The network is not broken as a whole. It keeps doing its normal job on the stable classes to the end. What it loses is the ability to learn something new.
- The damage inside builds up slowly and from the first tasks on. There is no sudden break at one task.
- A new last layer keeps helping for a long time and then fades. On the averages it stops being a full repair near task 17, when more than half of the units in layer 3 are dead.

Speculative: a new last layer can only use what the layers before it pass on. When most units in layer 3 are dead, too little signal is left to learn the volatile classes quickly. We saw the two things happen together. We did not test that one causes the other.

## Why the status is only Tentative

- The numbers about the inside of the network are averages over the 10 seeds. We have not looked at them seed by seed. The seeds differ a lot in timing, so the averages hide part of the picture.
- Dead layer 1 is already 35 percent after the first task. We did not measure a brand new network, so we cannot say how much of this comes from training. Many pixels of these pictures are black, which alone can leave units without input.
- Dead units are counted on the validation pictures only.

## Effect on the plan

- The first candidate for the repair point was task 20, chosen from the averages. The log shows that a new last layer is still a full repair there in 4 of 10 seeds.
- Better candidate: task 22. Both gate rules hold there in 8 of 10 seeds in run 006 and in 10 of 10 in run 005. On the averages the old network scores 37.5, a new last layer 53.4 and a new network 78.6. 7 tasks are left to measure the repair.
- The timing differs between seeds, so no single task fits every seed.
- Decided on 2026-12-21: the repair point for Stage 1 on this stream is task 22.
- Methods that wake up dead units or shrink the weights fit the damage we see. This is a reason to keep them in the comparison.
