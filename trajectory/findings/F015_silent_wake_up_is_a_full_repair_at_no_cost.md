# F015: Waking up dead units with a silent start repairs the network fully and costs nothing on the stable classes

- **Date:** 2026-12-22
- **Runs:** 009
- **Status:** Solid for the dev seeds on tier S. One repair point, no check yet that the repair lasts.

## What we saw

Run 009 repeats run 008 (repair after task 22 on the harder stream, tier S) and adds two repairs.
One of them is "wake up, silent start". Like "wake up dead units", it gives every dead unit new incoming weights.
It also sets the weights that lead out of each woken unit to zero. So a woken unit sends nothing at first, and the network gives the same answers as before the repair.

Averages over 10 seeds:

| Repair | P | Gain | Seeds with gain above 0 | Stable | Weights moved |
| --- | --- | --- | --- | --- | --- |
| nothing | 46.4 | 0.0 | | 85.5 | 0% |
| wake up dead units | 78.7 | +32.4 | 10 of 10 | 59.6 | 22 to 38% |
| wake up, silent start | 83.2 | +36.9 | 10 of 10 | 85.5 | 26 to 42% |
| random noise, 20% | 76.7 | +30.3 | 10 of 10 | 81.9 | 20% |
| shrink weights, 40% | 66.8 | +20.4 | 10 of 10 | 72.3 | 40% |
| a brand new network | 80.3 | | | | |

Words: P is the accuracy on the volatile classes after the test lesson. "Gain" is P minus the P of "nothing". "Stable" is the accuracy on the stable classes right after the repair.

1. **No cost.** Stable accuracy after the silent start is the same as before the repair in every seed, to the last digit shown. The plain wake up loses 26 points.
2. **Better than the plain wake up in 10 of 10 seeds,** by 1.9 to 9.8 points.
3. **Better than a brand new network in 8 of 10 seeds** (not in seeds 0 and 2). On average 83.2 against 80.3.
4. **Best repair of the run.** It is ahead of random noise at 20% in 10 of 10 seeds. From the log, silent start against noise at 20%: 80.3/77.2, 84.6/79.8, 69.4/65.2, 80.5/70.3, 81.9/68.6, 84.4/83.6, 83.1/80.4, 91.6/89.0, 89.5/67.3, 87.0/85.1.

From the saved files: the repair resets 363 units per seed on average. After it, 5 to 8 percent of the units per layer are dead, down from 43 to 58 percent.
The "memorized" number stays at 25.1, the same as with no repair. So the network forgets nothing, and still learns the next task like a new one.

## Source

The run log and final table of notebook 009. The saved files are in the bucket under `fade/exp-stage1-v2/stage1_s_arms2_point22/`.

## What it means

- The lost learning ability on this stream can be given back completely, without forgetting anything and without touching the working part of the network.
- This is strong support for the idea that dead units are the main damage here (F011, F013). Bringing them back is enough.
- It is also the answer to the project question on this stream, from the other side: the network does not need to forget to learn again.

## Limits

- The idea is not new. The published method ReDo resets dead units and sets their outgoing weights to zero. What is new here is the comparison at task 22 of this stream against forgetting and blunt changes.
- P is measured right after the repair. We do not know if the woken units die again when training goes on.
- The old network before the repair differs from run 008: "nothing" scores 46.4 here and 38.3 there. The GPU differs (L4 here, A100 there). See F010. The order of the repairs is the same in both runs.
- Dev seeds, one tier, one repair point.

## Effect on the plan

- "Wake up, silent start" is the repair to beat from now on.
- Next questions: does it hold on tier M (run 010), and does it last when training goes on?
