# F012: At equal weight change, unlearning is the worst repair. It mostly makes things worse.

- **Date:** 2026-12-21
- **Runs:** 008
- **Status:** Solid as a measurement. Tentative as an answer to the plan's claim C2 (see the last sections).

## What we saw

Run 008 trains one network per seed for 23 tasks on the harder stream. Then it repairs copies of that network in different ways and gives each copy the test lesson.
Three repairs come at fixed doses. The dose is how far the weights moved, as a share of their size.

"Gain" is P of the repair minus P of no repair, in points. P is the accuracy after the test lesson. Averages over 10 seeds:

| Dose | Shrink weights | Random noise | Unlearning |
| --- | --- | --- | --- |
| 5% | +2.8 | -0.6 | -16.0 |
| 10% | +7.6 | +18.4 | -11.1 |
| 20% | +12.5 | +37.1 | -2.2 |
| 40% | +25.2 | +32.9 | -14.4 |

Number of seeds, of 10, where the repair is better than no repair:

| Dose | Shrink weights | Random noise | Unlearning |
| --- | --- | --- | --- |
| 5% | 8 | 4 | 0 |
| 10% | 10 | 9 | 1 |
| 20% | 10 | 10 | 4 |
| 40% | 10 | 10 | 2 |

Seed by seed, at the same dose:

- Unlearning beats random noise in 0 of 40 pairs.
- Unlearning beats shrinking in 1 of 40 pairs (seed 0 at 20%).

Unlearning also damages the stable classes most. Accuracy on the stable classes right after the repair, averages:

| Dose | Shrink weights | Random noise | Unlearning |
| --- | --- | --- | --- |
| no repair | 85.3 | 85.3 | 85.3 |
| 5% | 84.7 | 85.0 | 80.5 |
| 10% | 83.9 | 84.2 | 72.2 |
| 20% | 81.8 | 78.8 | 56.5 |
| 40% | 72.0 | 67.3 | 39.2 |

After unlearning at 5%, P is 22.4 on average. 20 means guessing. So the network learns almost nothing in the test lesson.

## Check from the saved results: unlearning forgets too much

"Memorized" right after the repair, averages over 10 seeds. 20 means guessing.

| Dose | Shrink weights | Random noise | Unlearning |
| --- | --- | --- | --- |
| no repair | 23.6 | 23.6 | 23.6 |
| 5% | 23.7 | 22.6 | 3.1 |
| 10% | 23.7 | 21.7 | 0.3 |
| 20% | 23.4 | 20.4 | 9.1 |
| 40% | 22.9 | 10.7 | 7.7 |

After unlearning the network is far below guessing. It does not act as if it never saw the labels. It actively avoids them. Unlearning reached its dose in every seed, after 135 to 319 steps on average.

## Source

The run log and the final table of notebook 008. The pair counts are counted by hand from the log. The full per-seed numbers are in the bucket under `fade/exp-stage1-v1/stage1_s_dose_point22/`.

## What it means

- The direction of the change matters, not only its size. Three repairs with the same dose give very different results.
- But the direction that the plan expected to be best is the worst one here. Claim C2 says that forgetting old labels restores learning ability better than a blunt change of the same size. On this stream, with this unlearning method, the opposite holds.

## Why this is not yet a final "no" to claim C2

1. **There is almost nothing to forget.** At task 22 the network knows only about 23 percent of the random labels, where 20 means guessing (F008). Unlearning pushes the network away from labels that it never learned.
2. **The unlearning method is the simplest one.** It raises the loss on the old labels without any limit. The table above shows the result: "memorized" falls far below guessing. Speculative: the outputs for the volatile classes grow very large in the wrong direction, and the short test lesson cannot bring them back. A method with a limit, for example "push the outputs toward equal chances for all five classes", may behave differently.
3. **One repair point, one stream, dev seeds only.**

## Effect on the plan

- Claim C2 as written has no support on this stream. It needs either a stream where the network really memorizes the old labels, or a gentler unlearning method, before it gets a fair test.
- The blunt repairs are strong (F013). Any forgetting method must now beat random noise at a dose of 20%, which is a hard target: +37.1 points, 10 of 10 seeds.
