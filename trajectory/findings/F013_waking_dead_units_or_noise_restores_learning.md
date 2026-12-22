# F013: Waking up dead units, or adding enough random noise, gives back almost all learning ability

- **Date:** 2026-12-21
- **Runs:** 008
- **Status:** Solid for the dev seeds. The reason is Speculative.

## What we saw

Same run as F012: repair after task 22 on the harder stream, then the test lesson. Averages over 10 seeds:

| Repair | P | Gain | Seeds with gain above 0 | Stable | Weights moved |
| --- | --- | --- | --- | --- | --- |
| nothing | 38.3 | 0.0 | | 85.3 | 0% |
| new last layer | 54.3 | +15.9 | 9 of 10 | 15.6 | 18 to 27% |
| wake up dead units | 79.1 | +40.7 | 10 of 10 | 62.8 | 24 to 37% |
| random noise, 10% | 56.7 | +18.4 | 9 of 10 | 84.2 | 10% |
| random noise, 20% | 75.4 | +37.1 | 10 of 10 | 78.8 | 20% |
| random noise, 40% | 71.2 | +32.9 | 10 of 10 | 67.3 | 40% |
| shrink weights, 40% | 63.5 | +25.2 | 10 of 10 | 72.0 | 40% |
| a brand new network | 80.3 | | | | |

Words: P is the accuracy after the test lesson. "Gain" is P minus the P of "nothing". "Stable" is the accuracy on the stable classes right after the repair, before the test lesson.

1. **Waking up dead units** brings P to 79.1. A brand new network reaches 80.3. So this repair closes almost the whole gap, in every seed.
2. **Random noise at 20%** comes close: 75.4. It costs less stable accuracy than waking up dead units (78.8 against 62.8).
3. **More noise is not better.** At 40% the gain is smaller than at 20%, and stable accuracy falls further.
4. **Noise works like a switch at 10%.** The gain per seed is either large or near zero: 21.9, 41.0, 1.8, -1.6, 42.6, 7.3, 8.9, 29.4, 27.0, 5.7. At 5% it does nothing in any seed. At 20% it works in every seed.
5. **Shrinking** helps a little more with every dose, without a jump: +2.8, +7.6, +12.5, +25.2.
6. **A new last layer** helps least of the fixed repairs and destroys the stable classes (15.6), since the same layer reads them out.
7. Noise beats shrinking at the same dose in 8 of 10 seeds at 10%, in 10 of 10 at 20%, and in 7 of 10 at 40%.

The seeds start from different damage. P of "nothing" goes from 21.8 (seed 2) to 67.3 (seed 6). This fits F011, where the deeper damage starts at task 9 in seed 2 and at task 24 in seed 6.

## Source

The run log and the final table of notebook 008. Counts per seed are made by hand from the log. Full numbers: bucket, `fade/exp-stage1-v1/stage1_s_dose_point22/`.

## What it means

- The lost learning ability can be repaired at task 22. The damage is not final.
- The repair that targets dead units directly is the best one. This supports the idea from F011 that dead units are the main damage.

Speculative: random noise works because it also wakes up dead units. A dead unit gives zero for every picture. A small push to its weights is not enough to make it give a signal again, a larger push is. That would explain the switch between 5% and 20%. The saved results hold the dead units after each repair, so we can check this without a new run.

Speculative: waking up dead units costs 22 points of stable accuracy because the woken units keep their old outgoing weights. They now send a random signal into the next layer. Setting the outgoing weights of a woken unit to zero should remove this cost. The published method ReDo does it this way.

## Check from the saved results: dead units after each repair

Share of dead units right after the repair, in percent, averages over 10 seeds:

| Repair | P | Dead layer 1 | Dead layer 2 | Dead layer 3 |
| --- | --- | --- | --- | --- |
| nothing | 38.3 | 45.8 | 41.1 | 59.0 |
| wake up dead units | 79.1 | 4.5 | 6.6 | 10.5 |
| random noise, 5% | 37.8 | 33.8 | 40.9 | 58.3 |
| random noise, 10% | 56.7 | 21.8 | 39.2 | 56.4 |
| random noise, 20% | 75.4 | 16.2 | 36.2 | 52.6 |
| random noise, 40% | 71.2 | 11.9 | 28.5 | 43.6 |
| shrink weights, 40% | 63.5 | 45.8 | 41.4 | 59.3 |
| new last layer | 54.3 | 45.8 | 41.1 | 59.0 |

- Waking up dead units resets 356 units per seed on average. Some are dead again at once, so 4 to 11 percent stay dead.
- Noise wakes units in layer 1. It wakes very few in layers 2 and 3. At 20% more than half of layer 3 is still dead, and P is 75.4.
- Shrinking wakes no unit at all and still gains 25 points at 40%.
- At a noise dose of 10% the seeds with a large gain do not have fewer dead units than the seeds with no gain.

So the guess above is only partly right. Dead units are one part of the damage, not all of it. Noise and shrinking repair something else as well. Speculative: large weights are the second part, since shrinking helps more with every dose.

## Limits

- P is measured once, right after the repair. We do not know if the repair lasts when training goes on.
- Stable accuracy is measured before the test lesson. We do not know how much of it comes back with more training.
- "Wake up dead units" and "new last layer" have no fixed dose. Their weight change is 18 to 37%, so compare them with the 20% and 40% lines.
- Dev seeds only. No statistics yet.

## Effect on the plan

- The project question changes. "Does forgetting beat a blunt change of the same size?" gets a "no" on this stream (F012). The stronger story in the data is: the damage is dead units, and any change that wakes them up repairs the network.
- Next checks that need no new training once checkpoints exist: dead units after each repair, waking up dead units with outgoing weights set to zero, and a noise arm that touches only the dead units.
