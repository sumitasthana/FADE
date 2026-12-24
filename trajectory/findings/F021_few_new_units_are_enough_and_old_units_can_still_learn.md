# F021: A few new units are enough, and the old units can still learn once the new units are there

- **Date:** 2026-12-24
- **Runs:** 013
- **Status:** Solid for the dev seeds on tier S. Tier M is run 014, not run when this was written.

## What we saw

Run 013 loads the networks that run 009 saved (tier S, after task 22). It has two groups of new arms.
Averages over 10 seeds. "Gain" is P of the repair minus P of no repair, where P is the accuracy on the volatile classes after the test lesson.

### Group 1: wake up a share of the dead units

| Repair | Units woken | P | Gain | Share of the full gain | Beats a brand new network |
| --- | --- | --- | --- | --- | --- |
| nothing | 0 | 46.4 | 0.0 | | |
| wake up 5% of dead units | 18 | 76.9 | +30.5 | 0.71 to 0.96 per seed | 2 of 10 seeds |
| wake up 10% | 36 | 80.1 | +33.7 | 0.85 to 0.98 | 5 of 10 |
| wake up 25% | 90 | 81.5 | +35.1 | 0.89 to 0.98 | 7 of 10 |
| wake up 50% | 181 | 82.4 | +36.0 | 0.92 to 1.01 | 8 of 10 |
| wake up, silent start (100%) | 363 | 83.2 | +36.8 | 1 | 8 of 10 |
| a brand new network | | 80.3 | | | |

1. **18 new units give most of the repair.** That is about 6 units per layer, out of 256. The network has 768 hidden units, so 18 is about 2 percent of them.
2. Every share helps in 10 of 10 seeds. Stable accuracy stays at 85.5 for every share.
3. The gain grows fast at first and then levels off. 10 percent of the dead units gives 92 percent of the full gain on average.
4. After waking 5 percent, 44, 41 and 56 percent of the units per layer are still dead. The network learns well all the same.

### Group 2: which units do the learning?

All three arms start from the network repaired with "wake up, silent start". Only the test lesson differs: some weights may not change during it. A unit learns when its incoming weights change. The last layer may always change.

| Lesson | P | Gain | Seeds with gain above 0 |
| --- | --- | --- | --- |
| everything learns (wake up, silent start) | 83.2 | +36.8 | 10 of 10 |
| only new units learn | 82.9 | +36.5 | 10 of 10 |
| only old units learn | 76.1 | +29.7 | 10 of 10 |
| only last layer learns | 55.4 | +9.0 | 7 of 10 |

5. **The new units alone do all the learning that is needed.** "Only new units learn" is within 2 points of "everything learns" in 10 of 10 seeds.
6. **The old units alone also do most of it.** They reach 81 percent of the full gain. Without the new units, in "nothing", they gain 0.
7. "Only new units learn" beats "only old units learn" in 10 of 10 seeds, by 6.8 points on average.
8. **The last layer alone is not enough.** It gains +9.0, with a large spread: from -7.8 to +29.5 per seed.

The arms that also ran in run 011 give almost the same numbers here, on another GPU (A100 here, L4 there): "nothing" is 46.4 in both, and single seeds differ by less than 1 point. The saved network is the same, so only the short lesson can differ.
A seed took 1.0 minute.

## Source

The run log and table of notebook 013. Per-seed shares and counts are computed from the saved files in the bucket under `fade/exp-stage1-v4/stage1_s_units_point22/`.

## What it means

- **The old units have not lost their ability to learn.** Point 6 shows it: when new units exist, the old units alone recover most of the gain, even though the new units' own weights stay random and fixed. Without new units the same old units learn badly.
- So what the damaged network lacks is not units that can learn. It lacks fresh signals. The new units give new, varied responses to the pictures, and the old units can learn from them.
- This also explains run 011: resetting living units helped because it also created new units with fresh responses.
- **Very few new units are needed,** about 2 percent of the hidden units.

Speculative: after many tasks, the living units respond to the pictures in ways that are too similar to each other, or too fixed, so the layers after them have little to learn from. A few units with random new incoming weights add variety. The literature check names a similar idea: lower variety of the features (P1, P2, P14). We have not measured variety.

## Limits

- "Only old units learn" lets many more weights change than "only new units learn". Even so, the new units win in 10 of 10 seeds.
- In "only old units learn" the new units still send a signal, so they are not absent. The test shows that the old units can use new inputs, not that they could learn with no new units at all. "Nothing" shows that they cannot.
- The share arms pick the dead units at random. Which units are woken may matter at small shares.
- Measured right after the repair. Dev seeds, tier S.

## Effect on the plan

- Claim K8 ("the old living units have lost learning ability too") fails on tier S in its own terms: the old units alone reach 81 percent of the gain, not "little of it".
- Claim K9 ("25 percent of the dead units give at least 80 percent of the gain") passes on tier S: 95 percent. Even 5 percent gives 83 percent.
- The claims file should change after run 014 on tier M.
