# F022: On tier M a few new units are also enough, but the old units add little on their own

- **Date:** 2026-12-24
- **Runs:** 014
- **Status:** Solid for the dev seeds on tier M.

## What we saw

Run 014 is run 013 on tier M (CIFAR-10, small CNN), after task 9 and after task 22. It loads the networks that run 010 saved. Every seed said "loaded the saved network", and the run ended with exit code 0.
Averages over 10 seeds. "Gain" is P of the repair minus P of no repair. "Share" is the gain as a share of the gain of "wake up, silent start".

### Group 1: wake up a share of the dead units

| Repair | After task 9: units | P | Gain | Share | After task 22: units | P | Gain | Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nothing | 0 | 29.2 | 0.0 | | 0 | 26.0 | 0.0 | |
| wake up 5% of dead units | 10 | 47.9 | +18.7 | 70% | 10 | 48.3 | +22.3 | 75% |
| wake up 10% | 20 | 52.6 | +23.4 | 88% | 20 | 51.8 | +25.8 | 87% |
| wake up 25% | 50 | 54.8 | +25.5 | 96% | 52 | 54.0 | +28.0 | 95% |
| wake up 50% | 101 | 55.4 | +26.2 | 98% | 104 | 55.3 | +29.3 | 99% |
| wake up, silent start (100%) | 201 | 56.0 | +26.7 | 100% | 208 | 55.6 | +29.6 | 100% |
| a brand new network | | 44.2 | | | | 44.1 | | |

1. **About 10 new units give 70 to 75 percent of the repair.** The network has 352 hidden units (32 + 64 + 256), so 10 is about 3 percent.
2. **A quarter of the dead units gives 95 percent or more,** at both repair points. Every share helps in 10 of 10 seeds.
3. Even 5 percent beats a brand new network in 6 of 10 seeds after task 9, and in 9 of 10 after task 22.
4. Stable accuracy is the same for every share: 47.3 after task 9, 46.6 after task 22.

### Group 2: which units do the learning?

All three arms start from the network repaired with "wake up, silent start". Only the test lesson differs. The last layer may always change.

| Lesson | After task 9: P | Gain | Share | After task 22: P | Gain | Share |
| --- | --- | --- | --- | --- | --- | --- |
| everything learns | 56.0 | +26.7 | 100% | 55.6 | +29.6 | 100% |
| only new units learn | 52.9 | +23.6 | 88% | 54.0 | +28.0 | 95% |
| only old units learn | 39.8 | +10.6 | 40% | 40.8 | +14.8 | 50% |
| only last layer learns | 35.1 | +5.8 | 22% | 38.5 | +12.5 | 42% |

5. **The new units do most of the learning:** 88 and 95 percent of the full gain. "Only new units learn" beats "only old units learn" in 10 of 10 seeds at both points.
6. **The old units add little beyond the last layer.** "Only old units learn" is above "only last layer learns" by 4.8 points after task 9 and by 2.3 points after task 22.
7. On tier M the last layer alone gains more than on tier S: +12.5 after task 22, in 10 of 10 seeds.

A seed took about 1 minute on an RTX PRO 6000.

## Source

Saved files in the bucket under `fade/exp-stage1-v4/stage1_m_units_point9/` and `fade/exp-stage1-v4/stage1_m_units_point22/`, with their `run.log`.

## What it means

- **The share result holds on both tiers.** A small part of the dead units gives almost the whole repair. 25 percent gives 95 percent on both tiers.
- **The answer about the old units differs between the tiers.** On tier S the old units alone reach 81 percent of the gain (F021). On tier M they reach 40 to 50 percent, and most of that comes from the last layer, which learns in every arm.
- So on tier M the old units seem to have lost much of their ability to learn, and on tier S they have not. Speculative: the CNN shares its filters over the whole picture, so its old units may be more fixed than the units of the small fully connected network. We have not tested this.

## Limits

- "Only old units learn" lets many more weights change than "only new units learn". The new units still win on both tiers.
- In "only old units learn" the new units still send their random signal, so they are not absent.
- The shares pick the dead units at random.
- Measured right after the repair. Dev seeds.

## Effect on the plan

- Claim K9 (25 percent of the dead units give at least 80 percent of the gain, on both tiers) passes: 95, 96 and 95 percent.
- Claim K8 (the old living units have lost learning ability) gets different answers on the two tiers: no on tier S, mostly yes on tier M. It is retired in the claims file of 2026-12-24 and replaced by a claim that holds on both tiers: the new units do most of the learning.
