# F017: On tier M, waking up dead units makes the old network learn better than a brand new one

- **Date:** 2026-12-22
- **Runs:** 010
- **Status:** Solid for the dev seeds. No check yet that the repair lasts.

## What we saw

Run 010 is Stage 1 on tier M (CIFAR-10, small CNN) with the same repairs as run 009. It has two repair points: after task 9 and after task 22.
Averages over 10 seeds:

| Repair | P after task 9 | Gain | Stable | P after task 22 | Gain | Stable |
| --- | --- | --- | --- | --- | --- | --- |
| nothing | 29.2 | 0.0 | 47.3 | 26.2 | 0.0 | 46.6 |
| new last layer | 36.2 | +7.0 | 11.7 | 29.2 | +3.0 | 11.7 |
| wake up dead units | 55.0 | +25.8 | 46.7 | 54.5 | +28.2 | 45.9 |
| wake up, silent start | 55.8 | +26.6 | 47.3 | 55.2 | +29.0 | 46.6 |
| random noise, 5% | 32.0 | +2.8 | 47.4 | 38.5 | +12.3 | 46.4 |
| random noise, 10% | 44.6 | +15.4 | 46.9 | 48.9 | +22.7 | 45.9 |
| random noise, 20% | 53.6 | +24.4 | 46.2 | 52.9 | +26.7 | 44.5 |
| random noise, 40% | 51.9 | +22.8 | 41.6 | 46.7 | +20.5 | 37.8 |
| shrink weights, 40% | 36.8 | +7.6 | 36.1 | 30.6 | +4.4 | 27.8 |
| a brand new network | 43.9 | | | 44.0 | | |

Words: P is the accuracy on the volatile classes after the test lesson. "Gain" is P minus the P of "nothing". "Stable" is the accuracy on the stable classes right after the repair.

1. **Both wake up repairs help in 10 of 10 seeds, at both points.**
2. **The repaired old network beats a brand new network in 10 of 10 seeds, at both points,** by about 11 points on average. On tier S it was 3 points (F015).
3. **The silent start again costs nothing on the stable classes.** On tier M the plain wake up also costs little (0.6 points), so the two are close here.
4. **Dead units go away.** Before the repair 70 to 73 percent of layer 3 and 43 percent of the second conv layer are dead. After it, 3 percent and under 1 percent. About 200 units and channels are reset per seed.
5. **Random noise at 20% comes close** (+24.4 and +26.7) and also wakes units: dead layer 3 falls to about 50 percent.
6. **Shrinking helps little on tier M** (+0.2 to +7.6) and costs stable accuracy. On tier S it gained up to +25.
7. **A new last layer helps little** and destroys the stable classes.

The second config loaded the checkpoint of the first for every seed: "loaded the saved network after task 9". So checkpoint reuse works with the real bucket.
Machine: NVIDIA RTX PRO 6000 Blackwell. 7 to 11 minutes per seed.

## Source

The files `seed0.json` to `seed9.json` and `run.log` in the bucket under `fade/exp-stage1-v2/stage1_m_arms2_point9/` and `fade/exp-stage1-v2/stage1_m_arms2_point22/`. The averages are computed from these files.

## What it means

- The result of F015 holds on a second data set and a second kind of network. Bringing dead units back is enough to restore the lost learning ability.
- The repaired network is better than a new one. Speculative: it keeps what its first layers learned about pictures, and a new network has to learn this from zero in one short lesson.
- Shrinking is not a general repair. It worked on tier S only.

## Limits

- A brand new network scores only 44 after the 1 epoch lesson. With a longer lesson it would score higher, and its distance to the repaired network could shrink or turn around.
- P is measured right after the repair. We do not know if the repair lasts when training goes on.
- The silent start follows the published method ReDo. The result is a confirmation on our stream, not a new method.
- Dev seeds only. No statistics yet.

## Effect on the plan

- "Wake up, silent start" is the best repair on both tiers.
- The next question is whether it lasts: train on for some tasks after the repair and measure again.
