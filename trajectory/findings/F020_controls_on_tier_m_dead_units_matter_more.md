# F020: On tier M the controls agree on noise, and dead units matter more than on tier S

- **Date:** 2026-12-22
- **Runs:** 012
- **Status:** Solid for the dev seeds on tier M.

## What we saw

Run 012 is the control run of F019 on tier M (CIFAR-10, small CNN), after task 9 and after task 22. It loads the networks that run 010 saved.
Averages over 10 seeds:

| Repair | Gain after task 9 | Stable | Gain after task 22 | Stable | Units reset |
| --- | --- | --- | --- | --- | --- |
| nothing (P 29.1 and 26.4) | 0.0 | 47.3 | 0.0 | 46.6 | |
| wake up, silent start (all dead units) | +26.7 | 47.3 | +29.4 | 46.6 | 201 and 208 |
| wake up some dead units | +25.4 | 47.3 | +27.9 | 46.6 | 62 and 60 |
| reset living units | +13.6 | 33.6 | +11.9 | 28.4 | 62 and 60 |
| random noise, 20% (whole) | +24.6 | 46.2 | +26.6 | 44.5 | |
| noise on dead | +24.8 | 47.3 | +27.1 | 46.6 | |
| noise on living | -0.3 | 46.2 | -1.6 | 44.7 | |

Words: "Gain" is the accuracy on the volatile classes after the test lesson, minus the same number for no repair. "Stable" is the accuracy on the stable classes right after the repair. A brand new network scores 44.0 and 43.9.
On tier M a "unit" is a channel in the two conv layers and a unit in layer 3.

### The noise pair

1. The part of the noise on the weights into dead units carries the whole repair, at both points. The part on all other weights gives nothing.
2. "Noise on dead" beats "noise on living" in 10 of 10 seeds at both points.
3. This is the same result as on tier S (F019).

### The reset pair

4. Resetting living units gains about half as much as waking the same number of dead units: 54 percent of it after task 9, 43 percent after task 22. On tier S it was 83 percent.
5. It helps in 8 of 10 seeds at both points. Waking dead units helps in 10 of 10.
6. "Wake up some dead units" beats "reset living units" in 10 of 10 seeds at both points.
7. Resetting living units costs 14 to 18 points on the stable classes. Waking dead units costs nothing.

### How many units are needed

8. Waking 60 of about 205 dead units gives 95 percent of the gain of waking all of them. On tier S, 193 of 363 gave 98 percent.

Every seed loaded its saved network. A seed took about 2.5 minutes.

## Source

The files `seed0.json` to `seed9.json` and `run.log` in the bucket under `fade/exp-stage1-v3/stage1_m_controls_point9/` and `fade/exp-stage1-v3/stage1_m_controls_point22/`. The averages are computed from these files.

## What it means

- **Noise repairs through the dead units, on both tiers.** This part is settled for our setup.
- **New units help wherever they come from, but less so on tier M.** There, a new unit in the place of a dead one is worth about twice a new unit in the place of a living one.
- **A small number of new units is enough.** Under a third of the dead units gives almost the full repair on tier M.
- On both tiers the dead units are the only source of new units that costs nothing.

Speculative: on tier M the living units that we reset were more useful for the next task than on tier S, so replacing them loses more. The loss on the stable classes shows that they were doing a job.

## Limits

- The number of reset units is small on tier M, since few units are living in layer 3. Most of the 60 units sit in layer 3 and in the second conv layer.
- "Reset living units" moves the weights by 82 percent, "wake up some dead units" by 19 to 23 percent. Same number of units, not the same weight change.
- Measured right after the repair. Dev seeds only.

## Effect on the plan

- The claim "it must be the dead units" fails on tier S and gets a mixed answer on tier M. It is replaced by a claim about new units and their cost. See the claims file of this date.
- Next: a sweep over the number of woken units, and a test of whether the old living units can still learn.
