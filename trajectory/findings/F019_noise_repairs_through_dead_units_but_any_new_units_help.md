# F019: Noise repairs the network only through the dead units. But new units help even when they replace living ones.

- **Date:** 2026-12-22
- **Runs:** 011
- **Status:** Solid for the dev seeds on tier S. Tier M is run 012, not finished when this was written.

## What we saw

Run 011 loads the networks that run 009 saved (tier S, after task 22) and adds four control arms.
A control arm is a repair that equals another one in all points but one. The difference between the two shows what that one point does.

Averages over 10 seeds:

| Repair | P | Gain | Seeds with gain above 0 | Stable | Weights moved | Units reset |
| --- | --- | --- | --- | --- | --- | --- |
| nothing | 46.4 | 0.0 | | 85.5 | 0% | |
| wake up, silent start (all dead units) | 83.2 | +36.9 | 10 of 10 | 85.5 | 35.0% | 363 |
| wake up some dead units | 82.5 | +36.1 | 10 of 10 | 85.5 | 26.4% | 193 |
| reset living units | 76.4 | +30.0 | 10 of 10 | 36.5 | 70.3% | 193 |
| random noise, 20% (whole) | 76.7 | +30.3 | 10 of 10 | 81.9 | 20.0% | |
| noise on dead | 78.2 | +31.8 | 10 of 10 | 85.3 | 13.6% | |
| noise on living | 39.6 | -6.8 | 3 of 10 | 82.1 | 14.6% | |
| a brand new network | 80.3 | | | | | |

Words: P is the accuracy on the volatile classes after the test lesson. "Gain" is P minus the P of "nothing". "Stable" is the accuracy on the stable classes right after the repair.
"Noise on dead" keeps the noise only on the weights that lead into dead units. "Noise on living" keeps it on all other weights. The two together are exactly the whole noise arm.

### The noise pair

1. **The part on the dead units carries the whole repair.** It gains +31.8, the whole noise arm +30.3.
2. **The part on all other weights does nothing useful.** It loses 6.8 points.
3. "Noise on dead" beats "noise on living" in 10 of 10 seeds.
4. The part on the dead units leaves the stable classes almost untouched: 85.3 against 85.5.

### The reset pair

5. **Resetting living units also helps a lot:** +30.0, in 10 of 10 seeds. The same number of dead units gains +36.1.
6. "Wake up some dead units" beats "reset living units" in 10 of 10 seeds, by 6.1 points on average.
7. **The cost is very different.** Resetting living units brings the stable classes from 85.5 to 36.5, since it removes units that work. Resetting dead units costs nothing.
8. After "reset living units" the old dead units are still dead (44, 32 and 38 percent per layer). The network learns the next task well all the same.

### One more fact

9. **Half of the dead units is enough.** Waking 193 of the 363 dead units gains +36.1. Waking all of them gains +36.9.

The old repairs give exactly the same numbers as in run 009. Every seed loaded its saved network, and a seed took 2.6 minutes, where run 009 took 14.

## Source

The run log and final table of notebook 011. Units reset and dead units come from the saved files in the bucket under `fade/exp-stage1-v3/stage1_s_controls_point22/`.

## What it means

- **Why noise works is now clear:** it works by changing the weights that lead into dead units. This was a guess in F013. It is measured now.
- **Dead units are not special as a source of repair.** A reset unit helps whether it was dead or living before. What the network needs is a number of units with new incoming weights.
- **Dead units are special in cost.** They are the only units that can be made new without losing anything.
- So the sentence "it must be the dead units" is wrong for tier S. The better sentence: the network needs new units, and the dead units are where it can get them for free.

Speculative: the old living units have also lost learning ability. If they could still learn well, new units would not be needed. This would fit the published view that dead units are only one part of the problem.

## Limits

- "Reset living units" moves the weights by 70 percent, "wake up some dead units" by 26 percent. Living units have large weights, so replacing them is a larger change. The two arms have the same number of units, not the same weight change.
- The number of units is limited: in each layer it is the number of dead units, but at most half of the living units.
- Measured right after the repair only. Dev seeds, tier S.

## Effect on the plan

- The working claim that the reset "must be the dead units" does not hold as written on tier S. It needs new wording after run 012 on tier M is complete.
- A new question: how many new units does the network need? Half of the dead units was enough. A small sweep over the number would answer it, and it needs no new training.
