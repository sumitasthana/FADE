# F024: On tier M the repaired network learns fast, then stalls, and a pretrained new network passes it

- **Date:** 2026-12-24
- **Runs:** 016
- **Status:** Solid for the dev seeds on tier M.

## What we saw

Run 016 is run 015 on tier M (CIFAR-10, small CNN), after task 9 and after task 22. It loads the networks that run 010 saved. Every seed said "loaded the saved network", and the run ended with exit code 0.
P after each epoch of a 5 epoch lesson, averages over 10 seeds:

| Network | After task 9: epoch 1 | 2 | 3 | 4 | 5 | After task 22: epoch 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nothing | 29.2 | 31.4 | 33.5 | 35.0 | 36.3 | 25.9 | 28.3 | 29.2 | 30.4 | 31.2 |
| wake up, silent start | 55.9 | 58.3 | 59.0 | 59.0 | 58.9 | 55.9 | 58.2 | 58.4 | 58.1 | 57.7 |
| a brand new network | 44.2 | 50.6 | 54.8 | 56.8 | 58.5 | 44.1 | 50.9 | 54.8 | 57.3 | 58.5 |
| pretrained new network | 48.6 | 54.9 | 57.6 | 58.5 | 59.4 | 50.4 | 56.1 | 58.6 | 59.1 | 60.1 |

Paired differences, per seed:

| Comparison | Task 9: epoch 1, 3, 5 | Seeds above 0 | Task 22: epoch 1, 3, 5 | Seeds above 0 |
| --- | --- | --- | --- | --- |
| silent start minus pretrained | +7.3, +1.4, -0.6 | 10, 8, 5 | +5.6, -0.2, -2.4 | 10, 4, 0 |
| silent start minus brand new | +11.7, +4.2, +0.3 | 10, 10, 6 | +11.8, +3.5, -0.8 | 10, 10, 3 |
| pretrained minus brand new | +4.4, +2.8, +0.9 | 9, 9, 6 | +6.2, +3.8, +1.6 | 10, 10, 7 |
| nothing minus brand new | -14.9, -21.3, -22.3 | 0, 0, 0 | -18.2, -25.6, -27.3 | 0, 0, 0 |

1. **The repaired network learns fast, then stops.** It gains about 3 points from epoch 1 to epoch 3, and nothing after. After task 22 it even drops a little (58.4 to 57.7). The two new networks keep climbing.
2. **After 1 epoch the repaired network is far ahead:** 11.7 points above a brand new network and 5.6 to 7.3 above the pretrained one, in 10 of 10 seeds.
3. **After 5 epochs the pretrained network is ahead.** After task 22 the repaired network is behind it in 10 of 10 seeds (from -4.9 to 0.0).
4. **On tier M, knowing the stable classes helps.** The pretrained network beats the brand new one, most clearly early (+6.2 after 1 epoch). On tier S it did not (F023).
5. **The pretrained network knows the stable classes much better than the old network:** 72 against 47, in 10 of 10 seeds. On tier M the old network kept little.
6. **Without repair the gap grows with more training:** from 15 to 22 points after task 9, from 18 to 27 after task 22.

### Variety of responses

Effective rank of each hidden layer, for 1000 validation pictures. The layers have 32, 64 and 256 units.

| Network | Task 9: layer 1 | 2 | 3 | Task 22: layer 1 | 2 | 3 |
| --- | --- | --- | --- | --- | --- | --- |
| nothing | 19.0 | 24.9 | 42.9 | 18.8 | 21.1 | 40.0 |
| wake up, silent start | 19.6 | 34.7 | 75.0 | 19.7 | 28.7 | 73.9 |
| a brand new network | 8.0 | 17.9 | 63.7 | 8.0 | 17.9 | 63.7 |
| pretrained new network | 17.8 | 41.8 | 59.6 | 17.9 | 42.2 | 60.5 |

7. **The pattern is not the one of tier S.** In layers 1 and 2 the damaged network has more variety than a brand new one. Only in layer 3, where about 70 percent of the units are dead, does it have less.
8. The repair lifts layer 3 above a brand new network (75 against 64), mainly because the woken units now respond.
9. Across seeds, the variety of "nothing" does not go with its P in a steady way (rank correlations from -0.58 to 0.56).

A seed took about 2.4 minutes on an RTX PRO 6000.
On this CNN, epoch 1 of the long lesson differs from the 1 epoch P by up to 0.3 points (for example 29.1 against 29.2). The test on the processor shows they are equal. Speculative: the GPU's convolution code is not exactly repeatable. It does not change any conclusion.

## Source

Saved files in the bucket under `fade/exp-stage1-v5/stage1_m_compare_point9/` and `fade/exp-stage1-v5/stage1_m_compare_point22/`, with their `run.log`.

## What it means

- **On tier M the repair gives fast early learning, but not a high ceiling.** The woken units learn quickly. Then the network stops, while new networks keep improving and pass it. This fits F022: on tier M the old units add little, so once the new units have done their part, little else in the network can still learn. Speculative, not tested.
- **The claim "better than a new network" fails on tier M** for a longer lesson. On both tiers what holds is: faster in the first epoch, about equal or behind later.
- **Effective rank does not explain the loss on either tier.** On tier M the damaged network has more variety than a new one in two of three layers. The only clear drop is in the layer with the most dead units, which the dead units alone explain.

## Limits

- 5 epochs only. We do not know if the repaired network climbs again later.
- The pretrained network was trained for 30 epochs. It knows the stable classes much better than the old network on tier M, so it is a strong comparison.
- Dev seeds, tier M.

## Effect on the plan

- Claim K5 (the repaired network learns better than a new network) is retired. A narrower claim about fast early learning replaces it.
- Training on after the repair (K4) is now more urgent: the stall after epoch 2 suggests the repair may not hold up over longer training.
