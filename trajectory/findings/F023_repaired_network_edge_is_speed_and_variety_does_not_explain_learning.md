# F023: The repaired network's edge over new networks is small and fades, and low variety does not block learning

- **Date:** 2026-12-24
- **Runs:** 015
- **Status:** Solid for the dev seeds on tier S. Tier M is run 016.

## What we saw

Run 015 loads the networks that run 009 saved (tier S, after task 22). Four networks get a test lesson of 5 epochs, with P measured after every epoch. A "pretrained new network" is a new network trained for 30 epochs on the stable classes only.
Averages over 10 seeds:

| Network | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
| --- | --- | --- | --- | --- | --- |
| nothing | 46.4 | 54.4 | 58.6 | 61.9 | 63.2 |
| wake up, silent start | 83.2 | 84.1 | 84.8 | 85.4 | 85.7 |
| a brand new network | 80.3 | 82.1 | 83.2 | 85.0 | 85.0 |
| pretrained new network | 78.5 | 81.4 | 82.9 | 84.9 | 84.4 |

Paired differences, per seed:

| Comparison | Epoch 1 | Epoch 3 | Epoch 5 | Seeds above 0 at epoch 1, 3, 5 |
| --- | --- | --- | --- | --- |
| silent start minus pretrained | +4.6 | +2.0 | +1.3 | 10, 9, 7 |
| silent start minus brand new | +2.9 | +1.6 | +0.7 | 9, 7, 7 |
| pretrained minus brand new | -1.7 | -0.3 | -0.6 | 2, 3, 1 |
| nothing minus brand new | -33.9 | -24.6 | -21.7 | 0, 0, 0 |

1. **The repaired network beats the pretrained one, but the edge shrinks.** It is +4.6 after 1 epoch, in 10 of 10 seeds, and +1.3 after 5 epochs, in 7 of 10 (from -0.4 to +2.8).
2. **Knowing the stable classes does not help.** The pretrained network is slightly behind the brand new one, although it knows the stable classes better than the old network does (stable 92.6 against 85.5, higher in 10 of 10 seeds).
3. **Without repair the damage lasts.** After 5 epochs "nothing" is still 21.7 points behind a brand new network, in 10 of 10 seeds. It catches up slowly, and in some seeds hardly at all (seed 1: 35.5 to 39.8; seed 4: 38.4 to 42.0).

### Variety of responses

The effective rank of each hidden layer's responses to 1000 validation pictures. It counts how many independent signals a layer carries, from 1 up to 256 here.

| Network | Layer 1 | Layer 2 | Layer 3 |
| --- | --- | --- | --- |
| nothing | 35.2 | 21.5 | 17.6 |
| wake up, silent start | 39.0 | 27.4 | 25.6 |
| a brand new network | 115.4 | 96.7 | 67.6 |
| pretrained new network | 48.1 | 42.2 | 15.3 |

4. **The old network's variety is far below a brand new network's,** in every layer.
5. **The repair raises it only a little,** yet the repaired network learns as well as a new one.
6. **The pretrained network also has low variety,** and in layer 3 even lower than the damaged network (15.3 against 17.6). It still learns as well as a new network.
7. Across the 10 seeds of "nothing", the rank of layer 2 goes with P (rank correlation 0.82). Layers 1 and 3 do not show this (-0.26 and 0.38). With 10 seeds this is a weak hint at most.

A seed took 2.3 minutes on an A100.

## Source

The run log of notebook 015. Paired differences and the rank correlation are computed from the saved files in the bucket under `fade/exp-stage1-v5/stage1_s_compare_point22/`.

## What it means

- **Claim K5 is weak on tier S.** The repaired network beats a fair new network, but mostly in speed: the edge is large after 1 epoch and small after 5. It is not reuse of the stable classes, since knowing them does not help a new network.
- So the honest summary is: after the repair the old network learns **as well as a new one, a little faster at first**. Not "better than new".
- **The damage is not only slow learning.** Without repair, 5 epochs close little of the gap.
- **Low variety, as measured here, does not explain the loss.** Training itself lowers the effective rank: a network trained only 30 epochs on the stable classes has as little variety as the damaged one, and it learns well. And the repair adds little variety but restores learning fully. This speaks against the guess in F021 that the units "respond too much alike". The guess is not ruled out for other measures of variety.

## Limits

- The effective rank is measured on all ten classes, before the lesson. Variety on the new task's pictures, or after the lesson, was not measured.
- The pretrained network trained for 30 epochs, the old network for 23 tasks of 30 epochs. Its stable accuracy is higher, so it is not weaker on the stable classes.
- Dev seeds, tier S.

## Effect on the plan

- K5 needs new wording: "as well as a new network, faster at first", or it should be dropped as a headline.
- The open question "why can old units learn on tier S but little on tier M" is not answered by effective rank on tier S. Run 016 gives the same numbers on tier M.
