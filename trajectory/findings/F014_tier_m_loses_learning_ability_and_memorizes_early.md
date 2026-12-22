# F014: The tier M network also loses learning ability. In the first tasks it memorizes almost all random labels.

- **Date:** 2026-12-21
- **Runs:** 007
- **Status:** Tentative

## What we saw

Run 007 is the first run on tier M: CIFAR-10 pictures and a small CNN (a network with two picture-scanning layers, then two normal layers).
The stream is the harder one, with 30 tasks, as in runs 005 and 006.

The gate passed with 9 of 10 seeds. Seed 0 did not pass: its largest gap is 17.4, but both gate rules never hold at the same task.
Largest gap per seed: 16.6 to 40.6.

Averages over the 10 seeds:

| Task | Old network | New last layer | New network | Memorized | Stable | Dead conv 1 | Dead conv 2 | Dead layer 3 | Seeds with both rules, of 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 45.3 | 50.7 | 45.3 | 98.0 | 55.1 | 4.7 | 50.9 | 55.5 | 0 |
| 2 | 33.3 | 47.1 | 47.2 | 98.2 | 53.8 | 5.0 | 48.3 | 44.7 | 0 |
| 5 | 31.1 | 41.2 | 44.2 | 62.2 | 50.0 | 5.6 | 46.6 | 64.8 | 0 |
| 9 | 29.8 | 35.7 | 44.4 | 43.6 | 47.9 | 6.6 | 45.0 | 70.5 | 7 |
| 15 | 28.6 | 32.5 | 45.1 | 33.5 | 46.1 | 6.6 | 44.4 | 71.2 | 6 |
| 22 | 25.8 | 28.2 | 44.9 | 27.4 | 45.8 | 6.6 | 44.1 | 71.7 | 7 |
| 29 | 24.3 | 24.6 | 43.9 | 24.6 | 46.9 | 6.6 | 44.4 | 72.0 | 7 |

Words: "Dead conv 2" is the share of channels in the second picture-scanning layer that give zero for every picture, in percent.

1. **The old network falls fast.** It is 14 points behind a new network already at task 2, and near guessing (20) at the end.
2. **Two phases.** In tasks 0 to 5 a new last layer repairs the loss fully. From about task 7 on it does not.
3. **The network memorizes at first.** It gets 98 percent of the random labels right in tasks 0 to 2. Then this falls: 62 at task 5, 44 at task 9, 25 at task 29. Tier S never went above 73 (F008).
4. **Stable accuracy falls a little,** from 55 to about 46. On tier S it stayed flat (F011).
5. **Dead units:** layer 3 goes from 56 to 72 percent in the first 9 tasks, then stays. The second conv layer is near 45 to 50 percent from the first task on and does not grow.
6. **A new network is weak here too.** It reaches only 42 to 48 after the test lesson. So the largest possible gap is about 25 points.

Machine: NVIDIA RTX PRO 6000 Blackwell, torch 2.8.0+cu128, CUDA 12.8, Python 3.12.3. About 15 minutes per seed.

## Source

The run log and the files `seed0.json` to `seed9.json` in the bucket under `fade/exp-stage0-v7/stage0_m_randlabels_tasks30/`. The averages are computed from these files.

## What it means

- The loss of learning ability is not special to FashionMNIST and the small network. It shows on a second data set and a second kind of network.
- Tier M has what tier S lacks for a fair test of unlearning: a network that really knows the old labels.
- But the two things do not overlap well. Where the network knows the labels (tasks 0 to 5), a new last layer is a full repair. Where the damage is deep (task 20 on), the network knows almost no labels. The best overlap is near task 9: memorized 44 percent, and both gate rules hold in 7 of 10 seeds.

## Why the status is only Tentative

- The margins are small. A new network scores about 45, and guessing is 20. Tier S had 80 against 20.
- 44 percent of the units in the second conv layer are dead after the first task already. We did not measure a brand new network, so we do not know how much of this comes from training.
- One run. The network was my first choice and was not tuned.

## Effect on the plan

- Tier M can carry Stage 1. Candidate repair points: task 9 (something to forget, damage starting) and task 22 (same as tier S, deep damage, nothing to forget).
- A longer test lesson may be needed on tier M so that a new network scores higher and the gaps get larger.
