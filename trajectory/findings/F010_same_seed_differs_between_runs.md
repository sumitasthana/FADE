# F010: The same seed gives different numbers in run 004 and run 005

- **Date:** 2026-12-21
- **Runs:** 004, 005 and 006
- **Status:** Solid as an observation, reason unknown

## What we saw

Run 005 uses the same seeds, the same settings and the same random numbers as run 004 for its first 20 tasks.
We expected the same numbers in these 20 tasks. They are close at first, but not the same, and they drift apart.

| Seed, task | Run 004: old / new / new last layer | Run 005: old / new / new last layer |
| --- | --- | --- |
| 0, task 0 | 81.2 / 78.5 / 81.4 | 78.6 / 78.5 / 81.3 |
| 0, task 2 | 76.4 / 79.7 / 79.2 | 79.2 / 78.8 / 78.8 |
| 0, task 6 | 72.1 / 81.9 / 78.2 | 48.3 / 81.8 / 80.5 |
| 7, task 9 | 59.2 / 86.2 / 88.8 | 85.3 / 86.2 / 89.2 |

The start of the loss also moves. Seed 7: first loss at task 7 in run 004, at task 12 in run 005.
Seed 0: both gate rules first hold at task 13 in run 004, at task 11 in run 005.

This did not happen before: the first ten tasks of run 003 gave the same numbers as run 002.

## Source

The run logs of runs 004 and 005.

## What we checked

The code has nothing that depends on the number of tasks. The label plan, the random labels, the batch order and the starting weights each come from their own random generator, with a key made of the seed and the task.
So the difference does not come from the settings.

Speculative reason: the two runs used a different GPU model or a different version of the libraries on Colab.
Then the same sums give results that differ in the last digits. Training makes such tiny differences grow, task after task.
We cannot check this, since the runs do not save the GPU name or the library versions.

## Added on 2026-12-21, after run 006

Run 006 gives exactly the same numbers as run 004 in the first 20 tasks, in every seed we compared.
Example: seed 0 at task 6 is 72.1 / 81.9 / 78.2 in both runs. Seed 7 at task 9 is 59.2 / 86.2 / 88.8 in both runs.
Run 006 used newer code (tag `exp-stage0-v6`) than run 004 (tag `exp-stage0-v4`). So the code is repeatable, and the new records did not change the training.

Run 006 ran on this machine: GPU NVIDIA A100-SXM4-40GB, torch 2.14.1+cu130, CUDA 13.0, Python 3.13.18.
The machines of runs 004 and 005 were not recorded. The likely reason for the difference is that run 005 ran on another GPU model than runs 004 and 006. This is still speculative.

## What it means

- A seed number does not fix the exact numbers across two runs. It fixes the data split, the label plan and the starting weights only.
- Results that hold across the seeds are safe. Example: the counts in F009. Results about one seed are not safe. Example: "seed 6 does not pass."
- Any comparison of two methods must run both methods in the same run, on the same machine.

## Effect on the plan

- Save the GPU name and the library versions with every result file.
- For Stage 1, all arms of one seed must run in one session. An arm is one of the methods that are compared.

## Added on 2026-12-22, from run 009

Run 009 trained the same stream as run 008 on another GPU (NVIDIA L4, run 008 used an A100), with the same library versions. The network after task 22 differs a lot per seed. P of the unrepaired network: seed 9 scores 66.0 in run 009 and 27.7 in run 008, seed 2 scores 41.2 and 21.8. The average is 46.4 against 38.3. The brand new network scores 80.3 in both.

So the GPU model alone changes the trained network. This supports the guess about run 005. The order of the repairs is the same in both runs. From run 009 on, the trained networks are saved as checkpoints, so later runs start from the same network on any machine.
