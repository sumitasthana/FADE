# F006: A new last layer alone removes the loss

- **Date:** 2026-12-18
- **Runs:** 002 and 003
- **Status:** Solid

## What we saw

"New last layer" is a copy of the old network where only the last layer gets new random weights.
This copy scores between 79.5 and 94.3 at every task, in every seed, in all 20 tasks.
It does not drop when the old network drops, and it is equal to or better than a brand new network almost everywhere.

| Seed, task | Old network | New network | New last layer |
| --- | --- | --- | --- |
| 5, task 11 | 31.6 | 81.2 | 88.0 |
| 7, task 18 | 32.4 | 90.8 | 94.3 |
| 1, task 16 | 29.9 | 76.5 | 87.2 |

## Source

The run logs of runs 002 and 003. The column "Last layer gap" in `trends/stage0_probe1_tasks20.md` gives the average per seed once the trend script has run.

## What it means

- The damage sits in the last layer only. The layers before it stay healthy and even help.
- So what we see is not a loss of learning ability across the whole network. It is closer to this: the last layer holds strong, outdated links between classes and labels.
- A last layer reset is a full repair in this setup. No other repair method can do better than full, so the planned comparison of methods has no room to show a difference.

Speculative reason: with every label change the last layer weights of the volatile classes grow. In a short lesson the network must first undo them before it can learn the new labels.

## Decision needed before Stage 1

1. **Keep this stream** and change the question: which methods come close to a last layer reset, and why?
2. **Make the stream harder,** so that the damage also reaches the deeper layers.
3. **Restrict the repairs** to methods that keep the learned weights of the last layer.

Decided on 2026-12-18: option 2. Options 1 and 3 bring little that is new, since a last layer reset is a simple and known repair.
Run 004 tests a harder stream, where each volatile picture gets its own random label. Its gate has a second rule: the new network must also beat the "new last layer" network by 10 points.
