# F008: The network learns fewer and fewer of the random labels

- **Date:** 2026-12-18
- **Runs:** 004
- **Status:** Solid as a pattern, reason unknown

## What we saw

"Memorized" is the training accuracy on the volatile pictures at the end of a task, with the random labels of that task.
There are 5 possible labels, so 20 percent means guessing.

| Seed | Task 0 | Highest value (task) | Task 19 | Mean over 20 tasks |
| --- | --- | --- | --- | --- |
| 0 | 29 | 48 (1) | 23 | 32.1 |
| 1 | 45 | 61 (2) | 23 | 37.2 |
| 2 | 43 | 59 (1) | 22 | 33.8 |
| 3 | 52 | 70 (1 and 2) | 23 | 41.7 |
| 4 | 58 | 73 (1) | 23 | 42.6 |
| 5 | 54 | 71 (1) | 32 | 42.7 |
| 6 | 42 | 64 (1) | 31 | 42.3 |
| 7 | 42 | 59 (1) | 29 | 36.4 |
| 8 | 42 | 66 (1) | 28 | 40.0 |
| 9 | 34 | 59 (2) | 26 | 35.3 |

In every seed the value is highest at task 1 or 2 and then falls. At task 19 it is between 22 and 32.

## Source

The run log of run 004 and the column "memorized, mean" of the result table of notebook 004.

## What it means

- The network never learns all random labels, not even at the start. 30 epochs per task are not enough for that.
- From task 2 on, it learns fewer of them at every task. At the end it does little more than guess.
- This is a second sign of lost learning ability, and it needs no test lesson and no new network. It is also much steadier from task to task than the gap.

Speculative: other papers measure plasticity in the same way, by how well a network can still fit random labels. If that holds here, "memorized" could serve as a second, steadier measure next to P.

## Limits

- The value is training accuracy on pictures the network has seen. It says nothing about unseen pictures.
- Seeds 6 and 8 did not pass the gate (F007), but their "memorized" values fall like in the other seeds. So a low value alone does not tell us that the deeper layers are damaged.
- In the late tasks the network no longer learns the random labels, so the stream may push it less than in the early tasks. The deeper damage still grows there (F007). We do not know why.
