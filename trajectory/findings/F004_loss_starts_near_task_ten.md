# F004: The loss starts between task 9 and task 12 in every seed

- **Date:** 2026-12-18
- **Run:** 003
- **Status:** Solid as a pattern. The reason is unknown.

## What we saw

The first task where the gap reaches 10 points:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| First task with a gap of 10 or more | 12 | 11 | 10 | 11 | 9 | 9 | 11 | 11 | 10 | 10 |

Before task 9 no seed reaches a gap of 10. So the loss does not grow slowly from the start. It appears within a narrow window.

## Source

The run log of run 003, read by hand. The column "Start of loss" in `trends/stage0_probe1_tasks20.md` confirms it once the trend script has run.

## What it means

- The plan applies repairs after task 5. At that point the network is not yet damaged, so a repair would show nothing. The repair point must move to a task after the start of the loss.
- Ten different seeds use different class splits and different label orders. A start in the same window in all of them points to something that grows with training time, not to one unlucky label change.

## Open question

Why this window? Speculative: something in the network grows a little with every task, such as the size of the weights, and crosses a limit near task 10. The saved files hold only accuracy, so they cannot answer this. A run that logs weight size at every task could.
