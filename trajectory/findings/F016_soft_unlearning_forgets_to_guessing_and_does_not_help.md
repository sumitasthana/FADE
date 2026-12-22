# F016: Soft unlearning brings the network to guessing on the old labels, as intended, and learning does not get better

- **Date:** 2026-12-22
- **Runs:** 009
- **Status:** Tentative. The network had little to forget, and the doses were not reached.

## What we saw

Run 008 showed that unlearning without a limit pushes the network far below guessing and harms learning (F012).
Run 009 adds "soft unlearning". It pushes the five volatile outputs toward equal chances, which is guessing, and no further. It keeps training on the stable classes at the same time.

Averages over 10 seeds. "Gain" is P of the repair minus P of no repair, where P is the accuracy after the test lesson.

| Asked dose | Real weight change | Gain | Seeds with gain above 0 | Memorized after | Stable after |
| --- | --- | --- | --- | --- | --- |
| no repair | 0% | 0.0 | | 25.1 | 85.5 |
| 5% | 2.2 to 3.6% | -4.8 | 4 of 10 | 19.4 | 88.6 |
| 10% | 2.7 to 3.6% | -3.8 | 4 of 10 | 18.8 | 88.5 |
| 20% | 2.4 to 3.2% | -8.3 | 2 of 10 | 20.1 | 88.4 |
| 40% | 2.0 to 3.8% | -6.6 | 1 of 10 | 19.8 | 88.1 |

1. **It does what it should.** "Memorized" goes from 25.1 to about 19.5. 20 means guessing. The old unlearning went to 1.5.
2. **It never reaches the asked dose.** In all 40 cases it used all 2000 steps and moved the weights by only 2 to 4 percent. Once the network guesses, nothing pushes it further. So the four lines are four repeats of the same small repair, not four doses.
3. **Learning does not improve.** The gain is negative on average in all four lines. It is still much less harmful than the old unlearning (-14.2 to -24.1 in this run).
4. **The stable classes get a little better,** 85.5 to about 88.4, since the method keeps training on them.
5. **Blunt changes of about the same size do no harm:** shrink at 5% gains +2.4, random noise at 5% gains +1.3.

The old unlearning repeats its result from run 008: gains of -19.2, -17.8, -14.2 and -24.1.

## Source

The run log and final table of notebook 009. "Memorized" and the step counts come from the saved files in the bucket under `fade/exp-stage1-v2/stage1_s_arms2_point22/`.

## What it means

- On this stream, a network that has truly forgotten the old labels learns the next task no better than before. Forgetting is not what it needs.
- Together with F015: the repair that forgets nothing (memorized stays 25.1) is the best one, and the repair that forgets exactly to guessing does not help.
- The plan's claim C2 (forgetting beats a blunt change of the same size) now has two results against it on tier S.

## Why the status is only Tentative

- There was almost nothing to forget: 25.1 against 20 for guessing. The fair test is where the network knows the labels. Run 010 does this on tier M after task 9, where 44 percent are memorized.
- Soft unlearning cannot be compared at equal dose above about 3 percent, because it stops by itself. A comparison "at equal weight change" with this method is only possible at small doses.

## Effect on the plan

- If run 010 shows the same on tier M at task 9, the forgetting direction should be closed, and the write-up should report it as a clear negative result.
- Added on 2026-12-22: run 010 shows the same. See F018.
