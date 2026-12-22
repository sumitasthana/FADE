# F018: Where the network really knows the old labels, forgetting them still does not restore learning

- **Date:** 2026-12-22
- **Runs:** 010
- **Status:** Solid for the dev seeds, for the two unlearning methods we tried.

## What we saw

On tier S the network had almost nothing to forget, so the test of unlearning was not fair (F012, F016).
Tier M after task 9 is the fair case: the network gets 44.2 percent of the old random labels right, where 20 means guessing.

Averages over 10 seeds, repair after task 9. "Gain" is P of the repair minus P of no repair, where P is the accuracy after the test lesson.

| Repair | Real weight change | Memorized after | Gain | Seeds with gain above 0 | Stable after |
| --- | --- | --- | --- | --- | --- |
| nothing | 0% | 44.2 | 0.0 | | 47.3 |
| soft unlearning, 5% | 5.0% | 26.6 | +1.0 | 8 of 10 | 46.2 |
| soft unlearning, 10% | 6.7 to 8.2% | 23.6 | +1.4 | 8 of 10 | 48.6 |
| soft unlearning, 20% | 6.7 to 8.1% | 23.9 | +1.5 | 8 of 10 | 48.0 |
| soft unlearning, 40% | 6.7 to 8.0% | 23.4 | +1.7 | 9 of 10 | 48.1 |
| unlearning, 5% | 5.0% | 7.8 | -4.6 | 1 of 10 | 41.1 |
| unlearning, 20% | 20.0% | 8.4 | -10.5 | 0 of 10 | 23.8 |
| random noise, 5% | 5.0% | 43.5 | +2.8 | 8 of 10 | 47.4 |
| random noise, 10% | 10.0% | 41.5 | +15.4 | 10 of 10 | 46.9 |
| shrink weights, 5% | 5.0% | 44.2 | +0.9 | 9 of 10 | 46.6 |
| wake up, silent start | 32 to 51% | 44.2 | +26.6 | 10 of 10 | 47.3 |

1. **Soft unlearning forgets for real here.** "Memorized" falls from 44.2 to about 24, close to guessing. This is the case the plan asked for.
2. **The gain is about 1 point.** The repair that forgets nothing gains 26.6.
3. **At equal weight change, forgetting does not beat a blunt change.** At 5%: soft unlearning +1.0, random noise +2.8, shrinking +0.9. At a little more change, random noise at 10% gains +15.4, and soft unlearning cannot go there, since it stops by itself near 8 percent.
4. **Unlearning without a limit harms, as on tier S.** It pushes "memorized" to 5 to 12 percent and loses 5 to 10 points.
5. **After task 22** the picture is the same: soft unlearning gains +0.4 to +0.8, above zero in 4 or 5 of 10 seeds.

## Source

The saved files in the bucket under `fade/exp-stage1-v2/stage1_m_arms2_point9/` and `fade/exp-stage1-v2/stage1_m_arms2_point22/`. The averages are computed from these files.

## What it means

- The plan's claim C2 says that forgetting out-of-date labels restores learning ability better than a blunt change of the same size. It now fails in the fair case too. The answer to the project question is "no" on both tiers.
- The reason fits everything else we saw: the damage is dead units, not remembered labels. Forgetting does not wake a dead unit. After soft unlearning, 74 percent of layer 3 is still dead.
- The wake up repair keeps every memorized label (44.2 before and after) and still restores learning fully. So remembered labels do not block learning here.

## Limits

- Two unlearning methods were tried: pushing away with no limit, and pushing to guessing. Other methods from the plan (unlearning in chosen layers only) were not tried. Since the best repair forgets nothing, a better forgetting method would have to help in another way than through forgetting.
- One stream type (random labels per picture). On a stream with real, meaningful label changes the result could differ.
- Dev seeds only. No statistics yet.

## Effect on the plan

- The forgetting direction is closed for this stream, as a clear negative result that is worth reporting.
- The project question should be rewritten around what the data shows: the loss of learning ability here is carried by dead units, it can be fully repaired without forgetting, and neither forgetting nor shrinking is needed.
