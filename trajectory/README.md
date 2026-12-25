# Trajectory: what we learned, in order

This folder is the memory of the project. Each key finding gets one short file and one row in the index below.
A finding is one thing we learned from a run, written so that a new reader can follow it.

## How this folder is organized

- `findings/` holds one file per finding, named `F<NNN>_<short_name>.md`.
- `trends/` holds tables made by analysis scripts from saved results. Nobody edits these by hand.
- This file is the index.

## Why findings are indexed by number, not by date or notebook

- One finding can rest on several runs. Example: F006 rests on runs 002 and 003.
- One run can give several findings. Example: run 003 gave four.
- Several findings can come on the same day.

So each finding has its own running number, `F001`, `F002`, and so on. The number only goes up and is never used twice.
The date and the runs are columns in the index. The run numbers are the notebook numbers in [notebooks/README.md](../notebooks/README.md).

## Rules

- A finding is never deleted. If a later run proves it wrong, set its status to "Overturned" and name the finding that replaced it.
- Every number in a finding names its source: a run log or a file in `trends/`.
- A guess about the reason is marked "Speculative" and kept apart from what was measured.

Status words:

- **Solid**: seen in most seeds, far outside the noise.
- **Tentative**: seen, but few seeds, or close to the noise, or the reason is unknown.
- **Overturned**: a later run showed it was wrong.

## Index of findings

| ID | Date | Finding | Runs | Status | Effect on the plan |
| --- | --- | --- | --- | --- | --- |
| [F001](findings/F001_no_loss_in_ten_tasks_long_lesson.md) | 2026-12-17 | With a 5 epoch test lesson and 10 tasks, the old network shows no loss. It often learns better than a new network. | 001 | Solid for the 6 seeds seen | The gate as written in the plan fails. |
| [F002](findings/F002_short_lesson_shows_first_drops.md) | 2026-12-17 | A 1 epoch test lesson shows first drops of the old network in tasks 6 to 9, but single values are noisy. | 002 | Tentative | Test lesson changed to 1 epoch. One value at one task is not a safe measure. |
| [F003](findings/F003_loss_appears_with_twenty_tasks.md) | 2026-12-18 | With 20 tasks the loss is clear: 10 of 10 seeds pass, with gaps of 33 to 58 points. | 003 | Solid | Stage 0 gate passed. The stream needs 20 tasks. |
| [F004](findings/F004_loss_starts_near_task_ten.md) | 2026-12-18 | The loss starts between task 9 and task 12 in every seed. Before that there is almost none. | 003 | Solid as a pattern, reason unknown | The repair point must move from task 5 to a point after the start of the loss. |
| [F005](findings/F005_old_network_is_unsteady.md) | 2026-12-18 | After the loss starts, the old network is unsteady from task to task. It does not fall steadily. | 003 | Solid | The main measurement needs an average over several tasks or repeats. |
| [F006](findings/F006_new_last_layer_repairs_all.md) | 2026-12-18 | A new last layer alone removes the loss at every task. The damage sits in the last layer. | 002, 003 | Solid | A last layer reset is a full repair here. The comparison of repair methods needs a decision before Stage 1. |
| [F007](findings/F007_harder_stream_damages_deeper_layers_late.md) | 2026-12-18 | On the harder stream a new last layer stops being a full repair, but only late: first between task 9 and task 17. 8 of 10 seeds pass the two-rule gate. | 004 | Solid, confirmed by F009 | The harder stream works. The repair point must come late, so the stream may need more than 20 tasks. |
| [F008](findings/F008_network_stops_fitting_random_labels.md) | 2026-12-18 | The network learns fewer random labels at every task: from a peak of 48 to 73 percent down to 22 to 32 percent, where 20 means guessing. | 004 | Solid as a pattern, reason unknown | "Memorized" may serve as a second, steadier measure of learning ability. |
| [F009](findings/F009_deeper_damage_is_steady_with_thirty_tasks.md) | 2026-12-21 | With 30 tasks, 10 of 10 seeds pass. In tasks 20 to 29 both gate rules hold in 95 of 100 checks. At the end a new last layer gives almost no repair. | 005 | Solid | Stage 0 is done. Stage 1 uses the harder stream with 30 tasks. The repair point needs a decision. |
| [F010](findings/F010_same_seed_differs_between_runs.md) | 2026-12-21 | The same seed gives different numbers in runs 004 and 005. The code is not the reason: run 006 repeats run 004 exactly. | 004, 005, 006 | Solid as an observation, reason unknown | Save the GPU name and library versions. Compare methods only inside one run. |
| [F011](findings/F011_dead_units_and_weights_grow_stable_classes_stay.md) | 2026-12-21 | Inside the old network, dead units and weight size grow steadily in all layers. The accuracy on the stable classes stays near 85 percent to the end. | 006 | Tentative | The network is not broken as a whole. Candidate for the repair point: task 22. The timing differs a lot between seeds. |
| [F012](findings/F012_unlearning_hurts_at_every_dose.md) | 2026-12-21 | At equal weight change, unlearning is the worst repair. It is worse than no repair at every dose on average, and it beats random noise in 0 of 40 seed pairs. | 008 | Solid as a measurement, tentative as an answer to claim C2 | Claim C2 has no support on this stream. It needs a stream with real memorizing, or a gentler unlearning method, for a fair test. |
| [F013](findings/F013_waking_dead_units_or_noise_restores_learning.md) | 2026-12-21 | Waking up dead units brings the old network to 79.1, where a brand new network has 80.3. Random noise at a dose of 20% reaches 75.4. Noise works like a switch between 5% and 20%. | 008 | Solid for the dev seeds, reason speculative | The damage can be repaired at task 22. Dead units look like the main damage. The project question needs a new decision. |
| [F014](findings/F014_tier_m_loses_learning_ability_and_memorizes_early.md) | 2026-12-21 | Tier M (CIFAR-10, small CNN) also loses learning ability: 9 of 10 seeds pass. In tasks 0 to 2 it memorizes 98 percent of the random labels, at task 29 only 25. | 007 | Tentative | Tier M can carry Stage 1. It has a window near task 9 where the network still knows labels and the damage is already deep. |
| [F015](findings/F015_silent_wake_up_is_a_full_repair_at_no_cost.md) | 2026-12-22 | Waking up dead units with a silent start brings the old network to 83.2, above a brand new network (80.3), in 10 of 10 seeds. Stable accuracy does not change at all, and nothing is forgotten. | 009 | Solid for the dev seeds on tier S | This is the repair to beat. Open: tier M, and whether the repair lasts. |
| [F016](findings/F016_soft_unlearning_forgets_to_guessing_and_does_not_help.md) | 2026-12-22 | Soft unlearning brings the network to guessing on the old labels, as intended. Learning does not get better: gain -3.8 to -8.3. It stops by itself after a weight change of 2 to 4 percent. | 009 | Tentative | Second result against claim C2 on tier S. The fair test is run 010 on tier M at task 9. |
| [F017](findings/F017_silent_wake_up_beats_a_new_network_on_tier_m.md) | 2026-12-22 | On tier M, waking up dead units brings the old network to 55, where a brand new network has 44. This holds in 10 of 10 seeds, after task 9 and after task 22. Shrinking helps little there. | 010 | Solid for the dev seeds | The wake up repair holds on a second tier. Open: does it last when training goes on? |
| [F018](findings/F018_real_forgetting_does_not_restore_learning.md) | 2026-12-22 | On tier M after task 9 the network knows 44 percent of the old labels. Soft unlearning brings this to 24, and learning improves by about 1 point. The repair that forgets nothing gains 26.6. | 010 | Solid for the dev seeds, for the two methods tried | Claim C2 fails in the fair case too. The forgetting direction is closed for this stream. The project question needs to be rewritten. |
| [F019](findings/F019_noise_repairs_through_dead_units_but_any_new_units_help.md) | 2026-12-22 | Noise repairs only through the weights that lead into dead units: that part gains +31.8, the rest -6.8. But resetting the same number of living units also gains +30.0, at a high cost for the stable classes. | 011 | Solid for the dev seeds on tier S | The network needs new units. Dead units are not special as a source of repair, only in cost. The claim about dead units needs new wording after run 012. |
| [F020](findings/F020_controls_on_tier_m_dead_units_matter_more.md) | 2026-12-22 | On tier M noise also repairs only through the dead units. Resetting living units gains about half as much as waking the same number of dead units, where it was 83 percent on tier S. Under a third of the dead units gives 95 percent of the full repair. | 012 | Solid for the dev seeds on tier M | The claim about dead units is replaced by a claim about new units and their cost. |
| [F021](findings/F021_few_new_units_are_enough_and_old_units_can_still_learn.md) | 2026-12-24 | Waking 5 percent of the dead units (18 units) gives 83 percent of the repair. In the repaired network the new units alone do all the learning needed, and the old units alone still reach 81 percent of it. | 013 | Solid for the dev seeds on tier S | The old units have not lost their ability to learn. The damaged network lacks fresh signals, and a few new units supply them. |
| [F022](findings/F022_on_tier_m_new_units_do_the_learning_old_units_add_little.md) | 2026-12-24 | On tier M a quarter of the dead units also gives 95 percent of the repair. The new units alone reach 88 and 95 percent of the gain. The old units alone reach 40 and 50 percent, little more than the last layer alone. | 014 | Solid for the dev seeds on tier M | A few new units are enough on both tiers. Whether the old units can still learn differs between the tiers. |
| [F023](findings/F023_repaired_network_edge_is_speed_and_variety_does_not_explain_learning.md) | 2026-12-24 | The repaired network beats a new network pretrained on the stable classes by 4.6 points after 1 epoch, but only 1.3 after 5. Without repair the network stays 22 points behind after 5 epochs. The damaged network's responses are far less varied than a new one's, but so are those of the pretrained network, which learns well. | 015 | Solid for the dev seeds on tier S | After the repair the network learns as well as a new one, a little faster at first. Low variety of responses does not explain the loss. |
| [F024](findings/F024_on_tier_m_the_repaired_network_learns_fast_then_stalls.md) | 2026-12-24 | On tier M the repaired network is 12 points above a new network after 1 epoch, then stalls. After 5 epochs a new network pretrained on the stable classes is ahead of it in 10 of 10 seeds (after task 22). Effective rank shows no steady link to learning. | 016 | Solid for the dev seeds on tier M | The repair gives fast early learning, not a better network. Whether it lasts is now the main open question. |

## Findings by run

| Run | Notebook | Findings |
| --- | --- | --- |
| 001 | `001_stage0_gate_probe5` | F001 |
| 002 | `002_stage0_gate_probe1` | F002, F006 |
| 003 | `003_stage0_gate_probe1_tasks20` | F003, F004, F005, F006 |
| 004 | `004_stage0_gate_randlabels_tasks20` | F007, F008, F010 |
| 005 | `005_stage0_gate_randlabels_tasks30` | F009, F010 |
| 006 | `006_stage0_health_randlabels_tasks30` | F010, F011 |
| 007 | no notebook, pod run | F014 |
| 008 | `008_stage1_dose_point22` | F012, F013 |
| 009 | `009_stage1_arms2_point22` | F010, F015, F016 |
| 010 | no notebook, pod run | F017, F018 |
| 011 | `011_stage1_controls_point22` | F019 |
| 012 | no notebook, pod run | F020 |
| 013 | `013_stage1_units_point22` | F021 |
| 014 | no notebook, pod run | F022 |
| 015 | `015_stage1_compare_point22` | F023 |
| 016 | no notebook, pod run | F024 |

## Open questions

| Question | Comes from | How we could answer it |
| --- | --- | --- |
| Why does the loss start near task 10 in every seed? | F004 | Log weight size and the size of the outputs at every task. |
| Is the last layer damaged by large weights, or by something else? | F006 | Compare the last layer weights before and after the start of the loss. |
| Does a harder stream damage the deeper layers, so that a new last layer is not enough? | F006 | Answered by run 004: yes in 8 of 10 seeds, but late. See F007. |
| Does the deeper damage keep growing after task 19, and do seeds 6 and 8 follow? | F007 | Answered by run 005: yes to both. See F009. |
| Why does the network learn fewer random labels at every task? | F008 | Log weight size and the share of dead units at every task. |
| Is the damage at the end total, so that no repair method can help? | F009 | Partly answered by run 006: the stable classes stay fine, so the damage is not total. See F011. Still open: can a repair help at task 29? |
| Why do runs 004 and 005 differ for the same seed? | F010 | Likely another GPU model in run 005. Find out which GPU run 005 used. From run 006 on, the machine is saved. |
| Do dead units in layer 3 cause the new last layer to stop helping, or do the two only happen together? | F011 | Wake up the dead units of layer 3 only, then test a new last layer again. |
| How many units are dead in a brand new network, before any training? | F011 | Measure dead units once before task 0. |
| Is unlearning bad because there is nothing to forget, or because the method has no limit? | F012 | Half answered by run 009: with a limit it harms much less, but it still does not help. See F016. Answered by run 010 on tier M at task 9: real forgetting gains about 1 point. See F018. |
| Does random noise repair the network by waking up dead units? | F013 | Partly answered from the saved results of run 008: noise wakes units in layer 1 only, and shrinking wakes none. So dead units are not the whole damage. Answered for noise by run 011: its repair comes only from the weights into dead units. See F019. Still open: what does shrinking repair? |
| Can we wake up dead units without losing stable accuracy? | F013 | Answered by run 009: yes. See F015. |
| Does a repair last when training goes on after it? | F013, F015, F017 | Train on for some tasks after the repair and measure again. This is the main open question now. |
| Does the repaired network still beat a brand new one when the test lesson is longer? | F017 | Answered on tier S by run 015: only a little. The edge is +2.9 after 1 epoch and +0.7 after 5. See F023. On tier M by run 016: no, a pretrained new network passes it by epoch 3 to 5. See F024. |
| How many new units does the network need to learn like a new one? | F019, F020 | Answered on tier S by run 013: about 2 percent of the hidden units give 83 percent of the repair. See F021. On tier M by run 014: about 3 percent give 70 to 75 percent. See F022. |
| Have the old living units lost learning ability too? | F019 | Answered on tier S by run 013: no, they reach 81 percent of the gain once new units exist. See F021. On tier M by run 014: mostly yes, they add little beyond the last layer. See F022. Why the tiers differ is open. |
| Do the living units respond too much alike after many tasks, so that later layers have little to learn from? | F021 | Run 015 measured the effective rank on tier S: the damaged network has little variety, but so does a pretrained network that learns well. So this measure does not explain the loss. See F023. On tier M the damaged network has more variety than a new one in two of three layers. See F024. |
| Why does the repaired network stall after 2 epochs on tier M? | F024 | Train on for several tasks after the repair and watch P. Also a longer lesson with only the new units learning. |

## Words used here

- **Old network**: the network trained on all tasks so far. The saved files call it `warm`.
- **New network**: a brand new, untrained network. The saved files call it `fresh`.
- **New last layer**: the old network with only its last layer made new. The saved files call it `headreset`.
- **Gap**: new network minus old network, in points of accuracy. A large gap means the old network learns worse.
- **Last layer gap**: new network minus "new last layer" network, in points. A large value means a new last layer does not repair the loss.
- **Memorized**: training accuracy on the volatile pictures with the random labels of the task just finished. 20 percent means guessing.
- **Dead unit**: a unit that gives zero for every validation picture. It passes on no signal and cannot learn.
- **Stable**: accuracy of the old network on unseen pictures of the stable classes.
- **P**: accuracy on the volatile classes after the test lesson, in percent. Higher means better learning ability.
- **Dose**: how far a repair moved the weights, as a share of their size.
- **Gain**: P of a repair minus P of no repair, in points.
- **Test lesson**: the short training on the next task that we use to measure learning ability.
- **Seed**: one full repeat of the experiment with different random numbers.
