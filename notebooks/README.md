# Notebook index

Every notebook in this folder is listed here. Add a row in the same commit that adds a notebook.

## How notebooks are named

`NNN_stage<S>_<what>_<variant>.ipynb`

- `NNN` is a running number with three digits. It only goes up and is never used twice.
- `stage<S>` is the project stage from the plan, 0 to 4.
- `<what>` says what the notebook checks, in one or two words. Example: `gate`.
- `<variant>` says what makes this notebook different from its neighbours. Example: `probe1` means the test lesson is 1 epoch long. `randlabels` means each volatile picture gets its own random label. In the `<what>` part, `health` means the run looks inside the network.

Rules:

- One notebook answers one question with one config file.
- A new setting means a new notebook with a new number. An old notebook is not changed to mean something else.
- A notebook is never deleted or renamed after its run. A failed try stays in the index, with its result.
- Each notebook clones the code at one tag. The tag is in the table.
- A run on a Runpod pod has no notebook. It still gets the next number and a row here, so that findings can name it. Its "Notebook" cell holds the command that starts it.
- `stage0_m` in a config name means tier M: CIFAR-10 with a small CNN, a network built from convolution layers. No letter means tier S: FashionMNIST with a small fully connected network.

## Index

| No. | Notebook | Question | Config | Code tag | GPU | Status | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 001 | [001_stage0_gate_probe5.ipynb](001_stage0_gate_probe5.ipynb) | Does the network lose learning ability within ten tasks? Test lesson of 5 epochs. | `configs/stage0.json` | `exp-stage0-v1` | T4 | Run on 2026-12-17, final table not recorded yet | Gate failed. The first 6 finished seeds all failed. Largest gap 2.2 points, 10 needed. The old network often learns better than a new one. |
| 002 | [002_stage0_gate_probe1.ipynb](002_stage0_gate_probe1.ipynb) | Same question. Test lesson of 1 epoch, since a long lesson may hide the loss. | `configs/stage0_probe1.json` | `exp-stage0-v2` | T4 | Done, 2026-12-17 | Gate failed. 2 of 10 seeds passed (seeds 4 and 5). The seed 9 result is read from run 003, whose first ten tasks give the same numbers. The old network drops in tasks 6 to 9 in five seeds. A new last layer removes the drop every time. Single gap values are noisy with a 1 epoch lesson. |
| 003 | [003_stage0_gate_probe1_tasks20.ipynb](003_stage0_gate_probe1_tasks20.ipynb) | Does the loss grow when the stream is longer? 20 tasks, test lesson of 1 epoch. | `configs/stage0_probe1_tasks20.json` | `exp-stage0-v3` | T4 | Done, 2026-12-18 | Gate passed, 10 of 10 seeds. Largest gap per seed: 33 to 58 points. The loss starts between task 9 and task 12 in every seed. Details: [trajectory](../trajectory/README.md), findings F003 to F006. Gap of 10 or more in 2 of 100 checks in tasks 0 to 9, and in 68 of 100 checks in tasks 10 to 19. The old network is unsteady after task 10, not steadily falling. A new last layer keeps accuracy at 80 to 94 percent at every task, so the damage sits in the last layer. |
| 004 | [004_stage0_gate_randlabels_tasks20.ipynb](004_stage0_gate_randlabels_tasks20.ipynb) | Can we damage the network so deeply that a new last layer alone does not repair it? Harder stream: a random label per picture for the volatile classes. 20 tasks, test lesson of 1 epoch. | `configs/stage0_randlabels_tasks20.json` | `exp-stage0-v4` | T4 | Done, 2026-12-18 | Gate passed, 8 of 10 seeds, which is exactly the number needed. Seeds 6 and 8 did not pass. Largest gap per seed: 14.7 to 53.9 points. In the 8 passing seeds a new last layer stops being a full repair, but only late: first between task 9 and task 17. At task 19 the new network beats the "new last layer" network by 10 points or more in 8 of 10 seeds. The network never learns all random labels: "memorized" peaks at 48 to 73 percent in task 1 or 2 and falls to 22 to 32 percent at task 19, where 20 means guessing. Details: [trajectory](../trajectory/README.md), findings F007 and F008. |
| 005 | [005_stage0_gate_randlabels_tasks30.ipynb](005_stage0_gate_randlabels_tasks30.ipynb) | Does the deeper damage keep growing when the stream is longer, and do seeds 6 and 8 follow? Harder stream as in 004, with 30 tasks. | `configs/stage0_randlabels_tasks30.json` | `exp-stage0-v5` | T4 | Done, 2026-12-21 | Gate passed, 10 of 10 seeds. Seeds 6 and 8 pass now. Largest gap per seed: 44.5 to 72.8 points. Both gate rules hold in 1 of 100 checks in tasks 0 to 9, in 38 of 100 in tasks 10 to 19, and in 95 of 100 in tasks 20 to 29. At task 29 a new last layer gives almost no repair: it scores 16.7 to 48.3 percent, the new network 70.7 to 92.4. "Memorized" ends at 21 to 25 percent. The first 20 tasks are close to run 004 but not the same. Details: [trajectory](../trajectory/README.md), findings F009 and F010. |
| 006 | [006_stage0_health_randlabels_tasks30.ipynb](006_stage0_health_randlabels_tasks30.ipynb) | What breaks inside the old network, and from which task on? Same settings as 005. The code also saves stable class accuracy, weight size and dead units per task, and the machine details. | `configs/stage0_randlabels_tasks30.json` | `exp-stage0-v6` | A100 was used | Done, 2026-12-21 | Gate passed, 10 of 10 seeds. Largest gap per seed: 40.5 to 66.7 points. Both gate rules hold in 85 of 100 checks in tasks 20 to 29. The first 20 tasks give exactly the same numbers as run 004. Averages over seeds: accuracy on the stable classes stays at 84.5 to 87.8 at every task. Dead units grow in all hidden layers, in layer 3 from 11 to 62 percent. Weight size grows in all layers, 2.4 to 4.8 times. The new network is 10 points ahead of the old network from task 6 on, and 10 points ahead of the "new last layer" network from task 17 on. Details: [trajectory](../trajectory/README.md), findings F010 and F011. |
| 007 | No notebook. On the pod: `bash pod/run.sh configs/stage0_m_randlabels_tasks30.json` | Does the tier M network lose learning ability on the harder stream? First try on tier M, with the settings that passed on tier S: 30 tasks, test lesson of 1 epoch, two-rule gate. | `configs/stage0_m_randlabels_tasks30.json` | `exp-stage0-v7` | Runpod pod, one GPU with 16 GB or more | Not run yet | |
| 008 | [008_stage1_dose_point22.ipynb](008_stage1_dose_point22.ipynb) | When repairs change the network by the same amount, which one restores learning ability best? Tier S, harder stream, repair after task 22. Arms: nothing, new last layer, wake up dead units, and shrink, random noise and unlearning at doses of 5, 10, 20 and 40 percent. First look on dev seeds. | `configs/stage1_s_dose_point22.json` | `exp-stage1-v1` | T4 | Not run yet | |

## Colab links

- 001: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/001_stage0_gate_probe5.ipynb
- 002: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/002_stage0_gate_probe1.ipynb
- 003: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/003_stage0_gate_probe1_tasks20.ipynb
- 004: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/004_stage0_gate_randlabels_tasks20.ipynb
- 005: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/005_stage0_gate_randlabels_tasks30.ipynb
- 006: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/006_stage0_health_randlabels_tasks30.ipynb
- 008: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/008_stage1_dose_point22.ipynb
