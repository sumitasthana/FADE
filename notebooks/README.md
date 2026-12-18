# Notebook index

Every notebook in this folder is listed here. Add a row in the same commit that adds a notebook.

## How notebooks are named

`NNN_stage<S>_<what>_<variant>.ipynb`

- `NNN` is a running number with three digits. It only goes up and is never used twice.
- `stage<S>` is the project stage from the plan, 0 to 4.
- `<what>` says what the notebook checks, in one or two words. Example: `gate`.
- `<variant>` says what makes this notebook different from its neighbours. Example: `probe1` means the test lesson is 1 epoch long.

Rules:

- One notebook answers one question with one config file.
- A new setting means a new notebook with a new number. An old notebook is not changed to mean something else.
- A notebook is never deleted or renamed after its run. A failed try stays in the index, with its result.
- Each notebook clones the code at one tag. The tag is in the table.

## Index

| No. | Notebook | Question | Config | Code tag | GPU | Status | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 001 | [001_stage0_gate_probe5.ipynb](001_stage0_gate_probe5.ipynb) | Does the network lose learning ability within ten tasks? Test lesson of 5 epochs. | `configs/stage0.json` | `exp-stage0-v1` | T4 | Running, 2026-12-17 | Gate cannot pass. The first 6 finished seeds all failed. Largest gap 2.2 points, 10 needed. The old network often learns better than a new one. |
| 002 | [002_stage0_gate_probe1.ipynb](002_stage0_gate_probe1.ipynb) | Same question. Test lesson of 1 epoch, since a long lesson may hide the loss. | `configs/stage0_probe1.json` | `exp-stage0-v2` | T4 | Not run yet | |

## Colab links

- 001: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/001_stage0_gate_probe5.ipynb
- 002: https://colab.research.google.com/github/sumitasthana/FADE/blob/main/notebooks/002_stage0_gate_probe1.ipynb
