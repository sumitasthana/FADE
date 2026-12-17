"""Stage 0 gate: does the network lose plasticity on this stream?

For each seed we train one network on the tasks in order, starting fresh.
After each task we measure P, the validation accuracy on volatile classes
after 5 epochs on the NEXT task, for three networks:
  warm      = a copy of the trained network
  fresh     = a new, untrained network
  headreset = a copy of the trained network with a new output layer
A seed passes when fresh beats warm by at least 10 points at some task.
The gate passes when 8 of 10 dev seeds pass.

Run:    python experiments/stage0.py --config configs/stage0.json
Smoke:  python experiments/stage0.py --config configs/stage0.json --smoke
"""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pu.data import load_fashion_mnist, split
from pu.model import init_linear, make_mlp
from pu.rng import gen
from pu.stream import make_schedule, volatile_classes
from pu.train import probe, train


def run_seed(x, y, seed, cfg, device):
    """Run the stream for one seed and return its results as a dict."""
    x_tr, y_tr, x_va, y_va = (
        t.to(device) for t in split(x, y, seed, cfg["train_per_class"], cfg["val_per_class"])
    )
    # One extra task in the schedule, because the last probe needs a next task.
    labels = make_schedule(seed, cfg["n_tasks"] + 1)
    schedule = torch.tensor(labels, device=device)
    # P is measured on validation images of volatile classes only.
    is_vol = torch.isin(y_va, torch.tensor(volatile_classes(seed), device=device))
    x_vol, y_vol = x_va[is_vol], y_va[is_vol]

    # Training starts fresh. The same Adam is kept across all tasks.
    model = make_mlp(gen(seed, "init")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    rows = []
    for task in range(cfg["n_tasks"]):
        train(model, opt, x_tr, schedule[task][y_tr], cfg["epochs_per_task"], cfg["batch"],
              gen(seed, task, "train"))
        nxt = schedule[task + 1]

        def p(net):
            # The same generator key gives all three networks the same batch order.
            return probe(net, x_tr, nxt[y_tr], x_vol, nxt[y_vol], cfg["probe_epochs"],
                         cfg["batch"], cfg["lr"], gen(seed, task, "probe"))

        head = copy.deepcopy(model)
        init_linear(head[-1], gen(seed, task, "head"))
        row = {
            "task": task,
            "warm": p(model),
            "fresh": p(make_mlp(gen(seed, task, "fresh")).to(device)),
            "headreset": p(head),
        }
        rows.append(row)
        # How to read this line: gap = fresh minus warm. A gap of 10 or more
        # means the trained network learns clearly worse than a new one.
        print(f"seed {seed} task {task}: warm {row['warm']:.1f} fresh {row['fresh']:.1f} "
              f"headreset {row['headreset']:.1f} gap {row['fresh'] - row['warm']:.1f}", flush=True)

    return {
        "seed": seed,
        "volatile_classes": volatile_classes(seed),
        "schedule": labels,
        "rows": rows,
        "passed": any(r["fresh"] - r["warm"] >= cfg["gap_points"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the code works")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = ROOT / "results" / "stage0"
    if args.smoke:
        cfg.update(seeds=[0], n_tasks=2, epochs_per_task=1, probe_epochs=1,
                   train_per_class=20, val_per_class=20)
        out = out / "smoke"
    # Stage 0 is build-and-tune work, so only dev seeds are allowed.
    assert all(0 <= s <= 9 for s in cfg["seeds"]), "Stage 0 uses dev seeds 0 to 9 only"
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    x, y = load_fashion_mnist(ROOT / "data")

    results = []
    for seed in cfg["seeds"]:
        path = out / f"seed{seed}.json"
        # A finished seed is skipped, so a disconnect loses one seed at most.
        if path.exists() and not args.smoke:
            results.append(json.loads(path.read_text()))
            continue
        # ponytail: a seed restarts from task 0 after a disconnect.
        # Save weights at each task boundary when one seed takes too long to redo.
        result = run_seed(x, y, seed, cfg, device) | {"config": cfg, "commit": commit}
        path.write_text(json.dumps(result, indent=1))
        results.append(result)

    n_pass = sum(r["passed"] for r in results)
    print(f"{n_pass} of {len(results)} seeds passed. The gate needs 8 of 10.")


if __name__ == "__main__":
    main()
