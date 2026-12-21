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
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pu import checkpoint, storage
from pu.data import load_cifar10, load_fashion_mnist, split
from pu.model import init_linear, make_cnn, make_mlp
from pu.rng import gen
from pu.stream import make_schedule, picture_labels, volatile_classes
from pu.train import accuracy, dead_units, probe, train, weight_size

# A tier is one pair of data set and model. The config picks it with "tier".
# No "tier" in the config means tier S, so old configs keep their meaning.
TIERS = {
    "S": ("FashionMNIST, small fully connected network", load_fashion_mnist, make_mlp),
    "M": ("CIFAR-10, small CNN", load_cifar10, make_cnn),
}


# Printed once at the start of a run, so the lines after it can be read alone.
GUIDE = """
How to read the lines below
---------------------------
Question: after training on many tasks, can the network still learn a new one?
After each task we give three networks the same short lesson ({n} epochs)
on the NEXT task, then test them. Each number is test accuracy in percent.
  old network    = the network trained on all tasks so far
  new network    = a brand new, untrained network
  new last layer = the old network with only its last layer made new
  gap            = new network minus old network
Gap near 0: the old network still learns as well as a new one.
Gap of {gap} or more: the old network has lost learning ability (plasticity loss).
A seed is one full repeat of the experiment with different random numbers.
A seed passes when its gap reaches {gap} at some task. The gate needs 8 of 10 seeds.
"""

# Extra lines for the harder stream, printed after GUIDE.
HARD_GUIDE = """This run uses the harder stream
-------------------------------
During training, every picture of a volatile class gets its own random label,
new at every task. The network can only learn these labels by heart.
  memorized      = how many of these random labels the old network got right
                   at the end of the task, in percent. 20 means it only guesses.
The short lesson is still a normal task, where each class has one label.
A seed now passes only when two things hold at the same task:
  the new network beats the old network by {gap} points or more, and
  the new network beats the "new last layer" network by {head} points or more.
The second rule checks that a new last layer alone does NOT repair the loss.
"""


def row_passes(row, cfg):
    """Does one task of one seed meet the gate?

    Always needed: new network minus old network is at least gap_points.
    If the config has head_gap_points: new network minus the network with a
    new last layer must also be at least that large.
    """
    head = cfg.get("head_gap_points")
    return (row["fresh"] - row["warm"] >= cfg["gap_points"]
            and (head is None or row["fresh"] - row["headreset"] >= head))


# The gate passes when this many of the 10 dev seeds pass.
SEEDS_NEEDED = 8


def cannot_pass(results, cfg):
    """Is the gate already lost, whatever the seeds that are still to run do?

    Example with 10 seeds: after 3 seeds that did not pass, at most 7 can pass,
    and the gate needs 8. More seeds would cost GPU time and not change the answer.
    """
    failed = sum(not r["passed"] for r in results)
    return failed > len(cfg["seeds"]) - SEEDS_NEEDED


def run_seed(x, y, seed, cfg, device, ckpt_path=None):
    """Run the stream for one seed and return its results as a dict.

    With `ckpt_path`, the network is saved in the bucket after every task, so
    later experiments can start from any task without training again.
    `ckpt_path` is the local file that is used on the way to the bucket.
    """
    x_tr, y_tr, x_va, y_va = (
        t.to(device) for t in split(x, y, seed, cfg["train_per_class"], cfg["val_per_class"])
    )
    # One extra task in the schedule, because the last probe needs a next task.
    labels = make_schedule(seed, cfg["n_tasks"] + 1)
    schedule = torch.tensor(labels, device=device)
    # P is measured on validation images of volatile classes only.
    vol = torch.tensor(volatile_classes(seed), device=device)
    is_vol = torch.isin(y_va, vol)
    x_vol, y_vol = x_va[is_vol], y_va[is_vol]
    # Stable classes keep their own class number as label in every task.
    x_stable, y_stable = x_va[~is_vol], y_va[~is_vol]
    vol_tr = torch.isin(y_tr, vol)
    # Harder stream: every volatile picture gets its own random label.
    per_picture = cfg.get("volatile_labels") == "per_picture"

    make_model = TIERS[cfg.get("tier", "S")][2]

    # Training starts fresh. The same Adam is kept across all tasks.
    model = make_model(gen(seed, "init")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    rows = []
    for task in range(cfg["n_tasks"]):
        if per_picture:
            task_labels = picture_labels(y_tr.cpu(), seed, task).to(device)
        else:
            task_labels = schedule[task][y_tr]
        train(model, opt, x_tr, task_labels, cfg["epochs_per_task"], cfg["batch"],
              gen(seed, task, "train"))
        if ckpt_path:
            checkpoint.save(model, opt, cfg, seed, task, ckpt_path)
        # The short lesson always uses a normal task: one label per class.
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
            "fresh": p(make_model(gen(seed, task, "fresh")).to(device)),
            "headreset": p(head),
            # Training accuracy on the volatile pictures at the end of this task.
            "memorized": accuracy(model, x_tr[vol_tr], task_labels[vol_tr]),
            # Health of the old network at the end of this task. Not printed, only saved.
            # stable: accuracy on unseen pictures of the stable classes.
            "stable": accuracy(model, x_stable, y_stable),
            # One number per layer, first layer first. See pu/train.py.
            "weight_size": weight_size(model),
            "dead_units": dead_units(model, x_va),
        }
        rows.append(row)
        gap = row["fresh"] - row["warm"]
        if gap < cfg["gap_points"]:
            verdict = "still learns fine"
        elif "head_gap_points" not in cfg:
            verdict = "learning ability lost"
        elif row_passes(row, cfg):
            verdict = "lost, and a new last layer does not repair it"
        else:
            verdict = "lost, but a new last layer repairs it"
        memo = f"memorized {row['memorized']:.0f}%   " if per_picture else ""
        print(f"  seed {seed}, after task {task}: {memo}old network {row['warm']:.1f}%   "
              f"new network {row['fresh']:.1f}%   new last layer {row['headreset']:.1f}%   "
              f"gap {gap:+.1f}  ({verdict})", flush=True)

    return {
        "seed": seed,
        "volatile_classes": volatile_classes(seed),
        "schedule": labels,
        "rows": rows,
        "passed": any(row_passes(r, cfg) for r in rows),
    }


def git(*args):
    """Run one git command in the repo and return what it prints."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the code works")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    # Each config gets its own results folder, named after the config file.
    name = Path(args.config).stem
    out = ROOT / "results" / name
    if args.smoke:
        cfg.update(seeds=[0], n_tasks=2, epochs_per_task=1, probe_epochs=1,
                   train_per_class=20, val_per_class=20)
        out = out / "smoke"
    # Stage 0 is build-and-tune work, so only dev seeds are allowed.
    assert all(0 <= s <= 9 for s in cfg["seeds"]), "Stage 0 uses dev seeds 0 to 9 only"
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    commit = git("rev-parse", "HEAD")
    # The tag name when the code sits exactly on a tag, else a short commit hash.
    version = git("describe", "--tags", "--always")
    # Each code version gets its own folder in the bucket, so versions never mix.
    prefix = f"fade/{version}/{name}"
    if not args.smoke:
        # On this machine the bucket settings live in .env. On Colab the notebook sets them.
        storage.load_env(ROOT / ".env")
        # Upload the config before any training. A missing or read-only key
        # then fails here, in the first seconds, and not after the first seed.
        storage.upload(args.config, f"{prefix}/config.json")
    tier_text, load_data, _ = TIERS[cfg.get("tier", "S")]
    x, y = load_data(ROOT / "data")

    print(GUIDE.format(n=cfg["probe_epochs"], gap=cfg["gap_points"]))
    if cfg.get("volatile_labels") == "per_picture":
        print(HARD_GUIDE.format(gap=cfg["gap_points"], head=cfg["head_gap_points"]))
    # Saved with every seed, so two runs with different numbers can be compared.
    machine = {
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "none",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
    print(f"Machine: GPU {machine['gpu']}, torch {machine['torch']}, "
          f"CUDA {machine['cuda']}, Python {machine['python']}.")
    print(f"Tier {cfg.get('tier', 'S')}: {tier_text}.")
    print(f"Running on: {device}. Seeds: {cfg['seeds']}. Tasks per seed: {cfg['n_tasks']}.")

    results = []
    for seed in cfg["seeds"]:
        # Early stop, only when the config asks for it with "stop_when_decided": true.
        # It stops only for a lost gate. It never stops early because results look good.
        if cfg.get("stop_when_decided") and cannot_pass(results, cfg):
            print(f"Stopped early after {len(results)} seeds: too many seeds did not pass, so "
                  f"{SEEDS_NEEDED} of {len(cfg['seeds'])} can no longer be reached. "
                  f"The other seeds were not run, to save GPU time.\n")
            break
        path = out / f"seed{seed}.json"
        key = f"{prefix}/seed{seed}.json"
        # A seed already in the bucket is fetched and skipped,
        # so a disconnect loses one seed at most. The smoke run saves nothing there.
        if not args.smoke and storage.download(key, path):
            results.append(json.loads(path.read_text()))
            print(f"seed {seed}: already finished and saved in the bucket, skipped.")
            continue
        # ponytail: a seed restarts from task 0 after a disconnect.
        # Save weights at each task boundary when one seed takes too long to redo.
        start = time.time()
        # The smoke run saves no checkpoints.
        result = run_seed(x, y, seed, cfg, device, None if args.smoke else out / "checkpoint.pt") | {
            "config": cfg, "commit": commit, "version": version,
            "machine": machine, "minutes": round((time.time() - start) / 60, 1)}
        path.write_text(json.dumps(result, indent=1))
        if not args.smoke:
            storage.upload(path, key)
        results.append(result)
        best = max(r["fresh"] - r["warm"] for r in result["rows"])
        print(f"seed {seed} done: largest gap {best:+.1f}. "
              f"{'PASSED' if result['passed'] else 'Not passed'}.\n", flush=True)

    n_pass = sum(r["passed"] for r in results)
    print(f"Final: {n_pass} of {len(results)} seeds passed. The gate needs 8 of 10.")
    print("Gate passed: the network loses learning ability here, so the project can go on."
          if n_pass >= SEEDS_NEEDED else
          "Gate not passed: the network keeps its learning ability on this stream.")


if __name__ == "__main__":
    main()
