"""Stage 1: which repair restores learning ability best, at equal weight change?

For each seed we train one network on the harder stream up to the repair point.
The network is damaged by then (see trajectory findings F009 and F011).
Then we make copies of it and repair each copy with one method. A method is
called an arm. Three arms come at several doses, where the dose is how far the
weights moved. So arms can be compared at the same dose.
For every copy we measure P: the test accuracy on the volatile classes after a
short lesson on the NEXT task. The lesson is repeated a few times and averaged,
because one lesson alone is noisy.
The config picks the data set and the network with "tier", as in stage 0.

Run:    python experiments/stage1.py --config configs/stage1_s_dose_point22.json
Smoke:  python experiments/stage1.py --config configs/stage1_s_dose_point22.json --smoke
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
from torch.nn.utils import parameters_to_vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pu import arms, checkpoint, storage
from experiments.stage0 import TIERS
from pu.data import split
from pu.model import init_linear
from pu.rng import gen
from pu.stream import make_schedule, picture_labels, volatile_classes
from pu.train import accuracy, dead_units, probe, train, variety, weight_size

# Plain names for the printed lines. The saved files use the short names on the left.
NAMES = {
    "nothing": "nothing",
    "head": "new last layer",
    "dead": "wake up dead units",
    "dead_silent": "wake up, silent start",
    "shrink": "shrink weights",
    "noise": "random noise",
    "unlearn": "unlearning",
    "unlearn_soft": "soft unlearning",
    "dead_some": "wake up some dead units",
    "living_some": "reset living units",
    "noise_dead": "noise on dead",
    "noise_living": "noise on living",
    "dead_share": "wake up {share:.0%} of dead units",
    "learn_new": "only new units learn",
    "learn_old": "only old units learn",
    "learn_head": "only last layer learns",
}

# Printed once at the start of a run, so the lines after it can be read alone.
GUIDE = """
How to read the lines below
---------------------------
Question: which repair gives a damaged network its learning ability back?
For each seed we train one network for {tasks} tasks on the harder stream. It is
damaged by then. We make copies and repair each copy in one way:
  nothing            = no repair. This is the baseline.
  new last layer     = only the last layer gets new random weights
  wake up dead units = units that always give zero get new incoming weights
  wake up, silent start = the same, and the woken units send nothing to the next
                       layer at first, so they do not disturb the network
  shrink weights     = every weight is multiplied by a number a little below 1
  random noise       = random numbers are added to every weight
  unlearning         = the network is pushed away from the last task's labels,
                       with no limit. It can end up worse than guessing.
  soft unlearning    = the network is pushed only as far as guessing on the
                       last task's labels, and no further
The last four come at several doses. The dose is how far the weights moved.
"change 10%" means the weights moved by 10 percent of their size.
Arms with the same dose changed the network by the same amount.

The numbers in each line:
  P             = test accuracy after a short lesson ({n} epochs) on the next task,
                  in percent, averaged over {r} repeats of the lesson. Higher is better.
  gain          = P of this repair minus P of "nothing". Above 0: the repair helped.
  stable        = accuracy on the classes whose labels never change, right after
                  the repair. A drop means the repair damaged useful knowledge.
  weights moved = the real dose of this repair
A seed is one full repeat of the experiment with different random numbers.
"""

# Printed after GUIDE when the config asks for the control arms.
CONTROL_GUIDE = """This run also has four control arms
-----------------------------------
They test if the dead units are what matters, or if any change to any units would do.
  wake up some dead units = silent start, for a random part of the dead units only
  reset living units      = the same reset for the SAME NUMBER of units, but
                            chosen at random among the units that still work
Compare these two lines. If only the first one helps, the dead units matter.
  noise on dead           = the random noise of "change {d:.0%}", but kept only on the
                            weights that lead into dead units
  noise on living         = the same noise, kept only on all other weights
The two parts together are exactly the "random noise, change {d:.0%}" arm.
Compare these two lines to see which part of the noise does the repair.
For these two, "weights moved" is smaller than {d:.0%}, since only a part of the noise is kept.
"""


# Printed after GUIDE when the config asks for the share or learn arms.
UNITS_GUIDE = """This run has two groups of new arms
-----------------------------------
It skips the arms with doses (shrink, noise, unlearning). Runs 009 to 012 measured them.

Group 1: how many dead units must wake up?
  wake up 5% of dead units = silent start, for a random 5 percent of the dead units
                             in each layer. The same for the other shares.
  "wake up, silent start" above is the same with 100 percent.
Watch where the gain stops growing.

Group 2: which units do the learning?
These arms all start from the "wake up, silent start" network. Only the short
lesson differs: some weights are not allowed to change during it.
A unit learns when its incoming weights change.
  only new units learn   = only the woken units learn, and the last layer
  only old units learn   = only all other units learn, and the last layer
  only last layer learns = no unit learns, only the last layer
The last layer always learns, since it reads the answer out of the network.
Their "stable" and "weights moved" equal those of the silent start: the repair is the same.
"""


# Printed after GUIDE when the config asks for the long lesson.
COMPARE_GUIDE = """This run compares the repaired network with two new networks
---------------------------------------------------------------
  a brand new network     = new random weights, has seen nothing
  pretrained new network  = a new network first trained for {pre} epochs on the stable
                            classes only. It knows what the old network knows about
                            them, but it has never seen the changing labels.
If the repaired network still beats the pretrained one, its edge is more than
knowing the stable classes already.

Long lesson: each of four networks gets a lesson of {e} epochs instead of 1, and
P is measured after every epoch. The four: nothing, wake up silent start, a brand
new network, the pretrained new network. Watch if the gaps close with more epochs.

Variety of responses, for the same four networks, per hidden layer: the effective
rank. It counts how many independent signals a layer carries, from 1 (all units
respond alike) up to the number of units in the layer. Dead units add nothing.
"""

# Printed after GUIDE when the config asks to train on after the repair.
LASTING_GUIDE = """This run checks if the repair lasts
-----------------------------------
After the repair point, three networks keep training on the stream for {k} more tasks:
  nothing                = the old network, not repaired
  wake up, silent start  = the repaired network
  a brand new network    = a new network that starts at the first task after the repair
The old and the repaired network keep the optimizer state of the old training, as if
training had simply gone on. The new network starts with its own.
After each task we measure P again, on the task after it, with the same short lesson.
If the repaired network falls back toward "nothing" while the new one stays higher,
the repair does not last. We also count the dead units after each task.
"""

COMPARE_NAMES = {"nothing": "nothing", "dead_silent": "wake up, silent start",
                 "fresh": "a brand new network", "pretrained": "pretrained new network"}


def shown(epochs):
    """The epochs to print in a learning curve. A long curve shows a few of them only."""
    return [e for e in range(epochs) if epochs <= 10 or e + 1 in (1, 2, 3, 5, 10, 15, 20, 30, 50)]


def label(unit):
    """The plain name of one arm, as printed in every line and in the final table."""
    name = NAMES[unit["arm"]].format(**unit)
    return name + (f", change {unit['dose']:.0%}" if unit["dose"] else "")


def run_seed(x, y, seed, cfg, device, ckpt_path=None):
    """Train to the repair point, apply every arm to a copy, and measure each copy.

    With `ckpt_path`, the training is not repeated when the bucket already has
    the network for this seed. The newest saved task up to the repair point is
    loaded, and only the tasks after it are trained. Each trained task is saved.
    `ckpt_path` is the local file that is used on the way to and from the bucket.
    """
    x_tr, y_tr, x_va, y_va = (
        t.to(device) for t in split(x, y, seed, cfg["train_per_class"], cfg["val_per_class"])
    )
    point = cfg["point"]
    # Two extra tasks in the schedule: the repair comes after task `point`,
    # and the short lesson needs the task after it.
    # Training on after the repair needs more tasks. The first tasks stay the same.
    schedule = torch.tensor(make_schedule(seed, point + 2 + cfg.get("after_tasks", 0)), device=device)
    vol = torch.tensor(volatile_classes(seed), device=device)
    is_vol = torch.isin(y_va, vol)
    x_vol, y_vol = x_va[is_vol], y_va[is_vol]
    x_stable, y_stable = x_va[~is_vol], y_va[~is_vol]
    vol_tr = torch.isin(y_tr, vol)
    make_model = TIERS[cfg.get("tier", "S")][2]

    # Training starts fresh. The same Adam is kept across all tasks, as in stage 0.
    model = make_model(gen(seed, "init")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # This script always uses the harder stream. The checkpoint recipe must say so,
    # so that it matches the checkpoints of a stage 0 run on the same stream.
    recipe = cfg | {"volatile_labels": "per_picture"}
    first = 0
    if ckpt_path:
        # Look for a saved network, the repair point first, then earlier tasks.
        for task in range(point, -1, -1):
            if checkpoint.load(model, opt, recipe, seed, task, ckpt_path):
                print(f"  seed {seed}: loaded the saved network after task {task}. "
                      f"Tasks 0 to {task} are not trained again.", flush=True)
                first = task + 1
                break
    for task in range(first, point + 1):
        # Harder stream: every volatile picture gets its own random label.
        task_labels = picture_labels(y_tr.cpu(), seed, task).to(device)
        train(model, opt, x_tr, task_labels, cfg["epochs_per_task"], cfg["batch"],
              gen(seed, task, "train"))
        if ckpt_path:
            checkpoint.save(model, opt, recipe, seed, task, ckpt_path)
        print(f"  seed {seed}: task {task} of {point} trained.", flush=True)
    # The labels of the last task. These are the old labels that unlearning works on.
    task_labels = picture_labels(y_tr.cpu(), seed, point).to(device)
    old = parameters_to_vector(model.parameters()).detach().clone()
    nxt = schedule[point + 1]

    def lessons(net, trainable=None, nxt=nxt):
        # Repeat r uses the same batch order for every arm, so arms are compared fairly.
        return [probe(net, x_tr, nxt[y_tr], x_vol, nxt[y_vol], cfg["probe_epochs"],
                      cfg["batch"], cfg["lr"], gen(seed, "probe", r), trainable)
                for r in range(cfg["probe_repeats"])]

    units = []

    def measure(arm, dose, net, trainable=None, **extra):
        unit = {
            "arm": arm,
            "dose": dose,
            "displacement": arms.displacement(net, old),
            "p": lessons(net, trainable),
            "stable": accuracy(net, x_stable, y_stable),
            # How many old labels the network still gets right. 20 means guessing.
            "memorized": accuracy(net, x_tr[vol_tr], task_labels[vol_tr]),
            "weight_size": weight_size(net),
            "dead_units": dead_units(net, x_va),
        } | extra
        units.append(unit)
        base = sum(units[0]["p"]) / len(unit["p"])
        mean = sum(unit["p"]) / len(unit["p"])
        name = label(unit)
        note = "   (dose not reached)" if extra.get("reached") is False else ""
        print(f"  seed {seed}, {name:<28} P {mean:5.1f}%   gain {mean - base:+5.1f}   "
              f"stable {unit['stable']:4.1f}%   weights moved {unit['displacement']:5.1%}{note}",
              flush=True)

    # A brand new network gets the same lessons. It shows what full health looks like.
    fresh = [probe(make_model(gen(seed, "fresh", r)).to(device), x_tr, nxt[y_tr], x_vol, nxt[y_vol],
                   cfg["probe_epochs"], cfg["batch"], cfg["lr"], gen(seed, "probe", r))
             for r in range(cfg["probe_repeats"])]
    print(f"  seed {seed}, a brand new network for comparison: P {sum(fresh) / len(fresh):.1f}%")

    # Every arm starts from its own copy of the same damaged network.
    measure("nothing", None, model)

    net = copy.deepcopy(model)
    init_linear(net[-1], gen(seed, "head"))
    measure("head", None, net)

    net = copy.deepcopy(model)
    # Dead units are looked for on the training pictures, not on the validation pictures.
    n = arms.dead_reset(net, x_tr, gen(seed, "dead"))
    measure("dead", None, net, units_reset=n)

    net = copy.deepcopy(model)
    n = arms.dead_reset(net, x_tr, gen(seed, "dead"), silent=True)
    measure("dead_silent", None, net, units_reset=n)

    for dose in cfg["doses"]:
        net = copy.deepcopy(model)
        arms.shrink(net, dose)
        measure("shrink", dose, net)

        net = copy.deepcopy(model)
        arms.add_noise(net, dose, gen(seed, "noise", dose))
        measure("noise", dose, net)

        net = copy.deepcopy(model)
        steps, reached = arms.unlearn(
            net, x_tr[vol_tr], task_labels[vol_tr], x_tr[~vol_tr], y_tr[~vol_tr], vol, dose,
            cfg["lr"], cfg["batch"], cfg["unlearn_max_steps"], gen(seed, "unlearn", dose))
        measure("unlearn", dose, net, steps=steps, reached=reached)

        net = copy.deepcopy(model)
        steps, reached = arms.unlearn(
            net, x_tr[vol_tr], task_labels[vol_tr], x_tr[~vol_tr], y_tr[~vol_tr], vol, dose,
            cfg["lr"], cfg["batch"], cfg["unlearn_max_steps"], gen(seed, "unlearn_soft", dose),
            soft=True)
        measure("unlearn_soft", dose, net, steps=steps, reached=reached)

    if "control_noise_dose" in cfg:
        # Control arms: is it the dead units that matter, or would any units do?
        dead = arms.find_dead(model, x_tr)
        some_dead, some_living = arms.pick_units(dead, gen(seed, "pick"))
        for arm, picked in (("dead_some", some_dead), ("living_some", some_living)):
            net = copy.deepcopy(model)
            n = arms.reset_units(net, picked, gen(seed, "dead"), silent=True)
            measure(arm, None, net, units_reset=n)

        # The noise arm of this dose, cut into two parts. Same random numbers as that arm.
        dose = cfg["control_noise_dose"]
        on_dead = arms.incoming_mask(model, dead)
        for arm, keep in (("noise_dead", on_dead), ("noise_living", 1 - on_dead)):
            net = copy.deepcopy(model)
            arms.add_noise(net, dose, gen(seed, "noise", dose), keep)
            measure(arm, dose, net)

    if "wake_shares" in cfg:
        # How many dead units must wake up? Every share gets the same new weights
        # as the full silent start, so the shares can be compared directly.
        dead = arms.find_dead(model, x_tr)
        for share in cfg["wake_shares"]:
            net = copy.deepcopy(model)
            picked = arms.pick_share(dead, share, gen(seed, "share", share))
            n = arms.reset_units(net, picked, gen(seed, "dead"), silent=True)
            measure("dead_share", None, net, units_reset=n, share=share)

    if "learn_parts" in cfg:
        # Which units do the learning? Same repaired network, only some weights may change.
        dead = arms.find_dead(model, x_tr)
        net = copy.deepcopy(model)
        n = arms.reset_units(net, dead, gen(seed, "dead"), silent=True)
        for part in cfg["learn_parts"]:
            measure(f"learn_{part}", None, net, arms.learn_masks(net, dead, part), units_reset=n)

    compare = {}
    if "curve_epochs" in cfg:
        # A fair new network: it first learns the stable classes, as the old network did.
        pre = make_model(gen(seed, "pretrain")).to(device)
        train(pre, torch.optim.Adam(pre.parameters(), lr=cfg["lr"]), x_tr[~vol_tr], y_tr[~vol_tr],
              cfg["pretrain_epochs"], cfg["batch"], gen(seed, "pretrain", "train"))
        silent = copy.deepcopy(model)
        arms.dead_reset(silent, x_tr, gen(seed, "dead"), silent=True)
        # Repeat r gets network nets[name](r). Only the brand new network differs per repeat.
        nets = {"nothing": lambda r: model, "dead_silent": lambda r: silent,
                "fresh": lambda r: make_model(gen(seed, "fresh", r)).to(device),
                "pretrained": lambda r: pre}
        # Same batch orders as the 1 epoch lessons, so epoch 1 here equals P above.
        curves = {name: [probe(net(r), x_tr, nxt[y_tr], x_vol, nxt[y_vol], cfg["curve_epochs"],
                               cfg["batch"], cfg["lr"], gen(seed, "probe", r), every_epoch=True)
                         for r in range(cfg["probe_repeats"])]
                  for name, net in nets.items()}
        # Every 5th validation picture: all classes, and a table small enough for any GPU.
        ranks = {name: variety(net(0), x_va[::5]) for name, net in nets.items()}
        compare = {"pretrained_stable": accuracy(pre, x_stable, y_stable),
                   "units_per_layer": [len(d) for _, d in arms.find_dead(model, x_va[:1])],
                   "curves": curves, "variety": ranks}
        print(f"  seed {seed}, pretrained new network: stable {compare['pretrained_stable']:.1f}%. "
              f"P after each epoch of a {cfg['curve_epochs']} epoch lesson:", flush=True)
        print(f"    {'epoch':<24}" + "".join(f"{e + 1:7}" for e in shown(cfg["curve_epochs"])))
        for name, runs in curves.items():
            mean = [sum(c[e] for c in runs) / len(runs) for e in shown(cfg["curve_epochs"])]
            print(f"    {COMPARE_NAMES[name]:<24}" + "".join(f"{v:7.1f}" for v in mean))
        print(f"  seed {seed}, variety of responses per hidden layer "
              f"(units per layer: {' '.join(map(str, compare['units_per_layer']))}):")
        for name, r in ranks.items():
            print(f"    {COMPARE_NAMES[name]:<24}" + "".join(f"{v:7.1f}" for v in r), flush=True)

    if "after_tasks" in cfg:
        # Does the repair last? Train three networks on the next tasks and measure P after each.
        silent = copy.deepcopy(model)
        arms.dead_reset(silent, x_tr, gen(seed, "dead"), silent=True)
        after = {}
        for name, net in (("nothing", copy.deepcopy(model)), ("dead_silent", silent),
                          ("fresh", make_model(gen(seed, "fresh", 0)).to(device))):
            net_opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
            if name != "fresh":
                # A real copy: the two networks must not share the optimizer's numbers.
                net_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
            after[name] = []
            for task in range(point + 1, point + 1 + cfg["after_tasks"]):
                # The same labels and batch order as the old training would have had.
                train(net, net_opt, x_tr, picture_labels(y_tr.cpu(), seed, task).to(device),
                      cfg["epochs_per_task"], cfg["batch"], gen(seed, task, "train"))
                step = {"task": task, "p": lessons(net, nxt=schedule[task + 1]),
                        "stable": accuracy(net, x_stable, y_stable), "dead_units": dead_units(net, x_va)}
                after[name].append(step)
                print(f"  seed {seed}, {COMPARE_NAMES[name]:<22} after task {task}: "
                      f"P {sum(step['p']) / len(step['p']):5.1f}%   stable {step['stable']:4.1f}%   "
                      f"dead units per layer {' '.join(f'{d:.0f}%' for d in step['dead_units'])}",
                      flush=True)
        compare["after"] = after

    # The arms must not have changed the damaged network itself.
    assert arms.displacement(model, old) == 0
    return {"seed": seed, "point": point, "volatile_classes": volatile_classes(seed),
            "fresh": fresh, "units": units} | compare


def summary(results):
    """Return the lines of the final table: one line per arm and dose, averaged over seeds."""
    lines = [f"{'repair':<30}{'P':>7}{'gain':>8}{'seeds with gain above 0':>26}{'stable':>9}"]
    for i, unit in enumerate(results[0]["units"]):
        p = [sum(r["units"][i]["p"]) / len(unit["p"]) for r in results]
        base = [sum(r["units"][0]["p"]) / len(unit["p"]) for r in results]
        gains = [a - b for a, b in zip(p, base)]
        stable = sum(r["units"][i]["stable"] for r in results) / len(results)
        lines.append(f"{label(unit):<30}{sum(p) / len(p):>6.1f}%{sum(gains) / len(gains):>+8.1f}"
                     f"{sum(g > 0 for g in gains):>19} of {len(gains):<4}{stable:>8.1f}%")
    fresh = sum(sum(r["fresh"]) / len(r["fresh"]) for r in results) / len(results)
    lines.append(f"{'a brand new network':<30}{fresh:>6.1f}%")
    if "curves" in results[0]:
        mean = lambda v: sum(v) / len(v)
        epochs = len(results[0]["curves"]["nothing"][0])
        stable = mean([r["pretrained_stable"] for r in results])
        lines += ["", f"Pretrained new network: stable {stable:.1f}% right after its training.",
                  "P after each epoch of the long lesson:",
                  f"{'network':<26}" + "".join(f"{'epoch ' + str(e + 1):>9}" for e in shown(epochs))]
        for name in COMPARE_NAMES:
            curve = [mean([mean([c[e] for c in r["curves"][name]]) for r in results]) for e in shown(epochs)]
            lines.append(f"{COMPARE_NAMES[name]:<26}" + "".join(f"{v:>9.1f}" for v in curve))
        units = results[0]["units_per_layer"]
        lines += ["", "Variety of responses (effective rank) per hidden layer:",
                  f"{'network':<26}" + "".join(f"{f'layer {i + 1} of {n}':>15}" for i, n in enumerate(units))]
        for name in COMPARE_NAMES:
            ranks = [mean([r["variety"][name][i] for r in results]) for i in range(len(units))]
            lines.append(f"{COMPARE_NAMES[name]:<26}" + "".join(f"{v:>15.1f}" for v in ranks))
    if "after" in results[0]:
        mean = lambda v: sum(v) / len(v)
        p = lambda step: mean(step["p"])
        tasks = [s["task"] for s in results[0]["after"]["nothing"]]
        # Where each network starts: P at the repair point, from the units above.
        start = {"nothing": lambda r: p(r["units"][0]), "dead_silent": lambda r: p(r["units"][3]),
                 "fresh": lambda r: mean(r["fresh"])}
        lines += ["", "P while training goes on after the repair (\"start\" = right after the repair):",
                  f"{'network':<26}{'start':>7}" + "".join(f"{'task ' + str(t):>9}" for t in tasks)]
        for name in start:
            row = [mean([start[name](r) for r in results])]
            row += [mean([p(r["after"][name][i]) for r in results]) for i in range(len(tasks))]
            lines.append(f"{COMPARE_NAMES[name]:<26}{row[0]:>6.1f}%" + "".join(f"{v:>8.1f}%" for v in row[1:]))
        wins = sum(p(r["after"]["dead_silent"][-1]) > p(r["after"]["fresh"][-1]) for r in results)
        lines.append(f"Seeds where the repaired network beats the new one after task {tasks[-1]}: "
                     f"{wins} of {len(results)}")
        layers = len(results[0]["after"]["nothing"][0]["dead_units"])
        lines += ["", f"Dead units after task {tasks[-1]}, in percent:",
                  f"{'network':<26}" + "".join(f"{'layer ' + str(i + 1):>9}" for i in range(layers))]
        for name in start:
            dead = [mean([r["after"][name][-1]["dead_units"][i] for r in results]) for i in range(layers)]
            lines.append(f"{COMPARE_NAMES[name]:<26}" + "".join(f"{v:>8.0f}%" for v in dead))
    return lines


def git(*args):
    """Run one git command in the repo and return what it prints."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    # ponytail: main() repeats the frame of experiments/stage0.py (config, bucket, skip finished seeds).
    # Move the shared part into pu/ when a third entry script needs it.
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the code works")
    parser.add_argument("--first-seeds", type=int, metavar="N",
                        help="run only the first N seeds of the config, to look before paying for all")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.first_seeds:
        # The same command without --first-seeds runs the other seeds later.
        # Finished seeds are in the bucket and are skipped, so nothing is paid twice.
        cfg["seeds"] = cfg["seeds"][:args.first_seeds]
    # Each config gets its own results folder, named after the config file.
    name = Path(args.config).stem
    out = ROOT / "results" / name
    if args.smoke:
        cfg.update(seeds=[0], point=1, epochs_per_task=1, probe_epochs=1, probe_repeats=2,
                   doses=[0.1], unlearn_max_steps=20, train_per_class=20, val_per_class=20)
        if "control_noise_dose" in cfg:
            cfg["control_noise_dose"] = 0.1
        if "curve_epochs" in cfg:
            cfg.update(curve_epochs=2, pretrain_epochs=1)
        if "after_tasks" in cfg:
            cfg["after_tasks"] = 2
        out = out / "smoke"
    # This is a first look on dev seeds. Confirmation seeds wait for PREREG.md.
    assert all(0 <= s <= 9 for s in cfg["seeds"]), "This run uses dev seeds 0 to 9 only"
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
        # Upload the config before any training, so a wrong key fails in the first seconds.
        storage.upload(args.config, f"{prefix}/config.json")
    tier_text, load_data, _ = TIERS[cfg.get("tier", "S")]
    x, y = load_data(ROOT / "data")

    print(GUIDE.format(tasks=cfg["point"] + 1, n=cfg["probe_epochs"], r=cfg["probe_repeats"]))
    if "control_noise_dose" in cfg:
        print(CONTROL_GUIDE.format(d=cfg["control_noise_dose"]))
    if "wake_shares" in cfg or "learn_parts" in cfg:
        print(UNITS_GUIDE)
    if "curve_epochs" in cfg:
        print(COMPARE_GUIDE.format(pre=cfg["pretrain_epochs"], e=cfg["curve_epochs"]))
    if "after_tasks" in cfg:
        print(LASTING_GUIDE.format(k=cfg["after_tasks"]))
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
    print(f"Running on: {device}. Seeds: {cfg['seeds']}. Repair after task {cfg['point']}. "
          f"Doses: {cfg['doses']}.")

    results = []
    for seed in cfg["seeds"]:
        path = out / f"seed{seed}.json"
        key = f"{prefix}/seed{seed}.json"
        # A seed already in the bucket is fetched and skipped,
        # so a disconnect loses one seed at most. The smoke run saves nothing there.
        if not args.smoke and storage.download(key, path):
            results.append(json.loads(path.read_text()))
            print(f"seed {seed}: already finished and saved in the bucket, skipped.")
            continue
        # ponytail: one result file per seed, not per seed and arm. All arms of a seed
        # share the long training, so a restart redoes the whole seed.
        start = time.time()
        # The smoke run saves and loads no checkpoints.
        result = run_seed(x, y, seed, cfg, device, None if args.smoke else out / "checkpoint.pt") | {
            "config": cfg, "commit": commit, "version": version,
            "machine": machine, "minutes": round((time.time() - start) / 60, 1)}
        path.write_text(json.dumps(result, indent=1))
        if not args.smoke:
            storage.upload(path, key)
        results.append(result)
        print(f"seed {seed} done in {result['minutes']} minutes.\n", flush=True)

    print(f"Final table: averages over {len(results)} seeds.")
    print("\n".join(summary(results)))
    if cfg["doses"]:
        print("\nRead it like this: compare lines with the same change. Does soft unlearning beat\n"
              "random noise and shrink weights there? Then compare the two \"wake up\" lines:\n"
              "does the silent start keep the gain and lose less on the stable classes?\n"
              "This is a first look on dev seeds, not a final test.")
    if "wake_shares" in cfg or "learn_parts" in cfg:
        print("\nGroup 1: find the smallest share of dead units whose gain is close to the full\n"
              "\"wake up, silent start\". Group 2: if \"only new units learn\" is close to the full\n"
              "silent start, the woken units do the learning. If \"only old units learn\" is also\n"
              "high, the old units can still learn once they get new inputs.\n"
              "This is a first look on dev seeds, not a final test.")
    if "curve_epochs" in cfg:
        print("\nLong lesson: if \"wake up, silent start\" stays above the pretrained new network\n"
              "at every epoch, the repaired network learns better for more than knowing the\n"
              "stable classes. Variety: compare \"nothing\" with the other three. A much lower\n"
              "number means that layer carries fewer independent signals.\n"
              "This is a first look on dev seeds, not a final test.")
    if "after_tasks" in cfg:
        print("\nTraining on: if \"wake up, silent start\" stays near \"a brand new network\" at\n"
              "every task, the repair lasts. If it slides down toward \"nothing\", it does not.\n"
              "Rising dead units in the repaired network would say why.\n"
              "This is a first look on dev seeds, not a final test.")
    if "control_noise_dose" in cfg:
        print("\nControl arms: \"wake up some dead units\" and \"reset living units\" reset the same\n"
              "number of units. If only the first helps, the dead units are what matters.\n"
              "\"noise on dead\" and \"noise on living\" are the two parts of one noise arm.\n"
              "The part with the larger gain is the part that does the repair.")


if __name__ == "__main__":
    main()
