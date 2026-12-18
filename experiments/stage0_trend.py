"""Trend of the stage 0 gate over tasks, read from the saved results.

This script trains nothing and needs no GPU. It fetches the saved seed files
of one finished run from the bucket and writes two tables:
  per task: the average over seeds, to show when the loss starts
  per seed: when the loss starts and how strong it is in each half of the run

Names used in the tables (the saved files use the names in brackets):
  old network    = the network trained on all tasks so far      (warm)
  new network    = a brand new, untrained network                (fresh)
  new last layer = the old network with only its last layer new  (headreset)
  gap            = new network minus old network, in points

Run:  python experiments/stage0_trend.py --config configs/stage0_probe1_tasks20.json --tag exp-stage0-v3
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def summarize(results, gap_points):
    """Turn the saved results of all seeds into one markdown text."""
    n_tasks = len(results[0]["rows"])
    half = n_tasks // 2
    # gaps[i][t] = gap of seed number i after task t
    gaps = [[r["fresh"] - r["warm"] for r in res["rows"]] for res in results]

    def col(name, t):
        return [res["rows"][t][name] for res in results]

    lines = [
        "## Per task, average over seeds",
        "",
        f"| After task | Old network | New network | New last layer | Gap | Seeds with gap of {gap_points} or more |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in range(n_tasks):
        gap_t = [g[t] for g in gaps]
        lines.append(
            f"| {t} | {mean(col('warm', t)):.1f} | {mean(col('fresh', t)):.1f} | "
            f"{mean(col('headreset', t)):.1f} | {mean(gap_t):+.1f} | "
            f"{sum(g >= gap_points for g in gap_t)} of {len(results)} |")

    lines += [
        "",
        "## Per seed",
        "",
        "- Start of loss: the first task where the gap reaches the limit.",
        "- Large gaps: how many tasks in that half have a gap at or above the limit.",
        "- Last layer gap: new network minus new last layer, averaged over all tasks.",
        "  Near zero or below means a new last layer alone repairs the loss.",
        "",
        f"| Seed | Start of loss | Large gaps, tasks 0 to {half - 1} | Large gaps, tasks {half} to {n_tasks - 1} | "
        "Mean gap, last 5 tasks | Lowest old network score | Last layer gap |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for res, g in zip(results, gaps):
        big = [t for t in range(n_tasks) if g[t] >= gap_points]
        head_gap = mean(r["fresh"] - r["headreset"] for r in res["rows"])
        lines.append(
            f"| {res['seed']} | {'task ' + str(big[0]) if big else 'never'} | "
            f"{sum(t < half for t in big)} of {half} | {sum(t >= half for t in big)} of {n_tasks - half} | "
            f"{mean(g[-5:]):+.1f} | {min(r['warm'] for r in res['rows']):.1f} | {head_gap:+.1f} |")

    first = sum(x >= gap_points for g in gaps for x in g[:half])
    second = sum(x >= gap_points for g in gaps for x in g[half:])
    lines += [
        "",
        "## In short",
        "",
        f"- Checks with a gap of {gap_points} or more in the first half: {first} of {half * len(results)}.",
        f"- Checks with a gap of {gap_points} or more in the second half: {second} of {(n_tasks - half) * len(results)}.",
        f"- Mean gap in the first half: {mean(x for g in gaps for x in g[:half]):+.1f} points.",
        f"- Mean gap in the second half: {mean(x for g in gaps for x in g[half:]):+.1f} points.",
    ]
    return "\n".join(lines) + "\n"


def main():
    from pu import storage

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tag", required=True, help="code tag of the run, for example exp-stage0-v3")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    name = Path(args.config).stem
    local = ROOT / "results" / name
    local.mkdir(parents=True, exist_ok=True)
    storage.load_env(ROOT / ".env")

    results = []
    for seed in cfg["seeds"]:
        path = local / f"seed{seed}.json"
        if path.exists() or storage.download(f"fade/{args.tag}/{name}/seed{seed}.json", path):
            results.append(json.loads(path.read_text()))
        else:
            print(f"seed {seed}: no saved result in the bucket, left out.")
    assert results, "No saved results found. Check the config and the tag."

    text = (f"# Trend of run {name}\n\nCode tag: {args.tag}. Seeds used: {len(results)}. "
            f"Made by experiments/stage0_trend.py from the saved results.\n\n"
            + summarize(results, cfg["gap_points"]))
    out = ROOT / "trajectory" / "trends" / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
