"""Summarize paired runs, plot measured traces and prepare blinded dialogue samples."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import mean

from data import save, save_lines
from scipy.stats import friedmanchisquare, wilcoxon


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def compare(inputs, output):
    methods = {}
    matched = {}
    datasets = set()
    for spec in inputs:
        name, location = spec.split("=", 1)
        if name in methods:
            raise ValueError(f"Duplicate method {name}")
        values = {}
        for path in sorted(Path(location).glob("*/metrics.json")):
            r = read(path)
            if r["seed"] in values:
                raise ValueError("Duplicate seed per method")
            if not r.get("data_sha256"):
                raise ValueError(f"Missing input fingerprint in {path}")
            datasets.add(r["data_sha256"])
            episode_path = path.with_name("episodes.jsonl")
            with episode_path.open(encoding="utf-8") as fp:
                episodes = (json.loads(line) for line in fp if line.strip())
                keys = [
                    (e["id"], e["persona"], e["seed"], tuple(e["concepts"]))
                    for e in episodes
                ]
            if len(keys) != r["count"] or len({k[:3] for k in keys}) != len(keys):
                raise ValueError(f"Missing or repeated episodes in {episode_path}")
            pairing = (
                r["rule_free"],
                r["models"]["student"],
                r["models"]["judge"],
                set(keys),
            )
            if pairing != matched.setdefault(r["seed"], pairing):
                raise ValueError(
                    f"Unmatched evaluation cases or simulator for seed {r['seed']}"
                )
            values[r["seed"]] = r["hv_deployed"]
        methods[name] = values
    if len(datasets) > 1:
        raise ValueError("Held-out input files differ across runs")
    first = next(iter(methods.values()))
    if (
        len(first) < 2
        or len(methods) < 2
        or any(set(v) != set(first) for v in methods.values())
    ):
        raise ValueError("Methods require the same two or more seeds")
    observations = {m: [v[i] for i in sorted(first)] for m, v in methods.items()}
    pairs = []
    for a, b in combinations(observations, 2):
        deltas = [x - y for x, y in zip(observations[a], observations[b])]
        p = float(wilcoxon(deltas).pvalue) if any(deltas) else 1.0
        pairs.append({"a": a, "b": b, "mean_difference": mean(deltas), "p": p})
    pairs.sort(key=lambda v: v["p"])
    adjusted = 0.0
    for i, row in enumerate(pairs):
        adjusted = min(1.0, max(adjusted, (len(pairs) - i) * row["p"]))
        row["p_holm"] = adjusted
    friedman = None
    if len(methods) >= 3:
        friedman = (
            1.0
            if all(len(set(block)) == 1 for block in zip(*observations.values()))
            else float(friedmanchisquare(*observations.values()).pvalue)
        )
    save(
        output,
        {
            "seeds": sorted(first),
            "mean_hv": {m: mean(v) for m, v in observations.items()},
            "pairs": pairs,
            "friedman_p": friedman,
        },
    )


def plot(ensemble, episodes, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    steps = read(ensemble)["history"]
    runs = lines(episodes)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    axes[0].plot([s["rollouts"] for s in steps], [s["hv"] for s in steps], marker=".")
    axes[0].set(xlabel="Evolution rollouts", ylabel="Training archive hypervolume")
    for persona in sorted({r["persona"] for r in runs}):
        group = [r for r in runs if r["persona"] == persona]
        by_turn = defaultdict(list)
        for r in group:
            for t in r["turns"]:
                by_turn[t["turn"] + 1].append(t["ru"][0])
        axes[1].plot(
            sorted(by_turn), [mean(by_turn[k]) for k in sorted(by_turn)], label=persona
        )
    axes[1].axhline(0.35, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set(
        xlabel="Dialogue turn", ylabel="Passive response-use membership", ylim=(0, 1)
    )
    axes[1].legend(fontsize=7)
    values = sorted(r["metrics"]["j"][0] for r in runs)
    axes[2].step(
        [0] + values,
        [0] + [(i + 1) / len(values) for i in range(len(values))],
        where="post",
    )
    axes[2].set(
        xlabel="Gated mastery", ylabel="Empirical CDF", xlim=(0, 1), ylim=(0, 1.02)
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def blind(inputs, data, output, n, seed):
    tasks = {row["id"]: row for row in lines(data)}
    rng = Random(seed)
    groups = {
        name: lines(file) for name, file in (spec.split("=", 1) for spec in inputs)
    }
    indices = {
        name: {(r["id"], r["persona"], r["seed"]): r for r in runs}
        for name, runs in groups.items()
    }
    shared = set.intersection(*(set(index) for index in indices.values()))
    if len(shared) < n:
        raise ValueError("Insufficient matched episodes for the requested review")
    selected = rng.sample(sorted(shared), n)
    samples = [(name, index[k]) for name, index in indices.items() for k in selected]
    rng.shuffle(samples)
    packet, key = [], []
    for i, (name, r) in enumerate(samples):
        label = f"dialogue-{i + 1:04}"
        task = tasks[r["id"]]
        packet.append(
            {
                "review_id": label,
                "problem": task["problem"],
                "reference": task["answer"],
                "turns": [
                    {
                        "student": t["student"],
                        "tutor": t["outputs"]["verification"]["reply"],
                    }
                    for t in r["turns"]
                ],
            }
        )
        key.append(
            {"review_id": label, "method": name, "task_id": r["id"], "seed": r["seed"]}
        )
    save_lines(output / "review.jsonl", packet)
    save_lines(output / "assignment-key.jsonl", key)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="command", required=True)
    compare_cmd = subs.add_parser("compare")
    compare_cmd.add_argument("--method", action="append", required=True)
    compare_cmd.add_argument("--output", required=True, type=Path)
    plots = subs.add_parser("plot")
    plots.add_argument("--ensemble", required=True, type=Path)
    plots.add_argument("--episodes", required=True, type=Path)
    plots.add_argument("--output", required=True, type=Path)
    review = subs.add_parser("blind")
    review.add_argument("--method", action="append", required=True)
    review.add_argument("--data", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--n", type=int, default=200)
    review.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "compare":
        compare(args.method, args.output)
    elif args.command == "plot":
        plot(args.ensemble, args.episodes, args.output)
    else:
        blind(args.method, args.data, args.output, args.n, args.seed)
