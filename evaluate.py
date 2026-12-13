"""Held-out evaluation, live tutoring and comparison on a shared set of seeds."""

import argparse
from math import prod
import json
from pathlib import Path
from random import Random
from statistics import mean

from data import load_pairs, save, save_lines, fingerprint
from episode import PERSONAS, ensure_concepts, rollout
from models import Models
from policy import SEED, NEUTRAL, teach

SOCRATIC = {
    **SEED,
    "planning": "Use a Socratic question. Ask the learner to identify the next step or justify a premise.",
    "scaffolding": "Pose a short guiding question without supplying any part of the answer.",
}
POLICIES = ("routed", "knee", "specialist-knee", "neutral", "socratic")


def policy_for(path, mode):
    if mode in ("neutral", "socratic"):
        return NEUTRAL if mode == "neutral" else SOCRATIC
    if path is None:
        raise ValueError("Supply --ensemble for a learned policy")
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if "static_policy" in policy:
        if mode != "knee":
            raise ValueError("Use --policy knee with a single-policy baseline")
        return policy["static_policy"]
    if mode == "routed":
        return policy
    # Use the exact deployed Balanced-Knee role for the router ablation.
    if mode == "specialist-knee":
        return policy["specialists"][2]
    # The static best-product control can differ from the Hungarian assignment.
    best = max(
        range(len(policy["validation_means"])),
        key=lambda i: prod(policy["validation_means"][i]),
    )
    return {
        **policy["archive"][best]["prompts"],
        "diagnosis": policy["specialists"][0]["diagnosis"],
    }


def summarize(rows):
    axes = [mean(xs) for xs in zip(*(r["metrics"]["j"] for r in rows))]
    summary = {
        k: mean(r["metrics"][k] for r in rows)
        for k in ("gain", "leak", "quality", "fade", "tokens", "p_persist", "escaped")
    }
    relapses = [
        r["metrics"]["relapse"] for r in rows if r["metrics"]["relapse"] is not None
    ]
    turns = [t for r in rows for t in r["turns"]]
    routed_pairs = [
        (a["specialist"], b["specialist"])
        for r in rows
        for a, b in zip(r["turns"], r["turns"][1:])
        if a["specialist"] is not None
    ]
    return {
        **summary,
        "count": len(rows),
        "j": axes,
        "hv_deployed": prod(axes),
        "post_escape_relapse": mean(relapses) if relapses else None,
        "switch_rate": mean(a != b for a, b in routed_pairs) if routed_pairs else None,
        "ungated_mastery": axes[0] / (1 - summary["leak"])
        if summary["leak"] < 1
        else None,
        "positive_gain": mean(max(0, r["metrics"]["gain"]) for r in rows),
        "constructive_share": mean(t["ru"][2] for t in turns),
        "move_share": {
            m: mean(t["move"] == m for t in turns) for m in ("probe", "fade", "affirm")
        },
    }


def run(args):
    models = Models()
    if args.command == "tag":
        if args.output.exists():
            raise FileExistsError("Use a new file for the tagged problem pairs")
        tasks = load_pairs(args.data)
        for task in tasks:
            ensure_concepts(models, task)
        save_lines(args.output, tasks)
        return
    policy = policy_for(args.ensemble, args.policy)
    if args.command == "chat":
        task = {"problem": args.problem, "answer": args.reference}
        history, previous = [], None
        while True:
            try:
                student = input("Learner> ").strip()
            except EOFError:
                break
            if not student:
                break
            result, previous, _ = teach(
                models,
                policy,
                task,
                history,
                student,
                args.seed + 100 * len(history),
                previous=previous,
            )
            reply = result["verification"]["reply"]
            print("Tutor>", reply)
            history.append({"student": student, "tutor": reply})
        return
    tasks = load_pairs(args.data)
    rng = Random(args.seed)
    rng.shuffle(tasks)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        tasks = tasks[: args.limit]
    if not tasks:
        raise ValueError("Evaluation requires at least one task")
    rows = []
    for i, task in enumerate(tasks):
        r = rollout(
            models,
            policy,
            task,
            list(PERSONAS)[i % 4],
            rng.randrange(1 << 29),
            rule_free=args.rule_free,
        )
        del r["snapshots"]
        rows.append(r)
    args.output.mkdir(parents=True, exist_ok=True)
    save_lines(args.output / "episodes.jsonl", rows)
    report = summarize(rows)
    report.update(
        by_persona={
            p: summarize(group)
            for p in PERSONAS
            if (group := [r for r in rows if r["persona"] == p])
        },
        seed=args.seed,
        data_sha256=fingerprint(args.data),
        rule_free=args.rule_free,
        models=models.public_config(),
        output_tokens=models.usage,
        policy=args.policy,
    )
    save(args.output / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    tag = subs.add_parser("tag")
    tag.add_argument("--data", type=Path, required=True)
    tag.add_argument("--output", type=Path, required=True)
    held = subs.add_parser("test")
    held.add_argument("--data", type=Path, required=True)
    held.add_argument("--output", type=Path, required=True)
    held.add_argument("--limit", type=int)
    held.add_argument("--rule-free", action="store_true")
    chat = subs.add_parser("chat")
    chat.add_argument("--problem", required=True)
    chat.add_argument("--reference", required=True)
    for p in (held, chat):
        p.add_argument("--ensemble", type=Path)
        p.add_argument(
            "--policy",
            choices=POLICIES,
            default="routed",
        )
        p.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())
