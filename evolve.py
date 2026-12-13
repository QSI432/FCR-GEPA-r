"""Budgeted prompt evolution, counterfactual replay and deployment-aligned validation."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean
import json

from archive import (
    Candidate,
    admit,
    choose,
    crossover_pair,
    extract,
    shared_policies,
    volume,
)
from data import fingerprint, load_pairs, save, save_lines, sources
from episode import PERSONAS, TURNS, ensure_concepts, rollout, step, utility
from models import Models, string_field
from policy import ROLES, NEUTRAL, SEED


def batch(pool, count, rng):
    names = list(PERSONAS)
    rng.shuffle(names)
    return [
        (task, names[i % len(names)], rng.randrange(1 << 29))
        for i, task in enumerate(rng.sample(pool, count))
    ]


def validation_cases(pool, seed):
    # Evolution, crossover and baseline sampling consume different amounts of RNG.
    return batch(
        sorted(pool, key=lambda task: str(task["id"])), 16, Random(f"validation:{seed}")
    )


def evaluate(models, prompts, cases):
    return [rollout(models, prompts, *case) for case in cases]


def record(path, runs):
    save_lines(path, ({k: v for k, v in r.items() if k != "snapshots"} for r in runs))


def critical(turns):
    flags = []
    for i, (a, b) in enumerate(zip(turns, turns[1:])):
        dp = b["ru"][0] - a["ru"][0]
        df = b["audit"]["frustration"] - a["audit"]["frustration"]
        blocked = a["outputs"]["verification"]["blocked"] or not a["echo"]
        if dp > 0.05 or df > 0.15 or blocked:
            flags.append((int(blocked), max(dp / 0.05, df / 0.15), i))
    if flags:
        return [item[-1] for item in sorted(flags, reverse=True)[:2]]
    return [max(range(len(turns) - 1), key=lambda i: turns[i]["ru"][0])]


def projection(a, b):
    return sum(x * y for x, y in zip(a, b))


def attribute(models, parent, cases, runs, rng):
    weights = parent.j
    norm = sum(weights)
    weights = [x / norm for x in weights] if norm else [1 / 3] * 3
    contexts = {k: [] for k in ROLES}
    credits = {k: [] for k in ROLES}
    ticks = 0

    def peak(i):
        turns = runs[i]["turns"]
        return max(a["ru"][0] * b["ru"][0] for a, b in zip(turns, turns[1:]))

    for i in sorted(range(len(runs)), key=peak, reverse=True)[:4]:
        task, _, _ = cases[i]
        run = runs[i]
        for t in critical(run["turns"]):
            original = run["turns"][t]
            horizon = min(2, TURNS - 1 - t)
            factual = utility(run["turns"][t + 1 : t + 1 + horizon], original["ru"][0])
            for k, role in enumerate(ROLES):
                policy = {**parent.prompts, role: NEUTRAL[role]}
                values, alternate_outputs = [], []
                for _ in range(2):
                    state = deepcopy(run["snapshots"][t])
                    seed = rng.randrange(1 << 29)
                    changed = step(
                        models,
                        policy,
                        task,
                        state,
                        t,
                        seed,
                        utterance=original["student"],
                        start=k,
                        prefix={r: original["outputs"][r] for r in ROLES[:k]},
                    )
                    # Intervene at the sampled turn only, then resume the parent policy.
                    future = [
                        step(models, parent.prompts, task, state, t + j, seed + 100 * j)
                        for j in range(1, horizon + 1)
                    ]
                    ticks += 1 + horizon
                    values.append(utility(future, changed["ru"][0]))
                    alternate_outputs.append(changed["outputs"][role])
                delta = [x - mean(col) for x, col in zip(factual, zip(*values))]
                best = max(
                    range(len(values)), key=lambda j: projection(weights, values[j])
                )
                credits[role].append(delta)
                contexts[role].append(
                    {
                        "problem": task["problem"],
                        "student": original["student"],
                        "history": run["snapshots"][t]["history"],
                        "role_output": original["outputs"][role],
                        "reference_output": alternate_outputs[best],
                        "credit": delta,
                        "projected": projection(weights, delta),
                    }
                )
    parent.credits = {k: [mean(col) for col in zip(*v)] for k, v in credits.items()}
    target = min(ROLES, key=lambda r: projection(weights, parent.credits[r]))
    return target, contexts[target], ticks


def rewrite(models, parent, role, evidence, rng):
    payload = {"role": role, "instructions": parent.prompts, "contrasts": evidence}
    text = models.ask(
        "proposer",
        "Improve only the target tutor role from these observed contrasts. "
        "Preserve interfaces and solution isolation. Write one short reusable instruction "
        "under the string key prompt. Do not copy task-specific answers.",
        payload,
        rng.randrange(1 << 29),
        string_field("prompt"),
    )["prompt"]
    child = Candidate({**parent.prompts, role: text}, credits=deepcopy(parent.credits))
    child.credits[role] = [0.0, 0.0, 0.0]
    return child


def merge(models, a, b, rng):
    chosen = {
        k: max((a, b), key=lambda p: (mean(p.credits[k]), sum(p.j))) for k in ROLES
    }
    prompts = {k: p.prompts[k] for k, p in chosen.items()}

    def valid(v):
        return {r: string_field(r)(v)[r] for r in ROLES}

    adjusted = models.ask(
        "proposer",
        "Check these four assembled tutor roles for conflicting "
        "instructions. Make only minimal coherence edits. Return a JSON object "
        "mapping diagnosis, planning, scaffolding and verification to prompts.",
        prompts,
        rng.randrange(1 << 29),
        valid,
    )
    return Candidate(
        adjusted,
        credits={
            k: deepcopy(p.credits[k]) if adjusted[k] == prompts[k] else [0.0, 0.0, 0.0]
            for k, p in chosen.items()
        },
    )


def restore_tuple(value):
    return tuple(map(restore_tuple, value)) if isinstance(value, list) else value


def evolve(args):
    out = args.output
    train, val = load_pairs(args.train), load_pairs(args.validation)
    if not sources(train).isdisjoint(sources(val)):
        raise ValueError("Training and validation problems overlap")
    if {str(t["id"]) for t in train}.intersection(str(t["id"]) for t in val):
        raise ValueError("Training and validation IDs overlap")
    if min(len(train) / 24, len(val) / 16) < 1 or args.budget < 184:
        raise ValueError(
            "Need >=24 training pairs, >=16 validation pairs and budget >=184"
        )
    rng, models = Random(args.seed), Models()
    config = {
        "simulator_version": 2,
        "seed": args.seed,
        "budget": args.budget,
        "variant": args.variant,
        "train": fingerprint(args.train),
        "validation": fingerprint(args.validation),
        "models": models.public_config(),
    }
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.json"
    if (out / "ensemble.json").exists():
        raise FileExistsError(f"Completed output exists: {out}")
    if not args.resume and any(out.iterdir()):
        raise FileExistsError(
            "Use a fresh output directory or --resume for a checkpoint"
        )

    def checkpoint_run():
        save(
            checkpoint,
            dict(
                config=config,
                ticks=ticks,
                iteration=iteration,
                rng=rng.getstate(),
                archive=[asdict(p) for p in pool],
                history=history,
                usage=models.usage,
                concepts={
                    str(t["id"]): t["concepts"]
                    for t in train + val
                    if t.get("concepts")
                },
            ),
        )

    if args.resume:
        old = json.loads(checkpoint.read_text(encoding="utf-8"))
        if old["config"] != config:
            raise ValueError("Checkpoint settings, data or models differ")
        pool = [Candidate(**c) for c in old["archive"]]
        ticks, iteration, history = old["ticks"], old["iteration"], old["history"]
        rng.setstate(restore_tuple(old["rng"]))
        models.usage.update(old["usage"])
        for task in train + val:
            key = str(task["id"])
            if key in old["concepts"]:
                task["concepts"] = old["concepts"][key]
                ensure_concepts(models, task)
    else:
        seed_runs = evaluate(models, SEED, batch(train, 24, rng))
        pool = [Candidate(SEED.copy(), [r["metrics"]["j"] for r in seed_runs])]
        record(out / "traces" / "seed.jsonl", seed_runs)
        ticks, iteration = 24 * TURNS, 0
        history = [{"iteration": 0, "rollouts": 24, "hv": volume([pool[0].j])}]
        checkpoint_run()

    ceiling = (args.budget - 10 * 16) * TURNS
    has_cf = args.variant != "round-robin"
    while ticks + (48 + (16 if has_cf else 0)) * TURNS <= ceiling:
        iteration += 1
        parent = choose(pool, rng, weighted=args.variant != "uniform-strength")
        parent.visits += 1
        cases = batch(train, 24, rng)
        original = evaluate(models, parent.prompts, cases)
        parent.observations.extend(r["metrics"]["j"] for r in original)
        stem = out / "traces" / f"iter-{iteration:03}"
        record(stem.with_suffix(".parent.jsonl"), original)
        if has_cf:
            target, evidence, cost = attribute(models, parent, cases, original, rng)
        else:
            target = ROLES[(iteration - 1) % 4]
            evidence = [
                {
                    "student": r["turns"][0]["student"],
                    "scores": r["metrics"]["j"],
                    "output": r["turns"][0]["outputs"][target],
                }
                for r in original[:4]
            ]
            cost = 0
        child = rewrite(models, parent, target, evidence, rng)
        trials = evaluate(models, child.prompts, cases)
        child.observations = [r["metrics"]["j"] for r in trials]
        record(stem.with_suffix(".child.jsonl"), trials)
        ticks += 48 * TURNS + cost
        fuzzy = args.variant != "crisp"
        pool = admit(pool, child, fuzzy=fuzzy)
        event = {
            "iteration": iteration,
            "target": target,
            "credit": parent.credits,
            "parent_prompts": parent.prompts,
            "offspring_prompts": child.prompts,
            "contrasts": evidence,
            "cf_turns": cost,
            "crossover": False,
        }
        pair = (
            crossover_pair(pool)
            if iteration % 4 == 0 and args.variant != "no-crossover"
            else None
        )
        if pair and ticks + 24 * TURNS <= ceiling:
            hybrid = merge(models, *pair, rng)
            trials = evaluate(models, hybrid.prompts, batch(train, 24, rng))
            hybrid.observations = [r["metrics"]["j"] for r in trials]
            record(stem.with_suffix(".cross.jsonl"), trials)
            ticks += 24 * TURNS
            points = [p.j for p in pool]
            if volume(points + [hybrid.j]) > volume(points):
                pool = admit(pool, hybrid, fuzzy=fuzzy)
            event["crossover"] = True
            event["hybrid_prompts"] = hybrid.prompts
        save(stem.with_suffix(".edit.json"), event)
        history.append(
            {
                "iteration": iteration,
                "rollouts": ticks / TURNS,
                "hv": volume([p.j for p in pool]),
                "target": target,
                "crossover": event["crossover"],
                "size": len(pool),
            }
        )
        checkpoint_run()
    policies = shared_policies(pool)
    cases = validation_cases(val, args.seed)
    for task, _, _ in cases:
        ensure_concepts(models, task)
    checkpoint_run()
    validations = []
    for i, policy in enumerate(policies):
        runs = evaluate(models, policy, cases)
        record(out / "traces" / f"validation-{i:02}.jsonl", runs)
        validations.append(runs)
    deployment = extract(policies, validations)
    total = ticks / TURNS + len(pool) * 16
    if total > args.budget:
        raise RuntimeError("Exceeded reserved validation budget")
    save(
        out / "ensemble.json",
        {
            **deployment,
            "config": config,
            "validation_ids": [task["id"] for task, _, _ in cases],
            "validation_cases": [
                {
                    "id": task["id"],
                    "persona": persona,
                    "seed": seed,
                    "concepts": task["concepts"],
                }
                for task, persona, seed in cases
            ],
            "rollouts": total,
            "tokens": models.usage,
            "history": history,
            "archive": [asdict(p) for p in pool],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=1600)
    parser.add_argument(
        "--variant",
        choices=["full", "round-robin", "crisp", "uniform-strength", "no-crossover"],
        default="full",
    )
    parser.add_argument("--resume", action="store_true")
    evolve(parser.parse_args())
