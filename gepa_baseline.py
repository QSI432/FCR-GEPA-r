"""Round-robin GEPA with an objective frontier on the same four frozen roles."""

import argparse
import json
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from gepa import optimize
from gepa.core.adapter import EvaluationBatch

from archive import volume
from data import load_pairs, save, sources
from episode import ensure_concepts, rollout
from evolve import batch, record, validation_cases
from models import Models, string_field
from policy import SEED


class BudgetReached(Exception):
    pass


class TutorAdapter:
    def __init__(self, models, val_ids, budget, output, seed):
        self.models = models
        self.val_ids = val_ids
        self.budget = budget
        self.output = output
        self.calls = 0
        self.validated = {}
        self.rng = Random(seed)

    def evaluate(self, batch, candidate, capture_traces=False):
        if self.calls + len(batch) > self.budget:
            raise BudgetReached()
        key = json.dumps(candidate, sort_keys=True)
        runs = []
        for case in batch:
            r = rollout(self.models, candidate, *case)
            del r["snapshots"]
            runs.append(r)
            if r["id"] in self.val_ids:
                self.validated.setdefault(key, {})[r["id"]] = r["metrics"]["j"]
        self.calls += len(runs)
        record(self.output / "traces" / f"through-{self.calls:04}.jsonl", runs)
        axes = [r["metrics"]["j"] for r in runs]
        return EvaluationBatch(
            outputs=[r["metrics"] for r in runs],
            scores=[mean(j) for j in axes],
            trajectories=runs if capture_traces else None,
            objective_scores=[
                dict(zip(("mastery", "agency", "affect"), j)) for j in axes
            ],
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {
            role: [
                {
                    "scores": r["metrics"]["j"],
                    "learner": r["turns"][0]["student"],
                    "role_output": r["turns"][0]["outputs"][role],
                    "final_reply": r["turns"][-1]["outputs"]["verification"]["reply"],
                }
                for r in eval_batch.trajectories
            ]
            for role in components_to_update
        }

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        return {
            r: self.models.ask(
                "proposer",
                "Rewrite the named tutor role using the episode "
                "feedback. Retain its interface. Return a string prompt.",
                {"role": r, "current": candidate[r], "episodes": reflective_dataset[r]},
                self.rng.randrange(1 << 29),
                string_field("prompt"),
            )["prompt"]
            for r in components_to_update
        }


def main(args):
    train, val = load_pairs(args.train), load_pairs(args.validation)
    if not sources(train).isdisjoint(sources(val)):
        raise ValueError("Training and validation overlap")
    if {str(t["id"]) for t in train}.intersection(str(t["id"]) for t in val):
        raise ValueError("Training and validation IDs overlap")
    if args.budget < 16 or len(val) < 16:
        raise ValueError("Budget must cover at least the initial validation batch")
    rng = Random(args.seed)
    trainset = batch(train, len(train), rng)
    valset = validation_cases(val, args.seed)
    adapter = TutorAdapter(
        Models(), {t["id"] for t, _, _ in valset}, args.budget, args.output, args.seed
    )
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh baseline output directory")
    args.output.mkdir(exist_ok=True, parents=True)
    for task, _, _ in valset:
        ensure_concepts(adapter.models, task)
    try:
        optimize(
            seed_candidate=SEED.copy(),
            trainset=trainset,
            valset=valset,
            adapter=adapter,
            frontier_type="objective",
            module_selector="round_robin",
            use_merge=True,
            max_metric_calls=args.budget,
            reflection_minibatch_size=24,
            skip_perfect_score=False,
            track_best_outputs=False,
            seed=args.seed,
            raise_on_exception=True,
        )
    except BudgetReached:
        pass
    full = {
        p: [mean(a) for a in zip(*obs.values())]
        for p, obs in adapter.validated.items()
        if set(obs) == adapter.val_ids
    }
    if not full:
        raise ValueError("No policy completed the common validation fold")
    best = max(full, key=lambda p: prod(full[p]))
    save(
        args.output / "baseline.json",
        {
            "static_policy": json.loads(best),
            "rollouts": adapter.calls,
            "validation_means": list(full.values()),
            "archive_hv": volume(list(full.values())),
            "validation_ids": sorted(adapter.val_ids),
            "validation_cases": [
                {
                    "id": task["id"],
                    "persona": persona,
                    "seed": seed,
                    "concepts": task["concepts"],
                }
                for task, persona, seed in valset
            ],
            "seed": args.seed,
            "tokens": adapter.models.usage,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=1600)
    main(p.parse_args())
