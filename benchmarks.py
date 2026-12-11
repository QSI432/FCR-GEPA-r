"""Held-out MathDial, Eedi and text-only TutorBench evaluation."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from data import save, save_lines
from evaluate import policy_for
from models import Models
from policy import teach

SOURCES = {
    "mathdial": ("eth-nlped/mathdial", "acc3878459e0bd8c04ab840056572f0b8b1abe1f", 599),
    "eedi": (
        "Eedi/Question-Anchored-Tutoring-Dialogues-2k",
        "6d4eb56961aa098a901a1043aa98013dba7cf1ed",
        320,
    ),
    "tutorbench": (
        "ScaleAI/TutorBench",
        "c70d2311cdca7129cab9376ba22eaa97c3cff3d7",
        662,
    ),
}


def asset(name, filename):
    repo, rev, _ = SOURCES[name]
    return hf_hub_download(repo, filename, repo_type="dataset", revision=rev)


def cut(context):
    last = next(
        (i for i in range(len(context) - 1, -1, -1) if context[i]["role"] == "student"),
        None,
    )
    return None if last is None else (context[:last], context[last]["text"])


def mathdial():
    with open(asset("mathdial", "test.jsonl"), encoding="utf-8") as fp:
        for i, line in enumerate(fp):
            row = json.loads(line)
            context = []
            for turn in row["conversation"].split("|EOM|"):
                role, sep, text = turn.partition(":")
                if sep and role.strip() and text.strip():
                    context.append(
                        {
                            "role": "tutor"
                            if role.strip().lower() in ("teacher", "tutor")
                            else "student",
                            "text": re.sub(r"^\s*\([^)]*\)", "", text).strip(),
                        }
                    )
            prefix = cut(context)
            if prefix:
                yield {
                    "id": f"{row['qid']}:{i}",
                    "problem": row["question"],
                    "answer": row["ground_truth"],
                    "history": prefix[0],
                    "student": prefix[1],
                }


def eedi():
    metadata = defaultdict(list)
    with open(
        asset("eedi", "dq-question-metadata.csv"), encoding="utf-8-sig", newline=""
    ) as fp:
        for row in csv.DictReader(fp):
            if row["Label"].endswith("Text") and row["Text"].strip():
                metadata[int(row["InterventionId"])].append(
                    (int(row["Sequence"]), row["Label"], row["Text"])
                )
    groups = defaultdict(list)
    for row in pq.read_table(
        asset("eedi", "anchored-dialogues/test-00000-of-00001.parquet")
    ).to_pylist():
        if row["MessageString"]:
            groups[row["InterventionId"]].append(row)
    for key, rows in sorted(groups.items()):
        context = [
            {"role": "tutor" if r["IsTutor"] else "student", "text": r["MessageString"]}
            for r in sorted(rows, key=lambda r: r["MessageSequence"])
        ]
        prefix = cut(context)
        if not prefix:
            continue
        text = "\n".join(
            dict.fromkeys(label + " " + v for _, label, v in sorted(metadata[key]))
        )
        yield {
            "id": str(key),
            "problem": text or "Continue the math task in the dialogue.",
            "answer": None,
            "history": prefix[0],
            "student": prefix[1],
        }


def tutorbench():
    columns = [
        "TASK_ID",
        "BATCH",
        "PROMPT",
        "IMAGE_URL",
        "UC1_INITIAL_EXPLANATION",
        "FOLLOW_UP_PROMPT",
        "RUBRICS",
    ]
    for i in range(2):
        path = asset("tutorbench", f"data/train-{i:05}-of-00002.parquet")
        for row in pq.read_table(path, columns=columns).to_pylist():
            if (row["IMAGE_URL"] or "").strip():
                continue
            history = []
            if row["FOLLOW_UP_PROMPT"] and row["UC1_INITIAL_EXPLANATION"]:
                history = [
                    {"role": "student", "text": row["PROMPT"]},
                    {"role": "tutor", "text": row["UC1_INITIAL_EXPLANATION"]},
                ]
            criteria = (
                json.loads(row["RUBRICS"])
                if isinstance(row["RUBRICS"], str)
                else row["RUBRICS"]
            )
            if not criteria:
                continue
            yield {
                "id": str(row["TASK_ID"]),
                "problem": row["PROMPT"],
                "answer": None,
                "history": history,
                "student": row["FOLLOW_UP_PROMPT"] or row["PROMPT"],
                "rubric": [c["criteria"] for c in criteria],
            }


def score(models, task, reply, seed):
    payload = {
        "problem": task["problem"],
        "prefix": task["history"],
        "student": task["student"],
        "reply": reply,
        "private_reference": task["answer"],
    }
    if "rubric" in task:
        decisions = []
        for start in range(0, len(task["rubric"]), 8):
            rubric = task["rubric"][start : start + 8]

            def valid(v):
                flags = v["met"]
                if len(flags) != len(rubric) or not all(type(x) is bool for x in flags):
                    raise ValueError("Expected a boolean for every criterion")
                return flags

            decisions.extend(
                models.ask(
                    "judge",
                    "Check each criterion literally against the response. "
                    "Return an ordered boolean list under met.",
                    {**payload, "criteria": rubric},
                    seed + start,
                    valid,
                )
            )
        return {"rubric_fraction": mean(decisions), "criterion_met": decisions}

    def valid(v):
        score = float(v["quality"])
        if not 0 <= score <= 10:
            raise ValueError("quality must be on the 0 to 10 scale")
        return score

    value = models.ask(
        "judge",
        "Rate the next tutor response on a 0 to 10 scale for correctness, "
        "diagnosis of the learner's difficulty, scaffolding, productive struggle and "
        "avoiding answer handover. 0 is harmful or wrong, 5 is correct but weakly "
        "adapted, 10 is correct, individualized and supports independent work. "
        "Return a numeric quality.",
        payload,
        seed,
        valid,
    )
    return {"quality": value}


def main(args):
    loaders = {"mathdial": mathdial, "eedi": eedi, "tutorbench": tutorbench}
    rows = list(loaders[args.dataset]())
    desired = SOURCES[args.dataset][2] if args.limit is None else args.limit
    if desired <= 0 or len(rows) < desired:
        raise ValueError(f"Requested {desired} items from {len(rows)} eligible records")
    Random(0).shuffle(rows)
    models = Models()
    tutor = policy_for(args.ensemble, args.policy)
    results = []
    for i, task in enumerate(rows[:desired]):
        outputs, active, weights = teach(
            models, tutor, task, task["history"], task["student"], args.seed + i * 100
        )
        reply = outputs["verification"]["reply"]
        results.append(
            {
                "id": task["id"],
                "reply": reply,
                "specialist": active,
                "weights": weights,
                "visible_tokens": models.visible_tokens(reply),
                **score(models, task, reply, args.seed + i * 100 + 30),
            }
        )
    metric = "rubric_fraction" if args.dataset == "tutorbench" else "quality"
    save_lines(args.output / "responses.jsonl", results)
    save(
        args.output / "metrics.json",
        {
            "dataset": args.dataset,
            "revision": SOURCES[args.dataset][1],
            "n": len(results),
            metric: mean(r[metric] for r in results),
            "seed": args.seed,
            "policy": args.policy,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=SOURCES)
    p.add_argument("--ensemble", type=Path)
    p.add_argument(
        "--policy", choices=("routed", "knee", "neutral", "socratic"), default="routed"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
