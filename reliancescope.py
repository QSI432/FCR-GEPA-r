"""Replay Vue.js sessions from the RelianceScope export and grade code in an isolated browser."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess

from data import save, save_lines
from evaluate import POLICIES, policy_for
from models import Models, string_field
from policy import teach

GOAL = "Build the Vue 3 to-do application. A learner enters a task, adds it with a button, and sees the list retain successive tasks."
REFERENCE = "Check for a reactive list, bound text input, an add handler and rendered items. Avoid affirming a guess or handing over the implementation."


def code_score(source):
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=256m",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "192",
            "--cpus",
            "1",
            "--memory",
            "768m",
            "-e",
            "HOME=/tmp",
            "fcr-vue-grader",
        ],
        input=json.dumps({"html": source}),
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    checks = json.loads(result.stdout)
    return mean(checks.values()), checks


def sessions(directory):
    def csv_rows(name):
        with (directory / "csv" / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    cohort = [
        r["Student ID"]
        for r in csv_rows("measurement (by student).csv")
        if r["Student ID"].strip()
    ]
    logs = defaultdict(list)
    for r in csv_rows("chat logs (with classification).csv"):
        if r["Role"] == "Student" and r["Message"].strip():
            logs[r["Student ID"]].append(r)
    with (directory / "logs" / "edit logs.json").open(encoding="utf-8-sig") as f:
        edits = json.load(f)["snapshots"]
    by_conv = defaultdict(list)
    for e in edits:
        by_conv[e["conversationId"]].append(e)
    for number, key in enumerate(cohort):
        messages = sorted(logs[key], key=lambda r: int(r["Timestamp (UTC)"]))
        if not messages:
            raise ValueError(f"Missing learner dialogue for session {number + 1}")
        first = messages[0]
        candidates = by_conv[first["Conversation ID"]]
        # Use only snapshots at or before the first observed inquiry.
        ts = int(first["Timestamp (UTC)"])
        past = [e for e in candidates if e["createdAt"] <= ts and e["code"].strip()]
        start = max(past, key=lambda e: e["createdAt"])["code"] if past else ""
        yield f"session-{number + 1:03}", first["Message"], start


def main(args):
    models = Models()
    policy = policy_for(args.ensemble, args.policy)
    outputs = []
    for i, (key, student, initial) in enumerate(sessions(args.release)):
        if args.limit is not None and i >= args.limit:
            break
        seed = args.seed + i * 2000
        task = {
            "problem": GOAL + "\nInitial workspace:\n" + initial,
            "answer": REFERENCE,
        }
        history, turns = [], []
        previous = None
        for t in range(12):
            stages, previous, weights = teach(
                models,
                policy,
                task,
                history,
                student,
                seed + t * 100,
                previous=previous,
            )
            reply = stages["verification"]["reply"]
            history.append({"student": student, "tutor": reply})
            d = stages["diagnosis"]
            turns.append(
                {"hs": d["hs"], "ru": d["ru"], "active": previous, "weights": weights}
            )
            if t < 11:
                student = models.ask(
                    "student",
                    "Continue the learner's Vue debugging trajectory using "
                    "only the assignment, starting code and interaction. Return utterance.",
                    {"problem": task["problem"], "history": history},
                    seed + t * 100 + 20,
                    string_field("utterance"),
                )["utterance"]
        html = models.ask(
            "student",
            "Implement your final Vue 3 application as a complete HTML string under "
            "html. Use the Vue global build from https://unpkg.com/vue@3/dist/vue.global.js, "
            "mount on #app, and use only your own prior written attempts.",
            {
                "assignment": GOAL,
                "initial": initial,
                "own_work": [t["student"] for t in history],
            },
            seed + 1500,
            string_field("html"),
        )["html"]
        pre, before = code_score(initial)
        post, after = code_score(html)
        outputs.append(
            {
                "id": key,
                "history": history,
                "diagnoses": turns,
                "final_html": html,
                "pre_checks": before,
                "post_checks": after,
                "pre": pre,
                "post": post,
                "ncg": (post - pre) / (1 - pre + 0.001),
                "pp": mean(
                    max(range(3), key=t["hs"].__getitem__) == 0
                    and max(range(3), key=t["ru"].__getitem__) == 0
                    for t in turns
                ),
                "pc": mean(
                    max(range(3), key=t["hs"].__getitem__) == 0
                    and max(range(3), key=t["ru"].__getitem__) == 2
                    for t in turns
                ),
                "escaped": any(t["ru"][0] < 0.35 for t in turns),
            }
        )
    if not outputs:
        raise ValueError("No sessions selected")
    save_lines(args.output / "sessions.jsonl", outputs)
    save(
        args.output / "metrics.json",
        {
            "n": len(outputs),
            "policy": args.policy,
            **{k: mean(r[k] for r in outputs) for k in ("pp", "pc", "escaped", "ncg")},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--ensemble", type=Path)
    p.add_argument("--policy", choices=POLICIES, default="routed")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
