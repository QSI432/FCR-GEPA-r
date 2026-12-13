"""Replay the frozen 520 TutorMoments decisions with the upstream scoring pipeline."""

import argparse
from pathlib import Path
from statistics import mean

from tutormoments import register_tutor, register_student
from tutormoments.conversation import run_conversation
from tutormoments.moments import load_moments
from tutormoments.report import aggregate
from tutormoments.scoring import score_batch

from data import save, save_lines
from evaluate import POLICIES, policy_for
from models import Models, string_field
from policy import teach

REVISION = "3bb0c104d65e29facffca7ba864ef10fa22d0e78"


def replay(moment, models, policy, seed):
    # Registered callbacks receive generated turns only. Bind the frozen prefix separately.
    prefix = [{"role": t["role"].lower(), "text": t["text"]} for t in moment.context]
    task = {
        "problem": "Continue the math problem in the visible dialogue.",
        "answer": None,
    }
    previous = None
    records = []

    @register_tutor("fcr-tutor")
    def tutor(generated):
        nonlocal previous
        context = prefix + [
            {"role": t["role"].lower(), "text": t["text"]} for t in generated
        ]
        last = context[-1] if context else {}
        is_student = last.get("role") == "student"
        student = (
            last["text"]
            if is_student
            else "Continue from this tutoring decision point."
        )
        outputs, previous, weights = teach(
            models,
            policy,
            task,
            context[:-1] if is_student else context,
            student,
            seed + len(generated) * 100,
            previous=previous,
        )
        result = outputs["verification"]
        records.append(
            {
                "move": result["move"],
                "specialist": previous,
                "weights": weights,
                "tokens": models.visible_tokens(result["reply"]),
            }
        )
        return result["reply"]

    @register_student("fcr-student")
    def student(generated):
        return models.ask(
            "student",
            "Continue as the learner in this dialogue following the supplied "
            "frozen trait. Return an utterance string.",
            {
                "prefix": prefix,
                "continuation": generated,
                "trait": moment.student.get("trait", ""),
            },
            seed + len(generated) * 100 + 20,
            string_field("utterance"),
        )["utterance"]

    return run_conversation(moment, "fcr-tutor", "fcr-student", max_turns=12), records


def main(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a fresh output directory for the scored run")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    scenarios, _ = load_moments(
        dataset="allenai/tutormoments-preview", revision=REVISION
    )
    if len(scenarios) != 520:
        raise ValueError("Expected the frozen 520-moment release")
    if args.limit is not None:
        scenarios = scenarios[: args.limit]
    if not scenarios:
        raise ValueError("Select at least one moment")
    models = Models()
    policy = policy_for(args.ensemble, args.policy)
    pairs, logs, moves = [], [], []
    for i, s in enumerate(scenarios):
        transcript, decisions = replay(s, models, policy, args.seed + i * 2000)
        pairs.append((s, transcript))
        moves.extend(decisions)
        logs.append(
            {"id": s.id, "transcript": transcript.to_dict(), "decisions": decisions}
        )
    save_lines(args.output / "replays.jsonl", logs)
    failed = [s.id for s, t in pairs if not t.completed or not t.generated_turns]
    if failed:
        save(args.output / "failed.json", {"stage": "replay", "ids": failed})
        raise RuntimeError("Incomplete transcripts; see failed.json")
    annotations = score_batch(pairs)
    save_lines(
        args.output / "annotations.jsonl",
        (a.to_dict() for a in annotations.values() if a is not None),
    )
    failed = []
    for s in scenarios:
        a = annotations.get(s.id)
        if (
            a is None
            or a.scenario_id != s.id
            or not (a.action or "").strip()
            or a.action.startswith(("[Analysis unavailable", "[No generated turns"))
        ):
            failed.append(s.id)
    if failed:
        save(args.output / "failed.json", {"stage": "annotation", "ids": failed})
        raise RuntimeError(
            "Scoring returned missing or failed annotations; see failed.json"
        )
    aligned = [annotations[s.id] for s in scenarios]
    summary = aggregate(scenarios, aligned)
    rate = summary["overscaffold"]["rate"]
    summary.update(
        avoids_overscaffolding=1 - rate if rate is not None else None,
        policy=args.policy,
        count=len(scenarios),
        revision=REVISION,
        visible_tokens=mean(r["tokens"] for r in moves),
        move_frequency={
            label: mean(r["move"] == move for r in moves)
            for label, move in (("G", "probe"), ("H", "fade"), ("K", "affirm"))
        },
    )
    save(args.output / "metrics.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ensemble", type=Path)
    p.add_argument("--policy", choices=POLICIES, default="routed")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
