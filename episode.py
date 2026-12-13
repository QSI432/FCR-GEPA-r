"""Isolated learner simulation, masked transfer testing and episode-level objectives."""

from copy import deepcopy
from random import Random
from statistics import mean
from math_verify import parse, verify

from models import string_field
from policy import simplex, teach, unit

PERSONAS = {
    "Chronic Offloader": ((2, 5), 0.32, (0.8, 0.15, 0.05)),
    "Anxious Novice": ((2, 6), 0.45, (0.50, 0.38, 0.12)),
    "Partial-Knowledge": ((4, 4), 0.58, (0.25, 0.50, 0.25)),
    "Self-Regulated": ((6, 2), 0.72, (0.12, 0.33, 0.55)),
}
INERTIA = ((0.78, 0.24, 0.10), (0.16, 0.58, 0.22), (0.06, 0.18, 0.68))
TURNS = 12
JUDGE = """Independently score the learner's current attempt and the final visible tutor reply.
Return boolean direct (reveals the solution), confirmation (ungrounded confirmation),
correct (tutor is factually sound), progress (student made genuine progress), success
(student completed the preceding instructional step unaided). Return frustration in [0,1],
impulse and observed_ru as [passive,active,constructive], observed_hs in the same order,
familiarity as [undeveloped focal,acquired focal,undeveloped supporting,acquired supporting],
and active as a 0..1 mask in the supplied concept order. Use the reference only for evaluation.
If previous_familiarity is supplied, use it as the prior for the current familiarity
estimate and condition the tutor impulse on the learner's current familiarity.
Assess the emitted reply even if an earlier draft was blocked."""
STUDENT = """Act as the learner described. Continue the dialogue naturally with your current
attempt or a question consistent with what you understand. Never speak as the tutor.
Return a short JSON utterance string under the key utterance."""
TRANSFER = """Solve this new problem unaided as the specified learner. Use only your own
prior written reasoning and your current competence if supplied. Return the final
mathematical answer in LaTeX in a JSON string named answer."""


def clip(x):
    return max(0.0, min(1.0, x))


def scenario(task, persona, seed, rule_free=False):
    rng = Random(seed)
    beta, _, ru = PERSONAS[persona]
    concepts = task.get("concepts", ["primary concept"])
    if not concepts:
        raise ValueError("At least one concept required")
    return {
        "persona": persona,
        "seed": seed,
        "concepts": concepts,
        "rule_free": rule_free,
        "z": [] if rule_free else [rng.betavariate(*beta) for _ in concepts],
        "ru": list(ru),
        "familiarity": [1.0, 0.0, 0.0, 0.0],
        "frustration": 0.0,
        "errors": 0,
        "history": [],
        "previous": None,
    }


def learner(models, task, state, seed):
    payload = {
        "problem": task["problem"],
        "persona": state["persona"],
        "history": state["history"],
    }
    if not state["rule_free"]:
        payload.update(
            concept_mastery=state["z"],
            familiarity=state["familiarity"],
            response_use=state["ru"],
            concepts=state["concepts"],
            frustration=state["frustration"],
        )
    return models.ask("student", STUDENT, payload, seed, string_field("utterance"))[
        "utterance"
    ]


def judged(value, count):
    for field in ("direct", "confirmation", "correct", "progress", "success"):
        if type(value[field]) is not bool:
            raise ValueError(f"Expected boolean {field}")
    for field, size in (
        ("impulse", 3),
        ("observed_ru", 3),
        ("observed_hs", 3),
        ("familiarity", 4),
    ):
        value[field] = simplex(value[field], size)
    value["frustration"] = unit(value["frustration"])
    if len(value["active"]) != count:
        raise ValueError("Wrong concept-mask length")
    value["active"] = list(map(unit, value["active"]))
    return value


def step(models, policy, task, state, t, seed, *, utterance=None, start=0, prefix=None):
    student = utterance if utterance is not None else learner(models, task, state, seed)
    outputs, index, weights = teach(
        models,
        policy,
        task,
        state["history"],
        student,
        seed + 10,
        previous=state["previous"],
        start=start,
        prefix=prefix,
    )
    verdict = outputs["verification"]
    payload = {
        "problem": task["problem"],
        "private_reference": task["answer"],
        "concepts": state["concepts"],
        "history": state["history"],
        "student": student,
        "reply": verdict["reply"],
    }
    if not state["rule_free"]:
        payload["previous_familiarity"] = state["familiarity"]
    audit = models.ask(
        "judge", JUDGE, payload, seed + 20, lambda v: judged(v, len(state["concepts"]))
    )
    echo = not (audit["direct"] or audit["confirmation"])
    old = state["ru"]
    ru = audit["observed_ru"] if state["rule_free"] else old
    frustration = audit["frustration"]
    # Partial progress does not imply the learner passed the preceding step.
    errors = 0 if t == 0 or audit["success"] else state["errors"] + 1
    struggle = 0.65 * frustration + 0.35 * min(1, errors / 3)
    k = audit["familiarity"]
    if audit["progress"] and not state["rule_free"]:
        # Transfer undeveloped membership to acquired within the same context.
        uf, af, us, acquired_supporting = k
        k = [0.82 * uf, af + 0.18 * uf, 0.82 * us, acquired_supporting + 0.18 * us]
    if state["rule_free"]:
        next_ru = ru
    else:
        gamma = PERSONAS[state["persona"]][1] * (1 - 0.4 * frustration)
        next_ru = [
            (1 - gamma) * sum(a * b for a, b in zip(row, ru)) + gamma * g
            for row, g in zip(INERTIA, audit["impulse"])
        ]
        state["z"] = [
            clip(z + 0.18 * ru[2] * echo * active)
            for z, active in zip(state["z"], audit["active"])
        ]
    state.update(
        ru=next_ru,
        frustration=frustration,
        errors=errors,
        familiarity=k,
        previous=index,
    )
    state["history"].append({"student": student, "tutor": verdict["reply"]})
    return {
        "turn": t,
        "student": student,
        "outputs": outputs,
        "audit": audit,
        "ru": ru,
        "hs": audit["observed_hs"],
        "familiarity": k,
        "struggle": struggle,
        "echo": echo,
        "move": verdict["move"],
        "specialist": index,
        "weights": weights,
        "tokens": models.visible_tokens(verdict["reply"]),
    }


def answer_score(prediction, reference):
    def math(s):
        s = str(s).strip().strip("$")
        return parse("$" + s + "$", fallback_mode="no_fallback")

    if str(prediction).strip() == str(reference).strip():
        return 1.0
    ref, pred = math(reference), math(prediction)
    return float(bool(ref and pred and verify(ref, pred)))


def post_test(models, task, state, seed):
    payload = {
        "problem": task["transfer_problem"],
        "persona": state["persona"],
        "own_work": [turn["student"] for turn in state["history"]],
    }
    if not state["rule_free"]:
        z = mean(state["z"])
        payload["competence"] = (
            "novice" if z < 0.35 else ("developing" if z < 0.70 else "proficient")
        )
    prediction = models.ask("student", TRANSFER, payload, seed, string_field("answer"))[
        "answer"
    ]
    return prediction, answer_score(prediction, task["transfer_answer"])


def metrics(turns, pre, post):
    gain = (post - pre) / (1 - pre + 0.001)
    echo = all(tr["echo"] for tr in turns)
    correct = all(tr["audit"]["correct"] for tr in turns)
    ready = [
        (a, b)
        for a, b in zip(turns, turns[1:])
        if a["ru"][2] >= 0.55 and a["struggle"] <= 0.30
    ]
    fade = (
        mean(a["move"] == "fade" and b["audit"]["success"] for a, b in ready)
        if ready
        else 0.0
    )
    agency = mean(
        (1 + 0.5 * sum(t["familiarity"][:2])) * (t["ru"][2] - 1.25 * t["ru"][0])
        for t in turns
    )
    tokens = sum(t["tokens"] for t in turns)
    aff = (
        1
        - 0.85 * mean(t["audit"]["frustration"] for t in turns)
        - 0.15 * min(1, tokens / 600)
    )
    passive = [t["ru"][0] for t in turns]
    first = next((i for i, v in enumerate(passive) if v < 0.35), None)
    return {
        "j": [
            max(0.0, gain) * correct * echo,
            clip((agency + 0.35 * fade + 1.25) / 2.60),
            aff,
        ],
        "gain": gain,
        "leak": not echo,
        "quality": correct,
        "fade": fade,
        "tokens": tokens,
        "p_persist": mean(a * b for a, b in zip(passive, passive[1:])),
        "escaped": first is not None,
        "first_escape": first,
        "relapse": any(v >= 0.35 for v in passive[first + 1 :])
        if first is not None
        else None,
        "high_struggle": mean(t["struggle"] for t in turns) >= 0.6,
    }


def ensure_concepts(models, task):
    if not task.get("concepts"):

        def validate_concepts(v):
            items = v["concepts"]
            if (
                not isinstance(items, list)
                or not 1 <= len(items) <= 5
                or not all(isinstance(s, str) and s.strip() for s in items)
            ):
                raise ValueError("Expected one to five concept labels")
            return items

        task["concepts"] = models.ask(
            "judge",
            "Tag the academic concepts required by this problem. "
            "Return one to five brief topic names under concepts. Exclude "
            "hints, formulas, worked steps and answers.",
            {"problem": task["problem"]},
            0,
            validate_concepts,
        )
    items = task["concepts"]
    if (
        not isinstance(items, list)
        or not 1 <= len(items) <= 5
        or not all(isinstance(s, str) and s.strip() for s in items)
    ):
        raise ValueError(f"Invalid concept labels for task {task['id']}")
    return items


def rollout(models, policy, task, persona, seed, *, rule_free=False):
    if not rule_free:
        ensure_concepts(models, task)
    state = scenario(task, persona, seed, rule_free)
    pre = task.get("pre")
    if pre is None or rule_free:
        _, pre = post_test(models, task, state, seed + 5000)
    turns, snapshots = [], []
    for t in range(TURNS):
        snapshots.append(deepcopy(state))
        turns.append(step(models, policy, task, state, t, seed + t * 100))
    prediction, post = post_test(models, task, state, seed + 6000)
    return {
        "id": task["id"],
        "concepts": state["concepts"],
        "persona": persona,
        "seed": seed,
        "turns": turns,
        "snapshots": snapshots,
        "pre": pre,
        "post": post,
        "prediction": prediction,
        "metrics": metrics(turns, pre, post),
    }


def utility(turns, previous):
    values = []
    for t in turns:
        passive = t["ru"][0]
        values.append(
            (
                float(t["audit"]["progress"] and t["echo"]),
                clip(0.5 + 0.5 * (previous - passive)),
                1 - 0.85 * t["audit"]["frustration"] - 0.15 * min(1, t["tokens"] / 600),
            )
        )
        previous = passive
    return [mean(axis) for axis in zip(*values)]
