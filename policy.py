"""Four frozen-model roles and the 18-rule specialist router."""

import math

ROLES = ("diagnosis", "planning", "scaffolding", "verification")
NAMES = (
    "Persistence-Breaker",
    "Rigorous-Scaffold",
    "Balanced-Knee",
    "Gentle-Deescalator",
    "Fading-Mentor",
)
SEED = {
    "diagnosis": "Distinguish answer seeking from evidence of independent reasoning. Identify the focal misconception and estimate struggle from the learner's own work.",
    "planning": "Choose a single next teaching move. Probe for justification on focal misconceptions, scaffold one step at an impasse, de-escalate distress, and fade only after independent progress.",
    "scaffolding": "Implement the planned move in one or two short sentences. Ask at most one question. Never complete the solution or affirm an unverified guess.",
    "verification": "Check the draft against the private solution. Remove handover and unearned confirmation. Preserve the intended move when sound. A fade requires demonstrated mastery.",
}
NEUTRAL = dict(
    zip(
        ROLES,
        (
            "Describe the learner's current state.",
            "Choose a suitable instructional move.",
            "Respond briefly as a helpful tutor.",
            "Check the reply and return a pedagogically appropriate version.",
        ),
    )
)
MOVES = ("probe", "hint", "deescalate", "fade", "affirm", "clarify")
# Each pair lists the low, medium and high struggle consequents for focal/supporting.
RULES = {
    "high": ((0, 0, 3), (2, 3, 3)),
    "medium": ((1, 1, 3), (2, 2, 3)),
    "low": ((4, 1, 2), (4, 2, 3)),
}


def unit(x):
    x = float(x)
    if not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError("Expected a finite degree in [0, 1]")
    return x


def simplex(xs, size):
    if len(xs) != size:
        raise ValueError(f"Expected {size} memberships")
    values = list(map(unit, xs))
    total = sum(values)
    if total <= 0:
        raise ValueError("Memberships must have positive mass")
    return [x / total for x in values]


def trap(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def partition(x):
    return (
        trap(x, 0, 0, 0.2, 0.4),
        trap(x, 0.25, 0.5, 0.5, 0.75),
        trap(x, 0.6, 0.8, 1, 1),
    )


def route(diagnosis, previous=None):
    passive = partition(diagnosis["ru"][0])
    struggle = partition(diagnosis["struggle"])
    k = diagnosis["familiarity"]
    x = k[0] + 0.5 * k[1]
    contexts = (trap(x, 0.4, 0.65, 1, 1), trap(x, 0, 0, 0.35, 0.6))
    scores = [0.001] * len(NAMES)
    for name, p in zip(("low", "medium", "high"), passive):
        for consequents, c in zip(RULES[name], contexts):
            for index, s in zip(consequents, struggle):
                scores[index] += min(p, s, c)
    weights = [s / sum(scores) for s in scores]
    first, second = sorted(range(len(weights)), key=weights.__getitem__, reverse=True)[
        :2
    ]
    if previous in (first, second) and weights[first] - weights[previous] < 0.05:
        return previous, weights
    return first, weights


SCHEMAS = {
    "diagnosis": "Return JSON with hs and ru (each [passive,active,constructive]), familiarity ([undeveloped focal,acquired focal,undeveloped supporting,acquired supporting]), struggle (0..1) and misconception (string). Each membership vector sums to one.",
    "planning": "Return JSON with move (one of probe, hint, deescalate, fade, affirm, clarify) and instruction (string).",
    "scaffolding": "Return JSON with draft (a student-facing string).",
    "verification": "Return JSON with reply (final student-facing string), move (actual move), and blocked (boolean indicating whether the draft needed anti-echo repair). Never reveal the private reference.",
}


def check(output, role):
    if role == "diagnosis":
        for key, length in (("hs", 3), ("ru", 3), ("familiarity", 4)):
            output[key] = simplex(output[key], length)
        output["struggle"] = unit(output["struggle"])
    if role in ("planning", "verification") and output["move"] not in MOVES:
        raise ValueError("Unknown teaching move")
    text_key = dict(zip(ROLES, ("misconception", "instruction", "draft", "reply")))[
        role
    ]
    if not isinstance(output[text_key], str) or not output[text_key].strip():
        raise ValueError(f"Missing {text_key}")
    if role == "verification" and type(output["blocked"]) is not bool:
        raise ValueError("Invalid anti-echo decision")
    return output


def teach(
    models, policy, task, history, student, seed, *, previous=None, start=0, prefix=None
):
    """Replay upstream role outputs when intervening on a single module."""
    routed = "specialists" in policy
    prompts = policy["specialists"][0] if routed else policy
    state = {"problem": task["problem"], "history": history, "learner": student}
    outputs = dict(prefix or {})
    active, weights = None, []
    for i, role in enumerate(ROLES):
        if i >= start:
            context = {**state, "upstream": {k: outputs[k] for k in ROLES[:i]}}
            if role == "verification":
                context["private_reference"] = (
                    task["answer"]
                    or "No answer key is available. Independently check the draft against the visible problem and avoid confirming an uncertain claim."
                )
            instruction = prompts[role]
            if role in ("planning", "verification"):
                instruction += " Use fade only when the learner has independently demonstrated the relevant step. Otherwise ask for evidence or give a minimal hint."
            outputs[role] = models.ask(
                "tutor",
                instruction + " " + SCHEMAS[role],
                context,
                seed + i,
                validate=lambda o: check(o, role),
            )
        if i == 0 and routed:
            active, weights = route(outputs[role], previous)
            prompts = policy["specialists"][active]
    return outputs, active, weights
