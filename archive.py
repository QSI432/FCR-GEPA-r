"""Fuzzy dominance, exact origin-anchored hypervolume and specialist extraction."""

from dataclasses import dataclass, field
from itertools import combinations
from math import exp, prod, sqrt
from statistics import mean, stdev

import numpy as np
from scipy.optimize import linear_sum_assignment

from policy import ROLES


@dataclass
class Candidate:
    prompts: dict
    observations: list = field(default_factory=list)
    credits: dict = field(
        default_factory=lambda: {role: [0.0, 0.0, 0.0] for role in ROLES}
    )
    visits: int = 0

    @property
    def j(self):
        return [mean(a) for a in zip(*self.observations)]

    @property
    def se(self):
        return [
            stdev(a) / sqrt(len(a)) if len(a) > 1 else 0.0
            for a in zip(*self.observations)
        ]


def dominance(a, b, margin=0.03):
    degrees = []
    for x, y, sx, sy in zip(a.j, b.j, a.se, b.se):
        z = (x - y - margin) / sqrt(sx * sx + sy * sy + 1e-6)
        degrees.append(1 / (1 + exp(-max(-700.0, min(700.0, z)))))
    return min(degrees)


def volume(points):
    """Slice the union of boxes along x, then integrate each y/z skyline."""
    total = 0.0
    x0 = 0.0
    for x in sorted({p[0] for p in points}):
        yz = sorted(((y, z) for px, y, z in points if px >= x), reverse=True)
        area, height = 0.0, 0.0
        for i, (y, z) in enumerate(yz):
            height = max(height, z)
            next_y = yz[i + 1][0] if i + 1 < len(yz) else 0.0
            area += (y - next_y) * height
        total += (x - x0) * area
        x0 = x
    return total


def contributions(pool):
    points = [p.j for p in pool]
    total = volume(points)
    return [
        max(0.0, total - volume(points[:i] + points[i + 1 :]))
        for i in range(len(points))
    ]


def choose(pool, rng, weighted=True):
    increments = contributions(pool)
    weights = []
    for i, p in enumerate(pool):
        strength = 1 - max((dominance(q, p) for q in pool if q is not p), default=0.0)
        weights.append(
            (strength if weighted else 1.0) * increments[i] + 0.05 / sqrt(1 + p.visits)
        )
    return rng.choices(pool, weights=weights, k=1)[0]


def admit(pool, child, *, fuzzy=True):
    def dominates(a, b):
        if fuzzy:
            return dominance(a, b) >= 0.70
        return all(x >= y for x, y in zip(a.j, b.j)) and any(
            x > y for x, y in zip(a.j, b.j)
        )

    if any(p.prompts == child.prompts or dominates(p, child) for p in pool):
        return pool
    survivors = [p for p in pool if not dominates(child, p)] + [child]
    if len(survivors) > 10:
        hv = contributions(survivors)
        survivors.pop(min(range(len(survivors)), key=hv.__getitem__))
    return survivors


def synergy(a, b):
    return sum(max(x, y) for x, y in zip(a.j, b.j)) - max(sum(a.j), sum(b.j))


def crossover_pair(pool):
    if len(pool) < 2:
        return None
    a, b = max(combinations(pool, 2), key=lambda pair: synergy(*pair))
    return (a, b) if synergy(a, b) > 0.04 else None


def shared_policies(pool):
    knee = max(pool, key=lambda p: prod(p.j))
    return [{**p.prompts, "diagnosis": knee.prompts["diagnosis"]} for p in pool]


def extract(policies, validation):
    scores = np.array([[r["metrics"]["j"] for r in runs] for runs in validation]).mean(
        axis=1
    )
    remaining = list(range(len(policies)))
    selected = []
    while remaining and len(selected) < 5:
        new = max(
            remaining,
            key=lambda i: (volume(scores[selected + [i]].tolist()), prod(scores[i])),
        )
        selected.append(new)
        remaining.remove(new)
    role_values = []
    for i in selected:
        runs = validation[i]
        high = [r for r in runs if r["metrics"]["high_struggle"]]
        role_values.append(
            [
                mean(r["metrics"]["escaped"] for r in runs),
                scores[i, 0],
                prod(scores[i]),
                mean(r["metrics"]["j"][2] for r in high) if high else 0.0,
                mean(r["metrics"]["fade"] for r in runs),
            ]
        )
    values = np.array(role_values)
    z = (values - values.mean(axis=0)) / np.maximum(values.std(axis=0), 1e-12)
    rows, cols = linear_sum_assignment(-z)
    best = max(selected, key=lambda i: prod(scores[i]))
    assigned = [best] * 5
    for i, j in zip(rows, cols):
        assigned[j] = selected[i]
    return {
        "specialists": [policies[i] for i in assigned],
        "assigned_indices": assigned,
        "selected_indices": selected,
        "validation_means": scores.tolist(),
        "role_scores": values.tolist(),
        "validation_archive_hv": volume(scores.tolist()),
    }
