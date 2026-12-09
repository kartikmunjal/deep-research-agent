"""Paired bootstrap intervals and Holm multiple-comparison correction."""

from __future__ import annotations

import random
from typing import Iterable


def paired_bootstrap_ci(
    treatment: list[float],
    control: list[float],
    *,
    samples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    if len(treatment) != len(control) or not treatment:
        raise ValueError("Paired samples must be non-empty and equal length")
    differences = [a - b for a, b in zip(treatment, control)]
    rng = random.Random(seed)
    boot = []
    for _ in range(samples):
        boot.append(sum(rng.choice(differences) for _ in differences) / len(differences))
    boot.sort()
    lower = boot[int((alpha / 2) * samples)]
    upper = boot[min(int((1 - alpha / 2) * samples), samples - 1)]
    return sum(differences) / len(differences), lower, upper


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = list(p_values)
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * values[index]))
        adjusted[index] = running
    return adjusted
