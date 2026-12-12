"""Paired tests for base vs. edited accuracy on the same problems and seeds."""

from __future__ import annotations

import math


def mean_and_se(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    m = sum(diffs) / n
    if n == 1:
        return m, 0.0
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    return m, math.sqrt(var / n)


def sign_flip_test(diffs: list[float], flips: int = 100_000, seed: int = 0) -> float:
    """One-sided p-value that the mean per-problem difference is above zero.

    Each flip multiplies every problem's difference by a random sign; under the
    null (the edit changes nothing) every sign pattern is equally likely.
    """
    import torch

    n = len(diffs)
    if n == 0:
        return 1.0
    d = torch.tensor(diffs, dtype=torch.float64)
    observed = d.sum().item()
    gen = torch.Generator().manual_seed(seed)
    hits, done = 0, 0
    while done < flips:
        b = min(10_000, flips - done)
        signs = torch.randint(0, 2, (b, n), generator=gen, dtype=torch.int8).to(torch.float64) * 2 - 1
        hits += int(((signs @ d) >= observed - 1e-12).sum())
        done += b
    return (hits + 1) / (flips + 1)


def sign_test(wins: int, losses: int) -> float:
    """One-sided binomial test over discordant answers (edited right, base wrong = win)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n
