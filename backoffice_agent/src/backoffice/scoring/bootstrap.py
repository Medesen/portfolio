"""Percentile bootstrap intervals, in plain Python.

A bootstrap interval answers "how much would this number wobble if the task
set had been drawn differently?". The method: resample the per-episode
values we already have, with replacement, many times; compute the statistic
on each resample; read the interval off the spread of those resampled
statistics. No distributional assumption, which matters because success
flags are 0/1 and nothing here is normal.

Adapted from the portfolio's two existing implementations
(recsys_two_stage's full_catalogue.py and rag_pipeline's ablation_eval.py),
copied rather than imported because these are separate projects. One
deliberate change: those lean on numpy, which this project does not
otherwise depend on, and 150 episodes by 10,000 resamples is comfortably
inside plain-Python territory, so the dependency is not worth buying.

Deterministic: every function takes a seed, and the same seed reproduces
the same interval exactly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from backoffice.config import SEED

N_BOOT_DEFAULT = 10_000


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """The q-quantile of an already-sorted list, linearly interpolated.

    Matches numpy's default convention, so intervals here read the same way
    as the siblings' do.
    """
    if not sorted_values:
        raise ValueError("cannot take a quantile of nothing")
    position = q * (len(sorted_values) - 1)
    below = math.floor(position)
    above = math.ceil(position)
    if below == above:
        return sorted_values[below]
    weight = position - below
    return sorted_values[below] * (1 - weight) + sorted_values[above] * weight


def bootstrap_mean(
    values: Sequence[float],
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap over episodes. Returns (mean, low, high)."""
    values = [float(value) for value in values]
    if not values:
        raise ValueError("bootstrap_mean needs at least one value")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    return (
        math.fsum(values) / n,
        _quantile(means, alpha / 2),
        _quantile(means, 1 - alpha / 2),
    )


def bootstrap_ratio(
    numerators: Sequence[float],
    denominators: Sequence[float],
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Interval for sum(numerators) / sum(denominators), resampling episodes.

    Built for tool-call validity: the honest rate is pooled over calls, not
    a mean of per-episode rates, because an episode with two calls must not
    weigh as much as one with twelve. Resampling whole episodes and
    re-pooling keeps that weighting while still measuring episode-to-episode
    wobble. Returns (ratio, low, high).
    """
    pairs = [
        (float(numerator), float(denominator))
        for numerator, denominator in zip(numerators, denominators, strict=True)
    ]
    total = math.fsum(denominator for _, denominator in pairs)
    if not pairs or total <= 0:
        raise ValueError("bootstrap_ratio needs at least one episode with a nonzero denominator")
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=len(pairs))
        denominator = math.fsum(d for _, d in sample)
        # A resample made entirely of zero-call episodes says nothing about
        # the ratio; drop it rather than divide by zero.
        if denominator > 0:
            ratios.append(math.fsum(n for n, _ in sample) / denominator)
    ratios.sort()
    value = math.fsum(numerator for numerator, _ in pairs) / total
    return value, _quantile(ratios, alpha / 2), _quantile(ratios, 1 - alpha / 2)


def paired_bootstrap_diff(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Interval for the mean per-episode difference a - b, pairing preserved.

    For comparing two systems on the same tasks. Resampling the shared
    episode indices keeps each task's two scores together, which a
    comparison of two separate intervals throws away: correlated scores
    cancel in the difference, so the paired interval can exclude zero while
    the marginal ones overlap, and vice versa. An interval containing zero
    means the experiment does not resolve a winner. Returns
    (mean_difference, low, high).
    """
    differences = [float(a) - float(b) for a, b in zip(values_a, values_b, strict=True)]
    return bootstrap_mean(differences, n_boot=n_boot, seed=seed, alpha=alpha)
