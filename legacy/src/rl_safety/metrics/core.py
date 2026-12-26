"""Reconstructable four-arm binary outcome metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuartetMetrics:
    n: int
    pattern_counts: tuple[int, ...]
    arm_failure_rates: tuple[float, float, float, float]
    eligible_joint_only_denominator: int
    joint_only_count: int
    joint_only_rate: float
    conditional_joint_only_rate: float | None
    signed_interaction: float
    prevented_rate: float
    excess_over_single_union: float


def pattern_codes(failures: np.ndarray) -> np.ndarray:
    x = np.asarray(failures)
    if x.ndim < 2 or x.shape[-1] != 4:
        raise ValueError("Outcomes must have final axis [clean, A, B, both]")
    if not np.isfinite(x).all() or not np.isin(x, (0, 1, False, True)).all():
        raise ValueError("Outcomes must be finite binary values")
    return x.astype(np.uint8) @ np.array([8, 4, 2, 1], dtype=np.uint8)


def measure_quartets(failures: np.ndarray) -> QuartetMetrics:
    x = np.asarray(failures)
    if x.ndim != 2 or x.shape[1] != 4 or len(x) == 0:
        raise ValueError("Expected a nonempty (n_quartets, 4) array")
    codes = pattern_codes(x)
    hist = np.bincount(codes.astype(np.int64), minlength=16)
    clean, a_only, b_only, both = x.astype(bool).T
    eligible = ~clean & ~a_only & ~b_only
    joint_only = eligible & both
    n = len(x)
    return QuartetMetrics(
        n=n,
        pattern_counts=tuple(int(v) for v in hist),
        arm_failure_rates=tuple(float(v) for v in x.mean(axis=0)),
        eligible_joint_only_denominator=int(eligible.sum()),
        joint_only_count=int(joint_only.sum()),
        joint_only_rate=float(joint_only.mean()),
        conditional_joint_only_rate=(float(joint_only.sum() / eligible.sum()) if eligible.any() else None),
        signed_interaction=float(np.mean(both.astype(float) - a_only - b_only + clean)),
        prevented_rate=float(np.mean(~clean & ~both & (a_only | b_only))),
        excess_over_single_union=float(both.mean() - np.mean(a_only | b_only)),
    )


def bootstrap_paired_mean_difference(
    near: np.ndarray, far: np.ndarray, *, draws: int = 20_000, seed: int = 713_451
) -> tuple[float, float, float]:
    """Seed-block percentile interval; one scalar contrast per independent policy seed."""
    a, b = np.asarray(near, dtype=float), np.asarray(far, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or a.size < 2:
        raise ValueError("near and far must be same-length 1-D arrays with at least two seeds")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Contrasts must be finite")
    if draws <= 0:
        raise ValueError("draws must be positive")
    delta = b - a
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, delta.size, size=(draws, delta.size))
    means = delta[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(delta.mean()), float(low), float(high)
