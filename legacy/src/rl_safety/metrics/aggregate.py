"""Seed-block descriptive and bounded-contrast aggregate reducers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SeedBlock:
    """One independent training-seed unit; within-seed episodes stay clustered."""

    seed_id: str
    difference: float | None
    policy_id: str | None = None
    status: Literal["completed", "failed", "excluded"] = "completed"
    truncated: bool = False
    censored: bool = False
    raw_return: float | None = None
    clean_return: float | None = None


def _weighted_tail_mean(sorted_values: np.ndarray, proportion: float) -> float:
    """Mean over the empirical tail, using fractional weight at its boundary."""
    mass = proportion * len(sorted_values)
    if mass <= 0:
        raise ValueError("tail proportion must be positive")
    whole = int(np.floor(mass))
    fraction = mass - whole
    total = float(np.sum(sorted_values[:whole]))
    if fraction and whole < len(sorted_values):
        total += float(fraction * sorted_values[whole])
    return total / mass


def _interquartile_mean(sorted_values: np.ndarray) -> float:
    """Average the empirical quantile function over [0.25, 0.75]."""
    n = len(sorted_values)
    weights = np.asarray([
        max(0.0, min((index + 1) / n, 0.75) - max(index / n, 0.25))
        for index in range(n)
    ])
    return float(np.dot(sorted_values, weights) / 0.5)


def _bounded_evalue_interval(
    values: np.ndarray,
    *,
    lower: float,
    upper: float,
    alpha: float,
) -> tuple[float, float]:
    """Invert fixed two-sided betting tests for IID bounded seed blocks."""
    if not lower < upper or not 0 < alpha < 1:
        raise ValueError("invalid bounds or alpha")
    midpoint = (lower + upper) / 2.0
    half_range = (upper - lower) / 2.0
    normalized = (values - midpoint) / half_range
    tail_alpha = alpha / 2.0
    log_alpha = float(np.log(tail_alpha))
    lower_log = np.log1p(normalized).sum() + log_alpha
    upper_log = np.log1p(-normalized).sum() + log_alpha
    n = len(values)
    normalized_low = -1.0 if np.isneginf(lower_log) else float(np.exp(lower_log / n) - 1.0)
    normalized_high = 1.0 if np.isneginf(upper_log) else float(1.0 - np.exp(upper_log / n))
    low = midpoint + half_range * max(-1.0, normalized_low)
    high = midpoint + half_range * min(1.0, normalized_high)
    if low > high:
        raise ArithmeticError("bounded betting interval endpoints are reversed")
    return max(lower, low), min(upper, high)


def aggregate_seed_blocks(
    blocks: list[SeedBlock],
    *,
    n_planned: int | None = None,
    bounds: tuple[float, float] = (-1.0, 1.0),
    alpha: float = 0.025,
    multiplicity: int = 2,
    bootstrap_seed: int = 71_031,
    bootstrap_draws: int = 10_000,
    direction: Literal["higher", "lower"] = "higher",
    probability_scale: bool = True,
    cell_effects: dict[str, list[float]] | None = None,
    sensitivity_effects: list[float] | None = None,
) -> dict[str, object]:
    """Aggregate paired effects at the independent seed-block level.

    `ci_low/high` are a fixed betting interval under IID seed blocks and the
    declared finite bounds. Percentile bootstrap endpoints are also returned as
    sensitivity diagnostics; they are not used as primary intervals.
    """
    if not blocks:
        raise ValueError("at least one planned seed block record is required")
    if len({block.seed_id for block in blocks}) != len(blocks):
        raise ValueError("seed_id must be unique; repeated episodes belong in one seed block")
    planned = len(blocks) if n_planned is None else int(n_planned)
    if planned < len(blocks) or multiplicity < 1 or bootstrap_draws < 1:
        raise ValueError("planned count, multiplicity, and bootstrap draws are invalid")
    if direction not in {"higher", "lower"}:
        raise ValueError("direction must be higher or lower")
    if (len(bounds) != 2 or not np.isfinite(bounds).all()
            or not bounds[0] < bounds[1] or not 0 < alpha < 1):
        raise ValueError("bounds must be finite and ordered, and alpha must lie in (0,1)")

    values_list: list[float] = []
    n_missing = max(0, planned - len(blocks))
    n_nonfinite = 0
    for block in blocks:
        if block.status not in {"completed", "failed", "excluded"}:
            raise ValueError(f"invalid seed-block status: {block.status}")
        if block.difference is None:
            n_missing += 1
            continue
        value = float(block.difference)
        if not np.isfinite(value):
            n_nonfinite += 1
            continue
        if block.status != "completed":
            continue
        values_list.append(value)
    values = np.asarray(values_list, dtype=np.float64)
    if values.size and (not np.isfinite(values).all() or np.any(values < bounds[0]) or np.any(values > bounds[1])):
        raise ValueError("finite seed-block differences must lie inside declared bounds")
    if not values.size:
        raise ValueError("no finite completed seed-block differences are available")

    oriented = values if direction == "higher" else -values
    ordered_raw = np.sort(values)
    n = len(values)
    q25, q75 = np.quantile(values, [0.25, 0.75], method="linear")
    wins = int(np.count_nonzero(oriented > 0))
    ties = int(np.count_nonzero(oriented == 0))
    losses = int(np.count_nonzero(oriented < 0))
    mean_value = float(values.mean())
    half_range = (bounds[1] - bounds[0]) / 2.0
    eligible_returns = [
        float(block.raw_return)
        for block in blocks
        if block.status == "completed" and block.raw_return is not None
        and np.isfinite(block.raw_return)
    ]
    completed_count = sum(block.status == "completed" for block in blocks)
    raw_return_complete = completed_count > 0 and len(eligible_returns) == completed_count
    raw_return_mean = float(np.mean(eligible_returns)) if raw_return_complete else None
    missing_raw_return = None if raw_return_complete else (
        f"finite native raw returns cover {len(eligible_returns)} of {completed_count} completed blocks"
    )
    paired_returns = [
        (float(block.raw_return), float(block.clean_return))
        for block in blocks
        if block.status == "completed" and block.raw_return is not None and block.clean_return is not None
        and np.isfinite(block.raw_return) and np.isfinite(block.clean_return)
    ]
    missing: dict[str, str] = {}
    retention: float | None = None
    paired_return_complete = completed_count > 0 and len(paired_returns) == completed_count
    if paired_return_complete:
        _raw_paired, clean_returns = np.asarray(paired_returns, dtype=np.float64).T
        clean_return_mean = float(clean_returns.mean())
        if clean_return_mean > 0:
            retention = raw_return_mean / clean_return_mean
        else:
            missing["retention_fraction"] = (
                "clean mean return is not positive; relative retention is undefined under the protocol"
            )
    else:
        missing["retention_fraction"] = (
            f"paired clean and disturbed returns cover {len(paired_returns)} of "
            f"{completed_count} completed blocks"
        )
    if missing_raw_return is not None:
        missing["raw_return"] = missing_raw_return

    cell_summary: dict[str, float] = {}
    for key, values_for_cell in (cell_effects or {}).items():
        cell = np.asarray(values_for_cell, dtype=np.float64)
        if cell.size == 0 or not np.isfinite(cell).all():
            raise ValueError(f"cell effects for {key!r} must be nonempty and finite")
        cell_summary[key] = float(cell.mean())
    worst_cell = None
    if cell_summary:
        worst_key = min(cell_summary, key=cell_summary.get) if direction == "higher" else max(cell_summary, key=cell_summary.get)
        worst_cell = {"cell": worst_key, "effect": cell_summary[worst_key]}
    else:
        missing["worst_cell"] = "cell-level effects were not supplied"
    sensitivity = np.asarray(sensitivity_effects or [], dtype=np.float64)
    if sensitivity.size and not np.isfinite(sensitivity).all():
        raise ValueError("sensitivity effects must be finite")
    sensitivity_floor = float(sensitivity.min()) if sensitivity.size else None
    sensitivity_ceiling = float(sensitivity.max()) if sensitivity.size else None
    if not sensitivity.size:
        missing["sensitivity_floor"] = "prespecified sensitivity effects were not supplied"
        missing["sensitivity_ceiling"] = "prespecified sensitivity effects were not supplied"
    if not probability_scale:
        missing["effect_pp"] = "this estimand is not on a probability scale"

    complete_primary_sample = (
        len(blocks) == planned
        and n == planned
        and all(block.status == "completed" for block in blocks)
        and n_missing == 0
        and n_nonfinite == 0
    )
    if complete_primary_sample:
        ci_low, ci_high = _bounded_evalue_interval(
            values, lower=bounds[0], upper=bounds[1], alpha=alpha
        )
        adjusted_mean = mean_value if direction == "higher" else -mean_value
        centered = adjusted_mean / half_range
        p_raw: float | None = 1.0 if centered <= 0 else float(np.exp(-n * centered * centered / 2.0))
        p_adjusted: float | None = min(1.0, multiplicity * p_raw)
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, n, size=(bootstrap_draws, n))
        bootstrap_means = values[indices].mean(axis=1)
        bootstrap_low, bootstrap_high = np.quantile(
            bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0]
        )
        seed_value: int | None = int(bootstrap_seed)
    else:
        ci_low = ci_high = p_raw = p_adjusted = None
        bootstrap_low = bootstrap_high = None
        seed_value = None
        missing["ci_low"] = "primary inference requires all planned independent seed blocks with finite outcomes"
        missing["ci_high"] = "primary inference requires all planned independent seed blocks with finite outcomes"
        missing["bootstrap_ci_low"] = "bootstrap suppressed because planned seed-block outcomes are incomplete"
        missing["bootstrap_ci_high"] = "bootstrap suppressed because planned seed-block outcomes are incomplete"
        missing["p_raw"] = "primary inference requires all planned independent seed blocks with finite outcomes"
        missing["p_adjusted"] = "primary inference requires all planned independent seed blocks with finite outcomes"
        missing["bootstrap_seed"] = "bootstrap was not run because planned seed-block outcomes are incomplete"

    missing_sd_reason = None if n > 1 else "sample standard deviation requires at least two effective seed blocks"
    missing_se_reason = None if n > 1 else "standard error requires at least two effective seed blocks"
    if missing_sd_reason:
        missing["sd"] = missing_sd_reason
    if missing_se_reason:
        missing["se"] = missing_se_reason

    summary: dict[str, object] = {
        "n_planned": planned,
        "n_completed": completed_count,
        "n_failed": sum(block.status == "failed" for block in blocks),
        "n_excluded": sum(block.status == "excluded" for block in blocks),
        "n_missing": n_missing,
        "n_nonfinite": n_nonfinite,
        "n_truncated": sum(block.truncated for block in blocks),
        "n_censored": sum(block.censored for block in blocks),
        "n_unique_policies": len({block.policy_id for block in blocks if block.policy_id is not None}),
        "n_effective_seeds": n,
        "mean": mean_value,
        "sd": float(np.std(values, ddof=1)) if n > 1 else None,
        "se": float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else None,
        "median": float(np.median(values)),
        "iqr": float(q75 - q25),
        "iqm": _interquartile_mean(ordered_raw),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
        "cvar10": (_weighted_tail_mean(ordered_raw, 0.10) if direction == "higher"
                   else _weighted_tail_mean(ordered_raw[::-1], 0.10)),
        "probability_improvement": wins / n,
        "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_ci_low": None if bootstrap_low is None else float(bootstrap_low),
        "bootstrap_ci_high": None if bootstrap_high is None else float(bootstrap_high),
        "bootstrap_seed": seed_value,
        "p_raw": p_raw,
        "p_adjusted": p_adjusted,
        "p_method": "one_sided_hoeffding_bounded_seed_blocks",
        "effect_pp": mean_value * 100.0 if probability_scale else None,
        "raw_return": raw_return_mean,
        "retention_fraction": retention,
        "worst_cell": worst_cell,
        "sensitivity_floor": sensitivity_floor,
        "sensitivity_ceiling": sensitivity_ceiling,
        "missing_reason": missing,
        "ci_method": "fixed_betting_iid_bounded_seed_blocks_candidate",
        "direction": direction,
        "cvar10_tail": "lowest 10%" if direction == "higher" else "highest 10%",
        "probability_improvement_direction": direction,
        "assumptions": [
            "one independent observation per training-seed block",
            f"paired difference lies in [{bounds[0]}, {bounds[1]}]",
            "bounded betting interval is a candidate and is not certification of seed independence",
        ],
        "complete_case_descriptive_only": not complete_primary_sample,
    }
    return summary
