"""Lossless trace reductions for outcome and controller-behavior diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from rl_safety.recovery.core import scaled_state_deviation


def episode_trace_metrics(
    states: np.ndarray,
    reference_states: np.ndarray,
    deviation_scale: np.ndarray,
    margins: np.ndarray,
    rewards: np.ndarray,
    raw_actions: np.ndarray,
    applied_actions: np.ndarray,
    *,
    dt_s: float,
    terminated: bool,
    truncated: bool,
    native_rewards: np.ndarray | None = None,
    failure_reason: str | None = None,
    angular_indices: tuple[int, ...] = (),
    action_low: np.ndarray | None = None,
    action_high: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute reproducible within-track summaries from unrounded step traces."""
    x = np.asarray(states, dtype=np.float64)
    margin = np.asarray(margins, dtype=np.float64)
    reward = np.asarray(rewards, dtype=np.float64)
    raw = np.asarray(raw_actions, dtype=np.float64)
    applied = np.asarray(applied_actions, dtype=np.float64)
    n = len(reward)
    if n < 1 or x.ndim != 2 or x.shape[0] != n or margin.shape != (n,):
        raise ValueError("states, margins, and rewards must share a nonempty time axis")
    if raw.shape[0] != n or applied.shape[0] != n or dt_s <= 0:
        raise ValueError("action traces must align with rewards and dt_s must be positive")
    if not (np.isfinite(x).all() and np.isfinite(reward).all() and np.isfinite(raw).all() and np.isfinite(applied).all()):
        raise ValueError("trace contains nonfinite values; quarantine before summarization")
    if not np.isfinite(margin).all():
        raise ValueError("nonfinite preterminal margins require invalid-physics quarantine")
    deviation = scaled_state_deviation(x, reference_states, deviation_scale,
                                       angular_indices=angular_indices)
    delta = np.diff(raw.reshape(n, -1), axis=0)
    switches = np.any(np.abs(delta) > 1e-8, axis=1) if len(delta) else np.zeros(0, dtype=bool)
    if raw.reshape(n, -1).shape != applied.reshape(n, -1).shape:
        raise ValueError("requested and applied actions must share shape")
    discrepancy = raw.reshape(n, -1) - applied.reshape(n, -1)
    if (action_low is None) != (action_high is None):
        raise ValueError("both action_low and action_high are required to report saturation")
    if action_low is not None:
        low = np.broadcast_to(np.asarray(action_low, dtype=np.float64).reshape(1, -1), applied.reshape(n, -1).shape)
        high = np.broadcast_to(np.asarray(action_high, dtype=np.float64).reshape(1, -1), applied.reshape(n, -1).shape)
        if np.any(high <= low):
            raise ValueError("action bounds must satisfy high > low")
        at_bound = np.isclose(applied.reshape(n, -1), low, atol=1e-6) | np.isclose(applied.reshape(n, -1), high, atol=1e-6)
        saturation_count: int | None = int(at_bound.sum())
    else:
        saturation_count = None
    native = reward if native_rewards is None else np.asarray(native_rewards, dtype=np.float64)
    if native.shape != (n,) or not np.isfinite(native).all():
        raise ValueError("native_rewards must be a finite vector matching rewards")
    first_violation = np.flatnonzero(margin < 0)
    return {
        "length": n,
        "valid_steps": n,
        "first_violation_step": int(first_violation[0]) + 1 if len(first_violation) else None,
        "end_type": "terminated" if terminated else "truncated" if truncated else "incomplete",
        "timeout": bool(truncated),
        "cumulative_return": float(reward.sum()),
        "discounted_return": float(np.dot(reward, 0.99 ** np.arange(n))),
        "native_return": float(native.sum()),
        "min_margin": float(np.min(margin)),
        "deviation_auc": float(np.trapezoid(deviation, dx=dt_s)) if n > 1 else 0.0,
        "peak_deviation": float(np.max(deviation)),
        "time_to_peak_s": float(np.argmax(deviation) * dt_s),
        "squared_action_integral": float(np.square(applied.reshape(n, -1)).sum() * dt_s),
        "action_switches": int(switches.sum()),
        "action_saturation_count": saturation_count,
        "command_discrepancy_l1": float(np.abs(discrepancy).sum()),
        "failure_reason": failure_reason,
    }
