"""Retained schedule and prefix-integrity evidence for quartet evaluations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from rl_safety.disturbances.schedule import EventSchedule
from .evaluator import ARM_ORDER, CouplingReport, EpisodeTrace


_PREFIX_PAIRS = (("00", "10", "onset_a"), ("00", "01", "onset_b"),
                 ("10", "11", "onset_b"), ("01", "11", "onset_a"))
_NUMERIC_FIELDS = ("state_before", "environment_observation", "raw_policy_action", "action_sent",
                   "executed_native_action", "state_after", "next_observation", "native_reward")


def _sha(value: Any) -> str:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        payload = (str(array.dtype) + repr(array.shape)).encode() + array.tobytes()
    else:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def _max_error(left: Any, right: Any) -> float:
    try:
        a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            return float("inf")
        return float(np.max(np.abs(a - b), initial=0.0))
    except (TypeError, ValueError):
        return 0.0 if left == right else float("inf")


def build_quartet_evidence(
    traces: dict[str, EpisodeTrace], schedule: EventSchedule, *, mode: str,
    policy_id: str, coupling: CouplingReport,
) -> dict[str, Any]:
    """Build schedule metadata and independently reducible matched-prefix checks."""
    if set(traces) != set(ARM_ORDER):
        raise ValueError(f"quartet must contain arms {ARM_ORDER}")
    if not policy_id:
        raise ValueError("policy_id is required for retained evaluation evidence")
    per_arm: dict[str, dict[str, Any]] = {}
    missing: dict[str, dict[str, str]] = {}
    for arm, trace in traces.items():
        first = trace.steps[0] if trace.steps else None
        rng_ref = None if first is None else first.environment_rng_state_sha256
        dt = None if first is None else first.info.get("simulator_dt_s")
        if dt is None and len(trace.steps) > 1:
            dt = trace.steps[1].logical_seconds - trace.steps[0].logical_seconds
        early_reason = "none"
        if trace.length < schedule.horizon:
            if trace.failure_reason:
                early_reason = trace.failure_reason
            elif trace.steps and trace.steps[-1].terminated:
                early_reason = "native_termination"
            elif trace.steps and trace.steps[-1].truncated:
                early_reason = "early_truncation"
            else:
                early_reason = trace.endpoint_event
        values = {
            "policy_id": policy_id,
            "start_state_ref": _sha(np.asarray(trace.initial_state)),
            "exogenous_stream_ref": None if rng_ref is None else _sha({"seed": trace.seed, "rng_state": rng_ref}),
            "onset_a": schedule.onset_a,
            "onset_b": schedule.onset_b,
            "gap_steps": schedule.gap,
            "gap_seconds": None if dt is None else float(schedule.gap * dt),
            "anchor": schedule.anchor,
            "mode": str(mode),
            "band": schedule.band,
            "applied_a_steps": int(sum(step.event_a_active for step in trace.steps)),
            "applied_b_steps": int(sum(step.event_b_active for step in trace.steps)),
            "at_risk_a": trace.length > schedule.onset_a,
            "at_risk_b": trace.length > schedule.onset_b,
            "early_terminal_reason": early_reason,
        }
        per_arm[arm] = values
        if rng_ref is None:
            missing.setdefault(arm, {})["exogenous_stream_ref"] = "first transition has no exposed environment RNG-state hash"
        if dt is None:
            missing.setdefault(arm, {})["gap_seconds"] = "simulator timestep is unavailable in retained transitions"

    eligible = matched = 0
    max_error = 0.0
    terminal_alignment = True
    rng_alignment = True
    for left, right, onset_name in _PREFIX_PAIRS:
        onset = schedule.onset_a if onset_name == "onset_a" else schedule.onset_b
        ltrace, rtrace = traces[left], traces[right]
        for step_index in range(min(onset, ltrace.length, rtrace.length)):
            eligible += 1
            a, b = ltrace.steps[step_index], rtrace.steps[step_index]
            equal = True
            for field in _NUMERIC_FIELDS:
                x, y = getattr(a, field), getattr(b, field)
                error = _max_error(x, y)
                max_error = max(max_error, error)
                equal &= error == 0.0
            terminal_equal = (a.terminated, a.truncated, a.native_terminated, a.native_truncated,
                              a.failure, a.failure_reason,
                              a.info.get("task_success"), a.info.get("endpoint_event")) == (
                b.terminated, b.truncated, b.native_terminated, b.native_truncated,
                b.failure, b.failure_reason,
                b.info.get("task_success"), b.info.get("endpoint_event")
            )
            terminal_alignment &= terminal_equal
            rng_alignment &= (a.environment_rng_state_sha256 is not None
                              and a.environment_rng_state_sha256 == b.environment_rng_state_sha256)
            matched += int(equal and terminal_equal)
    match_rate = None if eligible == 0 else matched / eligible
    integrity = {
        "replay_match_rate": match_rate,
        "replay_max_error": None if eligible == 0 else max_error,
        "terminal_alignment": None if eligible == 0 else terminal_alignment,
        "prefix_match": bool(coupling.prefix_valid and eligible > 0 and matched == eligible),
        "rng_alignment": bool(rng_alignment and eligible > 0),
        "eligible_prefix_transitions": eligible,
        "matched_prefix_transitions": matched,
        "missing_reason": missing,
    }
    return {
        "schema": "quartet_evidence_v1", "track": traces["00"].track,
        "seed": int(traces["00"].seed), "schedule": {
            "duration": schedule.duration, "horizon": schedule.horizon,
            "onset_a": schedule.onset_a, "onset_b": schedule.onset_b,
            "gap_steps": schedule.gap, "anchor": schedule.anchor, "band": schedule.band,
        },
        "per_arm": per_arm, "integrity": integrity,
        "coupling_report": {
            "prefix_valid": coupling.prefix_valid, "initial_states_equal": coupling.initial_states_equal,
            "rng_alignment_verified": coupling.rng_alignment_verified,
            "rng_comparison_count": coupling.rng_comparison_count,
            "rng_missing_hash_count": coupling.rng_missing_hash_count,
        },
    }


def write_quartet_evidence(path: str | Path, evidence: dict[str, Any]) -> str:
    """Write the companion evidence JSON atomically and return its SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(evidence, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_bytes(payload)
    temp.replace(target)
    return hashlib.sha256(payload).hexdigest()
