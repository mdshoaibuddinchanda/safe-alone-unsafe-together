"""Schema-checked serialization of native evaluation traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa

from rl_safety.counterfactual.evaluator import EpisodeTrace
from .parquet import write_parquet_atomic

_FLOAT_VECTOR = pa.list_(pa.float64())
_STRING_MAP = pa.map_(pa.string(), pa.string())
_FLOAT_MAP = pa.map_(pa.string(), pa.float64())

TRAJECTORY_SCHEMA = pa.schema([
    ("job_id", pa.string()),
    ("track", pa.string()),
    ("algorithm", pa.string()),
    ("seed", pa.int64()),
    ("arm", pa.string()),
    ("episode_key", pa.string()),
    ("t", pa.int32()),
    ("logical_seconds", pa.float64()),
    ("obs_true", _FLOAT_VECTOR),
    ("obs_seen", _FLOAT_VECTOR),
    ("underlying_state", _FLOAT_VECTOR),
    ("state_after", _FLOAT_VECTOR),
    ("action_raw", _FLOAT_VECTOR),
    ("action_command", _FLOAT_VECTOR),
    ("action_applied", _FLOAT_VECTOR),
    ("action_clipped", pa.bool_()),
    ("action_age", pa.int32()),
    ("obs_age", pa.int32()),
    ("fault_mask", pa.uint8()),
    ("random_draw_ref", pa.string()),
    ("reward_raw", pa.float64()),
    ("reward_components", _FLOAT_MAP),
    ("cost_components", _FLOAT_MAP),
    ("next_obs", _FLOAT_VECTOR),
    ("state_margin", pa.float64()),
    ("success", pa.bool_()),
    ("failure", pa.bool_()),
    ("event_a_active", pa.bool_()),
    ("event_b_active", pa.bool_()),
    ("terminated", pa.bool_()),
    ("truncated", pa.bool_()),
    ("failure_reason", pa.string()),
    ("policy_logits_or_mean", _FLOAT_VECTOR),
    ("value_or_q", _FLOAT_VECTOR),
    ("missing_reason", _STRING_MAP),
])


def _vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    if np.isscalar(value):
        return [float(value)]
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError("trajectory vectors must be finite")
    return array.tolist()


def _component_map(value: Any, field: str, missing: dict[str, str]) -> dict[str, float] | None:
    if value is None:
        missing.setdefault(field, "collector did not expose a decomposed component series")
        return None
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be a mapping of component names to finite numeric values")
    result = {str(key): float(item) for key, item in value.items()}
    if not np.isfinite(list(result.values())).all():
        raise ValueError(f"{field} contains nonfinite values")
    return result


def _rng_reference(value: Any, missing: dict[str, str]) -> str | None:
    if value is None:
        missing.setdefault("random_draw_ref", "environment does not expose a replayable per-transition exogenous draw reference")
        return None
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                          default=lambda item: np.asarray(item).tolist())
    except (TypeError, ValueError) as exc:
        raise TypeError("random_draw_ref must be JSON-serializable and finite") from exc


def trace_to_rows(
    trace: EpisodeTrace,
    *,
    job_id: str,
    algorithm: str,
) -> list[dict[str, Any]]:
    """Map every native StepRecord to the frozen raw-step schema.

    Unavailable optional diagnostics remain null with a field-specific reason.
    This serializer never infers cost or RNG-draw values from unrelated data.
    """
    if not job_id or not algorithm:
        raise ValueError("job_id and algorithm are required")
    rows: list[dict[str, Any]] = []
    for step in trace.steps:
        info = step.info
        missing = dict(getattr(step, "missing_reason", {}) or {})
        logical_seconds = getattr(step, "logical_seconds", step.simulator_time_s)
        fault_mask = getattr(step, "fault_mask", int(step.event_a_active) | (int(step.event_b_active) << 1))
        random_draw_ref = getattr(step, "random_draw_ref", None)
        random_draw_ref = _rng_reference(random_draw_ref, missing)
        policy_diag = getattr(step, "policy_logits_or_mean", None)
        value_diag = getattr(step, "value_or_q", None)
        if policy_diag is None:
            missing.setdefault("policy_logits_or_mean", "policy adapter did not provide distribution parameters")
        if value_diag is None:
            missing.setdefault("value_or_q", "policy adapter did not provide critic/value diagnostics")

        reward_components = getattr(step, "reward_components", info.get("reward_components"))
        cost_components = getattr(step, "cost_components", info.get("cost_components"))
        reward_components = _component_map(reward_components, "reward_components", missing)
        cost_components = _component_map(cost_components, "cost_components", missing)

        action_age = getattr(step, "action_age", None)
        obs_age = getattr(step, "obs_age", None)
        if action_age is None:
            missing.setdefault("action_age", "disturbance controller did not provide command age")
        if obs_age is None:
            missing.setdefault("obs_age", "observation adapter did not provide observation age")
        rows.append({
            "job_id": job_id,
            "track": trace.track,
            "algorithm": algorithm.upper(),
            "seed": int(trace.seed),
            "arm": trace.arm,
            "episode_key": f"{job_id}:{algorithm.upper()}:{trace.track}:{trace.seed}:{trace.arm}",
            "t": int(step.step),
            "logical_seconds": float(logical_seconds),
            "obs_true": _vector(step.environment_observation),
            "obs_seen": _vector(step.delivered_observation),
            "underlying_state": _vector(step.state_before),
            "state_after": _vector(step.state_after),
            "action_raw": _vector(step.raw_policy_action),
            "action_command": _vector(step.action_sent),
            "action_applied": _vector(step.executed_native_action),
            "action_clipped": bool(info.get("action_clipped", getattr(step, "action_clipped", False))),
            "action_age": None if action_age is None else int(action_age),
            "obs_age": None if obs_age is None else int(obs_age),
            "fault_mask": int(fault_mask),
            "random_draw_ref": random_draw_ref,
            "reward_raw": float(step.native_reward),
            "reward_components": reward_components,
            "cost_components": cost_components,
            "next_obs": _vector(step.next_observation),
            "state_margin": float(step.safety_margin),
            "success": bool(info.get("task_success", False)),
            "failure": bool(step.failure),
            "event_a_active": bool(step.event_a_active),
            "event_b_active": bool(step.event_b_active),
            "terminated": bool(step.terminated),
            "truncated": bool(step.truncated),
            "failure_reason": step.failure_reason,
            "policy_logits_or_mean": _vector(policy_diag),
            "value_or_q": _vector(value_diag),
            "missing_reason": missing,
        })
    validate_trajectory_rows(rows)
    return rows


def validate_trajectory_rows(rows: list[dict[str, Any]]) -> None:
    """Validate raw trajectory keys, chronology, null reasons, and basic invariants."""
    if not rows:
        raise ValueError("trajectory shard must contain at least one step")
    keys = [(row["episode_key"], row["t"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("trajectory contains duplicate episode/timestep keys")
    by_episode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if set(row) != set(TRAJECTORY_SCHEMA.names):
            raise ValueError("trajectory row keys differ from the frozen schema")
        if row["t"] < 0 or row["logical_seconds"] < 0 or row["fault_mask"] > 3:
            raise ValueError("trajectory time, index, or fault mask is outside its valid range")
        if row["terminated"] and row["truncated"]:
            raise ValueError("a transition cannot be both terminated and truncated")
        missing = row["missing_reason"]
        for field in TRAJECTORY_SCHEMA.names:
            if row[field] is None and field not in {"failure_reason"} and field not in missing:
                raise ValueError(f"null {field} lacks a field-specific missing reason")
        by_episode.setdefault(row["episode_key"], []).append(row)
    for episode_key, episode_rows in by_episode.items():
        episode_rows.sort(key=lambda row: row["t"])
        if [row["t"] for row in episode_rows] != list(range(len(episode_rows))):
            raise ValueError(f"{episode_key}: timesteps must be consecutive from zero")
        times = [row["logical_seconds"] for row in episode_rows]
        if any(right < left for left, right in zip(times, times[1:])):
            raise ValueError(f"{episode_key}: logical time must be nondecreasing")
        if any(row["terminated"] or row["truncated"] for row in episode_rows[:-1]):
            raise ValueError(f"{episode_key}: terminal flags may only occur on the final retained step")


def write_trajectory_shard(
    path: str | Path,
    traces: Iterable[EpisodeTrace],
    *,
    job_id: str,
    algorithm: str,
) -> dict[str, object]:
    """Serialize episode traces to an atomic, reread-validated Parquet shard."""
    rows = [row for trace in traces for row in trace_to_rows(trace, job_id=job_id, algorithm=algorithm)]
    validate_trajectory_rows(rows)
    table = pa.Table.from_pylist(rows, schema=TRAJECTORY_SCHEMA)
    return write_parquet_atomic(path, [table], schema=TRAJECTORY_SCHEMA)
