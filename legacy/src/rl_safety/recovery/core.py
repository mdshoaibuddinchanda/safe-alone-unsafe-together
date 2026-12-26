"""Prespecified recovery summaries with failure and censoring kept distinct."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from rl_safety.counterfactual.evaluator import ARM_ORDER, EpisodeTrace
from rl_safety.disturbances.schedule import EventSchedule


@dataclass(frozen=True)
class RecoverySummary:
    status: str
    recovered: bool
    recovery_time_steps: int | None
    censor_time_steps: int | None
    first_failure_step: int | None
    eligible_post_outage_steps: int
    threshold: float
    sustained_steps: int


def scaled_state_deviation(
    perturbed: np.ndarray,
    clean: np.ndarray,
    scale: np.ndarray,
    *,
    angular_indices: tuple[int, ...] = (),
) -> np.ndarray:
    """RMS of coordinate-wise state differences scaled by clean tuning SD."""
    p = np.asarray(perturbed, dtype=np.float64)
    c = np.asarray(clean, dtype=np.float64)
    s = np.asarray(scale, dtype=np.float64)
    if p.shape != c.shape or p.ndim != 2 or s.shape != (p.shape[1],):
        raise ValueError("perturbed and clean must share [time,state] shape with one scale per state")
    if not (np.isfinite(p).all() and np.isfinite(c).all() and np.isfinite(s).all()):
        raise ValueError("state traces and scales must be finite")
    if np.any(s < 0):
        raise ValueError("scale entries must be nonnegative")
    safe_scale = np.maximum(s, 0.001)
    delta = p - c
    for index in angular_indices:
        if index < 0 or index >= p.shape[1]:
            raise ValueError(f"invalid angular coordinate {index}")
        delta[:, index] = (delta[:, index] + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt(np.mean(np.square(delta / safe_scale), axis=1))


def recovery_summary(
    deviations: np.ndarray,
    safe: np.ndarray,
    *,
    outage_end_step: int,
    horizon_steps: int,
    failure_step: int | None = None,
    threshold: float = 0.25,
    sustained_steps: int = 5,
) -> RecoverySummary:
    """Find the first sustained safe recovery; preserve competing failure/censoring.

    `deviations[t]` and `safe[t]` refer to physical state after transition ``t``.
    Recovery starts only with a complete window after the final outage transition.
    A short gap with fewer than the sustained window is not coded as nonrecovery.
    """
    d = np.asarray(deviations, dtype=np.float64)
    ok = np.asarray(safe, dtype=bool)
    if d.ndim != 1 or ok.shape != d.shape or not np.isfinite(d).all():
        raise ValueError("deviations and safe must be same-length finite 1-D arrays")
    if outage_end_step < 0 or horizon_steps < 1 or threshold <= 0 or sustained_steps < 1:
        raise ValueError("invalid outage, horizon, threshold, or sustained window")
    if failure_step is not None and failure_step < 0:
        raise ValueError("failure_step must be nonnegative")

    if failure_step is not None and failure_step >= len(d):
        raise ValueError("failure_step must refer to an observed transition")

    start = outage_end_step + 1
    stop = min(len(d), horizon_steps)
    valid_failure = failure_step if failure_step is not None and failure_step < horizon_steps else None
    if valid_failure is not None:
        stop = min(stop, valid_failure + 1)
    eligible = max(0, stop - start)
    width = sustained_steps
    for index in range(start, max(start, stop - width + 1)):
        window_end = index + width
        if np.all(d[index:window_end] <= threshold) and np.all(ok[index:window_end]):
            if valid_failure is not None and valid_failure < window_end:
                break
            return RecoverySummary("recovered", True, index - outage_end_step, None,
                                   valid_failure, eligible, threshold, sustained_steps)
    if valid_failure is not None:
        # A failure before the post-outage window begins is a competing event,
        # but it must never create a negative follow-up/censor duration.
        censor_time = max(0, valid_failure - start)
        return RecoverySummary("failure_before_recovery", False, None,
                               censor_time, valid_failure, eligible,
                               threshold, sustained_steps)
    if eligible < width:
        return RecoverySummary("administratively_censored_short_followup", False, None,
                               eligible, None, eligible, threshold, sustained_steps)
    return RecoverySummary("administratively_censored_no_recovery", False, None,
                           eligible, None, eligible, threshold, sustained_steps)


def build_clean_tuning_scale(
    trajectories: dict[str, np.ndarray], *, track: str, split: str,
    evaluation_seed_ids: tuple[str, ...] = (), minimum_scale: float = 0.001,
    calibration_authorized: bool = False,
) -> dict[str, Any]:
    """Derive coordinate SDs only from identified clean tuning trajectories.

    Development fixtures are explicitly marked and cannot be mistaken for the
    calibration scale. Calibration-stage scale generation is fail-closed until
    the caller supplies the existing explicit calibration authorization.
    """
    if split not in {"clean_tuning", "development_clean_tuning"}:
        raise ValueError("recovery scale may use only clean tuning trajectories")
    if split == "clean_tuning" and not calibration_authorized:
        raise PermissionError("calibration scale cannot be generated before calibration authorization")
    if not trajectories or minimum_scale < 0.001:
        raise ValueError("clean tuning trajectories are required and scale floor cannot be below 0.001")
    seed_ids = tuple(sorted(trajectories))
    if len(set(seed_ids)) != len(seed_ids) or set(seed_ids) & set(evaluation_seed_ids):
        raise ValueError("tuning and evaluation seed identities must be unique and disjoint")
    arrays_by_seed = {key: np.asarray(trajectories[key], dtype=np.float64) for key in seed_ids}
    arrays = list(arrays_by_seed.values())
    width = arrays[0].shape[1] if arrays[0].ndim == 2 else 0
    if width < 1 or any(array.ndim != 2 or array.shape[1] != width or not len(array)
                        or not np.isfinite(array).all() for array in arrays):
        raise ValueError("each clean tuning trajectory must be finite [time,state] with shared width")
    pooled = np.concatenate(arrays, axis=0)
    if len(pooled) < 2:
        raise ValueError("at least two clean tuning states are required for standard deviation")
    empirical_sd = np.std(pooled, axis=0, ddof=1)
    scale = np.maximum(empirical_sd, minimum_scale)
    return {
        "schema": "recovery_scale_v1", "track": track,
        "split": split, "stage": "calibration" if calibration_authorized else "development_validation",
        "calibration_frozen": bool(calibration_authorized),
        "source_seed_ids": list(seed_ids), "evaluation_seed_ids": list(evaluation_seed_ids),
        "source_sha256_by_seed": {
            key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for key, value in arrays_by_seed.items()
        },
        "sample_count": int(len(pooled)), "coordinate_count": int(width),
        "ddof": 1, "minimum_scale": float(minimum_scale),
        "scale": scale.tolist(),
        "thresholds": {"primary": 0.25, "sensitivity": [0.10, 0.50]},
        "calibration_authorization_required": True,
    }


def write_recovery_scale_artifact(artifact: dict[str, Any], path: str | Path) -> str:
    """Atomically serialize a development fixture or authorized frozen scale."""
    if artifact.get("stage") == "calibration" and not artifact.get("calibration_frozen"):
        raise ValueError("calibration-stage scale must be frozen")
    payload = json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    envelope = json.dumps({"artifact": artifact, "sha256": digest}, sort_keys=True,
                          indent=2, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".partial", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(envelope)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return digest


_ANGULAR_COORDINATES = {
    "CP": (2,), "PB": (0,), "PC": (0,), "IB": (1,), "IC": (1,),
    "ID": (1, 2), "LL": (4,),
}


def _simulator_dt(trace: EpisodeTrace) -> float:
    if trace.steps:
        value = trace.steps[0].info.get("simulator_dt_s")
        if value is not None and float(value) > 0:
            return float(value)
    if len(trace.steps) > 1:
        value = trace.steps[1].simulator_time_s - trace.steps[0].simulator_time_s
        if value > 0:
            return float(value)
    raise ValueError("simulation timestep is unavailable in retained trace")


def quartet_recovery_metrics(
    traces: dict[str, EpisodeTrace], schedule: EventSchedule, scale: np.ndarray, *,
    primary_threshold: float = 0.25, sensitivity_thresholds: tuple[float, ...] = (0.10, 0.50),
    sustained_steps: int = 5,
) -> dict[str, dict[str, Any]]:
    """Compute A/B recovery for each exposed arm against its matched clean arm."""
    if set(traces) != set(ARM_ORDER):
        raise ValueError(f"recovery requires arms {ARM_ORDER}")
    if primary_threshold != 0.25 or tuple(sensitivity_thresholds) != (0.10, 0.50) or sustained_steps != 5:
        raise ValueError("primary and sensitivity recovery thresholds/window are protocol-frozen")
    scale = np.asarray(scale, dtype=np.float64)
    if scale.ndim != 1 or not np.isfinite(scale).all() or np.any(scale < 0.001):
        raise ValueError("frozen recovery scale must be finite with the 0.001 native-unit floor")
    relations = {
        "10": {"after_a": ("00", schedule.onset_a)},
        "01": {"after_b": ("00", schedule.onset_b)},
        "11": {"after_a": ("01", schedule.onset_a), "after_b": ("10", schedule.onset_b)},
        "00": {},
    }
    result: dict[str, dict[str, Any]] = {}
    for arm, trace in traces.items():
        assignments = relations[arm]
        fields: dict[str, Any] = ({"status": "not_exposed",
                                   "missing_reason": "clean arm has no assigned disturbance"}
                                  if not assignments else {})
        for event, (reference_arm, onset) in assignments.items():
            duration = schedule.duration
            outage_end = onset + duration - 1
            reference = traces[reference_arm]
            end_limit = schedule.onset_b if event == "after_a" and arm == "11" else schedule.horizon
            common = min(trace.length, reference.length, end_limit)
            if common <= 0 or len(scale) != len(trace.steps[0].state_after if trace.steps else []):
                fields[event] = {"status": "missing_reference_states", "censored": True,
                                 "recovery_time_steps": None, "recovery_time_seconds": None,
                                 "censor_reason": "matched reference state or scale dimension is unavailable"}
                continue
            p = np.asarray([step.state_after for step in trace.steps[:common]], dtype=np.float64)
            c = np.asarray([step.state_after for step in reference.steps[:common]], dtype=np.float64)
            if p.shape != c.shape or not np.isfinite(p).all() or not np.isfinite(c).all():
                fields[event] = {"status": "missing_reference_states", "censored": True,
                                 "recovery_time_steps": None, "recovery_time_seconds": None,
                                 "censor_reason": "matched clean physical state is missing or invalid"}
                continue
            deviation = scaled_state_deviation(p, c, scale,
                angular_indices=_ANGULAR_COORDINATES[trace.track])
            safe = np.asarray([step.safety_margin >= 0 and not step.failure
                               for step in trace.steps[:common]], dtype=bool)
            failure_steps = [i for i, step in enumerate(trace.steps[:common]) if step.failure]
            failure_step = None if not failure_steps else failure_steps[0]
            primary = recovery_summary(
                deviation, safe, outage_end_step=outage_end, horizon_steps=common,
                failure_step=failure_step, threshold=primary_threshold, sustained_steps=sustained_steps,
            )
            dt = _simulator_dt(trace)
            if primary.recovered:
                status = "recovered"
                censored = False
                censor_reason = None
            elif primary.status == "failure_before_recovery":
                status = "safety_failure_competing_event"
                censored = False
                censor_reason = None
            else:
                censored = True
                if reference.failure or (len(reference.steps) < schedule.horizon
                        and reference.endpoint_event not in {"horizon", "success"}):
                    status, censor_reason = "clean_reference_terminated", "matched clean reference ended before the protocol horizon"
                elif event == "after_a" and arm == "11" and common == schedule.onset_b:
                    status, censor_reason = "censored_at_subsequent_disturbance", "B onset ends the A recovery observation window"
                elif trace.length < schedule.horizon:
                    status, censor_reason = "early_termination_censored", "disturbed trajectory ended before the protocol horizon"
                elif primary.eligible_post_outage_steps < sustained_steps:
                    status, censor_reason = "insufficient_observation_window", "fewer than five post-disturbance states were observable"
                else:
                    status, censor_reason = "persistent_non_recovery_censored", "no five-state recovery sequence by administrative horizon"
            sensitivity = {}
            for threshold in sensitivity_thresholds:
                summary = recovery_summary(
                    deviation, safe, outage_end_step=outage_end, horizon_steps=common,
                    failure_step=failure_step, threshold=threshold, sustained_steps=sustained_steps,
                )
                sensitivity[f"{threshold:.2f}"] = {
                    "status": "recovered" if summary.recovered else summary.status,
                    "recovery_time_steps": summary.recovery_time_steps,
                    "recovery_time_seconds": None if summary.recovery_time_steps is None
                        else float(summary.recovery_time_steps * dt),
                }
            fields[event] = {
                "status": status, "censored": censored,
                "recovery_time_steps": primary.recovery_time_steps,
                "recovery_time_seconds": None if primary.recovery_time_steps is None
                    else float(primary.recovery_time_steps * dt),
                "censor_time_steps": primary.censor_time_steps,
                "censor_time_seconds": None if primary.censor_time_steps is None
                    else float(primary.censor_time_steps * dt),
                "eligible_post_outage_steps": primary.eligible_post_outage_steps,
                "threshold": primary_threshold, "sensitivity": sensitivity,
                "sustained_steps": sustained_steps,
                "first_failure_step": primary.first_failure_step,
                "reference_arm": reference_arm,
                "observation_end_exclusive": common,
                "censor_reason": censor_reason,
            }
        result[arm] = fields
    return result
