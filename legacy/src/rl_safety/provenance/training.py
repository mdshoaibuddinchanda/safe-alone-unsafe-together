"""Hashable identity/configuration metadata for development training jobs."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from typing import Any

import numpy as np
import torch

from rl_safety.environments.tracks import TRACKS, make_track
from .git import collect_git_provenance


def _feed(digest: Any, value: Any) -> None:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(b"tensor\0" + str(array.dtype).encode() + b"\0")
        digest.update(json.dumps(list(array.shape)).encode() + b"\0")
        digest.update(array.tobytes())
    elif isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"array\0" + str(array.dtype).encode() + b"\0")
        digest.update(json.dumps(list(array.shape)).encode() + b"\0")
        digest.update(array.tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict\0")
        for key in sorted(value, key=str):
            digest.update(str(key).encode("utf-8") + b"\0")
            _feed(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(b"seq\0" + str(len(value)).encode() + b"\0")
        for item in value:
            _feed(digest, item)
    else:
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                                 default=str).encode("utf-8") + b"\0")


def stable_sha256(value: Any) -> str:
    digest = hashlib.sha256()
    _feed(digest, value)
    return digest.hexdigest()


def _sha256_files(root: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _selected_rng(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        if any(token in key.lower() for token in ("generator", "rng_state", "random_state")):
            return value
        return {k: result for k, child in value.items()
                if (result := _selected_rng(child, str(k))) is not None}
    if isinstance(value, (list, tuple)):
        values = [_selected_rng(item, key) for item in value]
        return [item for item in values if item is not None] or None
    return value if "generator" in key.lower() or "rng_state" in key.lower() else None


def build_training_metadata(
    *, track: str, algorithm: str, seed: int, steps: int, device: str, threads: int,
    effective_config: dict[str, Any], policy_state: dict[str, Any],
    continuation_state: dict[str, Any], started_utc: str, ended_utc: str,
    run_status: str, run_error: str | None,
) -> dict[str, Any]:
    """Return field-keyed metadata with explicit reasons for unavailable values."""
    root = Path(__file__).resolve().parents[3]
    package_root = root / "src" / "rl_safety"
    source_paths = list(package_root.rglob("*.py"))
    source_sha = _sha256_files(root, source_paths)
    lock_path = root / "uv.lock"
    package_lock_sha = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    protocol_path = root / "RL_Safety_Protocol.md"
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    try:
        git_identity = collect_git_provenance(root)
        git_missing: dict[str, str] = {}
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        git_identity = {"git_commit": None, "dirty_diff_sha": None}
        git_missing = {
            "identity.git_commit": f"Git HEAD could not be identified: {type(exc).__name__}",
            "identity.dirty_diff_sha": f"Git diff could not be hashed: {type(exc).__name__}",
        }
    wrapper_paths = [root / "src" / "rl_safety" / relative for relative in (
        Path("environments/tracks.py"), Path("counterfactual/evaluator.py"),
        Path("disturbances/controller.py"),
    )]
    track_spec = TRACKS[track]
    env_settings = {
        "track": asdict(track_spec), "algorithm": algorithm, "seed": seed,
        "steps": steps, "device": device, "threads": threads,
        "effective_config": effective_config,
    }
    experiment_hash = stable_sha256({"config": env_settings, "source_sha": source_sha,
                                     "package_lock_sha": package_lock_sha,
                                     "protocol_sha": protocol_sha})
    def count_tensors(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.numel())
        if isinstance(value, dict):
            return sum(count_tensors(child) for child in value.values())
        if isinstance(value, (list, tuple)):
            return sum(count_tensors(child) for child in value)
        return 0

    if algorithm == "PPO":
        parameter_count = count_tensors(policy_state.get("model", {}))
    elif algorithm in {"DQN", "DoubleDQN"}:
        parameter_count = count_tensors(policy_state.get("online", {}))
    else:
        parameter_count = sum(count_tensors(policy_state.get(key, {}))
                              for key in ("actor", "critic1", "critic2", "log_alpha"))
    optimizer_state = {key: value for key, value in policy_state.items() if "optimizer" in key.lower()}
    rng_state = {"policy": _selected_rng(policy_state), "continuation": _selected_rng(continuation_state)}
    if not rng_state["policy"] and not rng_state["continuation"]:
        rng_state = {"reset_rng_state": continuation_state.get("reset_rng_state"),
                     "environment_rng_state": continuation_state.get("environment_rng_state"),
                     "action_space_rng_state": continuation_state.get("action_space_rng_state")}
    action_mapping = (
        {"kind": "discrete", "n": 2, "index_to_action": [0, 1]}
        if track_spec.action_kind == "discrete" else
        {"kind": track_spec.action_kind, "normalized_policy_range": [-1.0, 1.0],
         "native_symmetric_bound": track_spec.action_bound}
    )
    bounds = ({"discrete_actions": [0, 1]} if track_spec.action_kind == "discrete" else
              {"low": -float(track_spec.action_bound), "high": float(track_spec.action_bound)})
    network = {"family": "mlp", "hidden": effective_config.get("hidden")}
    optimizer = {"name": "Adam", "configuration": effective_config}
    reset_seed = int(np.random.SeedSequence(seed).generate_state(1)[0])
    runtime_env = make_track(track_spec)
    try:
        frame_skip = getattr(runtime_env.unwrapped, "frame_skip", None)
    finally:
        runtime_env.close()
    units = {
        "CP": {"state": ["m", "m/s", "rad", "rad/s"], "action": "discrete_index"},
        "PB": {"state": ["rad", "rad/s"], "action": "torque_N_m"},
        "PC": {"state": ["rad", "rad/s"], "action": "torque_N_m"},
        "IB": {"state": ["m", "rad", "m/s", "rad/s"], "action": "force_N"},
        "IC": {"state": ["m", "rad", "m/s", "rad/s"], "action": "force_N"},
        "ID": {"state": ["m", "rad", "rad", "m/s", "rad/s", "rad/s", "m"], "action": "force_N"},
        "LL": {"state": ["m", "m", "m/s", "m/s", "rad", "rad/s", "bool", "bool"],
              "action": "discrete_index"},
    }[track]
    xml_asset = {"IB": "inverted_pendulum.xml", "IC": "inverted_pendulum.xml",
                 "ID": "inverted_double_pendulum.xml"}.get(track)
    xml_path = (Path(__import__("gymnasium").__file__).parent / "envs" / "mujoco" / "assets" / xml_asset
                if xml_asset else None)
    simulator_xml_sha = (hashlib.sha256(xml_path.read_bytes()).hexdigest()
                         if xml_path is not None and xml_path.is_file() else None)
    deterministic_flags = {
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "device": str(device), "threads": int(threads),
    }
    values = {
        "identity.git_commit": git_identity["git_commit"],
        "identity.dirty_diff_sha": git_identity["dirty_diff_sha"],
        "identity.job_id": f"dev-{algorithm}-{track}-{seed}",
        "identity.phase": "development_only",
        "identity.attempt_id": 1,
        "identity.experiment_hash": experiment_hash,
        "identity.source_sha": source_sha,
        "identity.package_lock_sha": package_lock_sha,
        "identity.schema_version": "trajectory_v1",
        "identity.protocol_version": protocol_sha,
        "identity.policy_sha": stable_sha256(policy_state),
        "identity.optimizer_sha": stable_sha256(optimizer_state),
        "identity.rng_sha": stable_sha256(rng_state),
        "identity.wrapper_sha": _sha256_files(root, wrapper_paths),
        "identity.normalization_sha": stable_sha256({"normalization": "not_applied"}),
        "identity.device_id": "cpu" if device == "cpu" else str(device),
        "identity.hostname_hash": hashlib.sha256(platform.node().encode("utf-8")).hexdigest(),
        "identity.start_utc": started_utc,
        "identity.end_utc": ended_utc,
        "identity.status": run_status,
        "identity.reason": run_error,
        "identity.traceback_path": None,
        "identity.retry_parent": None,
        "identity.simulator_xml_sha": simulator_xml_sha,
        "config.env_id": track_spec.env_id,
        "config.task_id": f"dev-{algorithm}-{track}-{seed}",
        "config.action_mapping": action_mapping,
        "config.bounds": bounds,
        "config.dt": track_spec.dt_s,
        "config.time_limit": track_spec.horizon,
        "config.threshold": track_spec.failure_rule,
        "config.initial_distribution": {"reset": "Gymnasium reset(seed=derived_seed)", "reset_seed": reset_seed},
        "config.split": "development_only",
        "config.training_regime": "bounded_neural_training_smoke",
        "config.algorithm": algorithm,
        "config.network": network,
        "config.optimizer": optimizer,
        "config.hyperparameters": effective_config,
        "config.parameter_count": parameter_count,
        "config.train_seed": seed,
        "config.init_seed": seed,
        "config.reset_seed": reset_seed,
        "config.precision": "float32",
        "config.threads": threads,
        "config.workers": 1,
        "config.batch_size": effective_config.get("batch_size", effective_config.get("minibatch_size")),
        "config.units": units,
        "config.frame_skip": frame_skip,
        "config.reward_formula": ("gymnasium_lunarlander_native_shaped_reward" if track == "LL"
                                  else "track_survival_reward_one_minus_failure"),
        "config.cost_formula": None,
        "config.exploration_seed": int(seed + 1),
        "config.sampler_seed": {"entropy": [int(seed), 31], "bit_generator": "PCG64"},
        "config.noise_seed": reset_seed,
        "config.worker_seed": None,
        "config.deterministic_flags": deterministic_flags,
    }
    missing_reason = {
        "config.cost_formula": "the runner has no cost objective; a null documents that no cost formula is configured",
        "config.worker_seed": "single-process execution has no separate worker RNG or worker seed",
    }
    missing_reason.update(git_missing)
    if simulator_xml_sha is None:
        missing_reason["identity.simulator_xml_sha"] = (
            "selected simulator has no packaged MuJoCo XML asset" if xml_asset is None else
            "expected MuJoCo XML asset is absent from the installed Gymnasium package"
        )
    if frame_skip is None:
        missing_reason["config.frame_skip"] = f"{track_spec.env_id} does not expose a frame_skip setting"
    if values["config.dt"] is None:
        missing_reason["config.dt"] = "this discrete-time benchmark does not declare a continuous integration timestep"
    values.update({key: None for key in missing_reason})
    null_reasons = {key: reason for key, reason in missing_reason.items()}
    null_reasons.update({
        "identity.reason": "run completed without an exception" if run_error is None else "captured run error",
        "identity.traceback_path": "successful bounded run; no traceback artifact exists" if run_error is None else "traceback file capture is not configured",
        "identity.retry_parent": "first development attempt; no retry parent exists",
        "config.batch_size": "algorithm configuration has no batch_size or minibatch_size field" if values["config.batch_size"] is None else "",
    })
    hash_inputs = {
        "experiment_config": env_settings,
        "source_sha": source_sha,
        "package_lock_sha": package_lock_sha,
        "protocol_sha": protocol_sha,
    }
    return {"fields": values, "missing_reason": {k: v for k, v in null_reasons.items() if v},
            "hash_inputs": hash_inputs, "field_count": len(values), "source_count": len(source_paths)}
