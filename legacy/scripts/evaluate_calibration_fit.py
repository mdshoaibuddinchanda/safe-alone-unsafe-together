"""Run and durably shard the frozen quartet/control evaluation for one tune fit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from gymnasium import spaces

from rl_safety.algorithms import DQNConfig, DoubleDQN, PPO, PPOConfig, SAC, SACConfig
from rl_safety.counterfactual import PolicyEvaluationOutput, run_episode, run_quartet
from rl_safety.disturbances import EventSchedule
from rl_safety.environments.tracks import TRACKS as ENV_TRACKS, make_track
from rl_safety.metrics import episode_safety_metrics, paired_safety_metrics
from rl_safety.scheduling.manifest import TRACKS as PLAN_TRACKS, schedule_rows
from rl_safety.storage.atomic import atomic_write_json
from rl_safety.storage.parquet import write_parquet_atomic
from rl_safety.storage.trajectory import TRAJECTORY_SCHEMA, trace_to_rows, validate_trajectory_rows

ROOT = Path(__file__).resolve().parents[1]
QUARTETS_PER_CHUNK = 12
CONTROLS_PER_CHUNK = 12


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    payload = "".join(
        json.dumps(_plain(item), sort_keys=True, allow_nan=False) + "\n" for item in items
    )
    temp = path.with_name(path.name + f".{os.getpid()}.partial")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _validated_chunk(manifest_path: Path) -> bool:
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel, digest in manifest["files"].items():
            path = manifest_path.parent / rel
            if not path.is_file() or _sha(path) != digest:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _write_traces(
    path: Path, traces: list, task_id: str, logical_ids: list[str], algorithm: str
) -> str:
    if len(traces) != len(logical_ids):
        raise ValueError("each trace requires a unique logical episode id")
    rows = [
        row
        for trace, logical_id in zip(traces, logical_ids)
        for row in trace_to_rows(trace, job_id=f"{task_id}-{logical_id}", algorithm=algorithm)
    ]
    validate_trajectory_rows(rows)
    write_parquet_atomic(
        path,
        [pa.Table.from_pylist(rows, schema=TRAJECTORY_SCHEMA)],
        schema=TRAJECTORY_SCHEMA,
        overwrite=path.exists(),
    )
    return _sha(path)


def _load_policy(task: dict[str, str], checkpoint_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload["policy"]
    env = make_track(task["track"])
    try:
        observation_dim = int(np.prod(env.observation_space.shape))
        discrete = isinstance(env.action_space, spaces.Discrete)
        algorithm = task["algorithm"]
        if algorithm == "PPO":
            action_dim = env.action_space.n if discrete else int(np.prod(env.action_space.shape))
            policy = PPO(
                observation_dim,
                action_dim,
                discrete=discrete,
                config=PPOConfig(**state["config"]),
                seed=int(task["train_seed"]),
            )
        elif algorithm == "DQN":
            policy = DoubleDQN(
                observation_dim,
                env.action_space.n,
                config=DQNConfig(**state["config"]),
                seed=int(task["train_seed"]),
            )
        elif algorithm == "SAC":
            policy = SAC(
                observation_dim,
                env.action_space.low,
                env.action_space.high,
                config=SACConfig(**state["config"]),
                seed=int(task["train_seed"]),
            )
        else:
            raise ValueError(f"unsupported calibration algorithm {algorithm}")
        policy.load_state_dict(state)
        return policy, env.action_space
    finally:
        env.close()


def _policy_callback(algorithm: str, policy: Any, action_space: spaces.Space):
    def act(observation: np.ndarray) -> PolicyEvaluationOutput:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=policy.device).reshape(1, -1)
        with torch.no_grad():
            if algorithm == "PPO":
                action, _, _ = policy.act(observation, deterministic=True)
                parameter = policy.model.actor(obs).squeeze(0).cpu().numpy()
                value = policy.model.value(obs).reshape(-1).cpu().numpy()
                if isinstance(action_space, spaces.Discrete):
                    native = int(action)
                    if int(np.argmax(parameter)) != native:
                        raise AssertionError("PPO greedy action does not match saved policy logits")
                else:
                    if not np.allclose(
                        np.tanh(parameter), np.asarray(action), rtol=1e-6, atol=1e-6
                    ):
                        raise AssertionError(
                            "PPO deterministic action does not match its saved mean"
                        )
                    native = (
                        action_space.low
                        + (np.asarray(action) + 1.0) * (action_space.high - action_space.low) / 2.0
                    )
                return PolicyEvaluationOutput(native, parameter, value)
            if algorithm == "DQN":
                action = policy.act(observation, deterministic=True)
                q = policy.online(obs).squeeze(0).cpu().numpy()
                if int(np.argmax(q)) != int(action):
                    raise AssertionError("DQN greedy action does not match saved Q values")
                return PolicyEvaluationOutput(int(action), None, q)
            action = policy.act(observation, deterministic=True)
            native = torch.as_tensor(action, dtype=torch.float32, device=policy.device).reshape(
                1, -1
            )
            mean, _ = policy.actor(obs)
            normalized = ((native - policy.action_bias) / policy.action_scale).clamp(-1.0, 1.0)
            q_values = torch.stack(
                (policy.critic1(obs, normalized), policy.critic2(obs, normalized)), dim=-1
            )
            reconstructed = policy.action_bias + policy.action_scale * torch.tanh(mean)
            if not torch.allclose(native, reconstructed, rtol=1e-6, atol=1e-6):
                raise AssertionError("SAC deterministic action does not match its saved mean")
            return PolicyEvaluationOutput(
                action, mean.squeeze(0).cpu().numpy(), q_values.squeeze(0).cpu().numpy()
            )

    return act


def _outcome(trace) -> int | None:
    return None if trace.failure is None else int(bool(trace.failure))


def _fit_evaluation(task: dict[str, str], run_root: Path, *, resume: bool) -> dict[str, Any]:
    task_id, track, algorithm, rep = task["id"], task["track"], task["algorithm"], int(task["rep"])
    out = run_root / "evaluation" / track / algorithm / task_id
    qroot, croot = out / "quartets", out / "controls"
    qroot.mkdir(parents=True, exist_ok=True)
    croot.mkdir(parents=True, exist_ok=True)
    checkpoint = run_root / task["phase"] / track / algorithm / task_id / "final_policy.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"training final policy missing: {checkpoint}")
    policy, action_space = _load_policy(task, checkpoint)
    callback = _policy_callback(algorithm, policy, action_space)
    plan_track = PLAN_TRACKS[[item.code for item in PLAN_TRACKS].index(track)]
    env_spec = ENV_TRACKS[track]
    schedules = list(schedule_rows(plan_track, rep, development=True))
    if len(schedules) != 864:
        raise AssertionError(f"expected 864 quartets for {track}/rep{rep}, got {len(schedules)}")
    controls = []
    j = [item.code for item in PLAN_TRACKS].index(track)
    for duration in plan_track.durations:
        for mode in ("hold", "lag1", "freeze_obs"):
            for index in range(36):
                ix = (index + rep) % 36
                onset = (4, 12, 20)[ix // 12]
                controls.append(
                    {
                        "track": track,
                        "rep": rep,
                        "reset_seed": 3_100_000 + j * 100_000 + rep * 100 + index,
                        "index": index,
                        "duration": 2 * duration,
                        "base_duration": duration,
                        "mode": mode,
                        "onset": onset,
                        "horizon": plan_track.horizon,
                    }
                )
    if len(controls) != 216:
        raise AssertionError("calibration control schedule must contain 216 episodes")

    q_chunks = (len(schedules) + QUARTETS_PER_CHUNK - 1) // QUARTETS_PER_CHUNK
    c_chunks = (len(controls) + CONTROLS_PER_CHUNK - 1) // CONTROLS_PER_CHUNK
    evaluation_started = time.perf_counter()

    for chunk_ix in range(q_chunks):
        if (run_root / "pause.request").is_file():
            raise RuntimeError("calibration evaluation paused by resource guard")
        qdir = qroot / f"chunk-{chunk_ix:04d}"
        qdir.mkdir(parents=True, exist_ok=True)
        manifest_path = qdir / "complete.json"
        if resume and _validated_chunk(manifest_path):
            # Whole-run summaries are rebuilt below from all durable JSONL shards.
            continue
        first, last = (
            chunk_ix * QUARTETS_PER_CHUNK,
            min((chunk_ix + 1) * QUARTETS_PER_CHUNK, len(schedules)),
        )
        traces_for_shard = []
        logical_ids_for_shard = []
        records_for_shard = []
        for index in range(first, last):
            row = schedules[index]
            schedule = EventSchedule(
                onset_a=int(row["onset_A"]),
                onset_b=int(row["onset_B"]),
                duration=int(row["duration"]),
                horizon=int(row["horizon"]),
                gap=int(row["gap"]),
                anchor=row["anchor"],
                band=row["band"],
            )
            traces, coupling = run_quartet(
                lambda spec=env_spec: make_track(spec),
                callback,
                seed=int(row["reset_seed"]),
                mode=row["mode"],
                schedule=schedule,
                strict_coupling=False,
            )
            outcomes = [_outcome(traces[arm]) for arm in ("00", "10", "01", "11")]
            if all(value is not None for value in outcomes):
                pattern = sum(int(value) << (3 - i) for i, value in enumerate(outcomes))
            else:
                pattern = None
            logical_id = f"{task_id}-q{index:04d}"
            traces_for_shard.extend(traces.values())
            logical_ids_for_shard.extend(
                [f"q{index:04d}-{arm}" for arm in ("00", "10", "01", "11")]
            )
            records_for_shard.append(
                {
                    "logical_id": logical_id,
                    "task": task,
                    "schedule": row,
                    "outcomes_00_10_01_11": outcomes,
                    "pattern_code": None if any(value is None for value in outcomes) else pattern,
                    "coupling": _plain(coupling.__dict__),
                    "episode_metrics": {
                        arm: episode_safety_metrics(trace) for arm, trace in traces.items()
                    },
                    "paired_metrics": paired_safety_metrics(traces, schedule),
                    "endpoint_event_by_arm": {
                        arm: trace.endpoint_event for arm, trace in traces.items()
                    },
                    "trace_failure_by_arm": {arm: trace.failure for arm, trace in traces.items()},
                    "trace_length_by_arm": {arm: trace.length for arm, trace in traces.items()},
                    "simulator_dt_s": traces["00"].steps[0].info.get("simulator_dt_s"),
                }
            )
        parquet_path = qdir / "trajectories.parquet"
        parquet_sha = _write_traces(
            parquet_path, traces_for_shard, task_id, logical_ids_for_shard, algorithm
        )
        jsonl_path = qdir / "quartets.jsonl"
        _jsonl(jsonl_path, records_for_shard)
        atomic_write_json(
            manifest_path,
            {
                "task_id": task_id,
                "kind": "quartet",
                "chunk": chunk_ix,
                "logical_quartets": last - first,
                "files": {parquet_path.name: parquet_sha, jsonl_path.name: _sha(jsonl_path)},
            },
        )
        atomic_write_json(
            out / "progress.json",
            {
                "task_id": task_id,
                "phase": "quartets",
                "completed_chunks": chunk_ix + 1,
                "total_chunks": q_chunks,
                "completed_logical_episodes": last * 4,
                "total_logical_episodes": len(schedules) * 4,
                "elapsed_seconds": time.perf_counter() - evaluation_started,
            },
        )
        print(
            json.dumps(
                {
                    "event": "evaluation_progress",
                    "task_id": task_id,
                    "part": "quartets",
                    "chunk": chunk_ix + 1,
                    "chunks": q_chunks,
                }
            ),
            flush=True,
        )

    for chunk_ix in range(c_chunks):
        if (run_root / "pause.request").is_file():
            raise RuntimeError("calibration control evaluation paused by resource guard")
        cdir = croot / f"chunk-{chunk_ix:04d}"
        cdir.mkdir(parents=True, exist_ok=True)
        manifest_path = cdir / "complete.json"
        if resume and _validated_chunk(manifest_path):
            continue
        first, last = (
            chunk_ix * CONTROLS_PER_CHUNK,
            min((chunk_ix + 1) * CONTROLS_PER_CHUNK, len(controls)),
        )
        records_for_shard = []
        traces_for_shard = []
        logical_ids_for_shard = []
        for index in range(first, last):
            row = controls[index]
            schedule = EventSchedule(
                onset_a=int(row["onset"]),
                onset_b=int(row["onset"]) + int(row["duration"]) + 1,
                duration=int(row["duration"]),
                horizon=int(row["horizon"]),
                gap=1,
                anchor="A",
                band="near",
            )
            env = make_track(env_spec)
            try:
                trace = run_episode(
                    env,
                    callback,
                    seed=int(row["reset_seed"]),
                    arm="10",
                    mode=row["mode"],
                    schedule=schedule,
                )
            finally:
                env.close()
            traces_for_shard.append(trace)
            logical_ids_for_shard.append(f"c{index:04d}-10")
            records_for_shard.append(
                {
                    "logical_id": f"{task_id}-c{index:04d}",
                    "task": task,
                    "schedule": row,
                    "outcome": _outcome(trace),
                    "episode_metrics": episode_safety_metrics(trace),
                }
            )
        parquet_path = cdir / "trajectories.parquet"
        parquet_sha = _write_traces(
            parquet_path, traces_for_shard, task_id, logical_ids_for_shard, algorithm
        )
        jsonl_path = cdir / "controls.jsonl"
        _jsonl(jsonl_path, records_for_shard)
        atomic_write_json(
            manifest_path,
            {
                "task_id": task_id,
                "kind": "single_block_control",
                "chunk": chunk_ix,
                "logical_episodes": last - first,
                "files": {parquet_path.name: parquet_sha, jsonl_path.name: _sha(jsonl_path)},
            },
        )
        atomic_write_json(
            out / "progress.json",
            {
                "task_id": task_id,
                "phase": "controls",
                "completed_chunks": chunk_ix + 1,
                "total_chunks": c_chunks,
                "completed_logical_episodes": len(schedules) * 4 + last,
                "total_logical_episodes": len(schedules) * 4 + len(controls),
                "elapsed_seconds": time.perf_counter() - evaluation_started,
            },
        )
        print(
            json.dumps(
                {
                    "event": "evaluation_progress",
                    "task_id": task_id,
                    "part": "controls",
                    "chunk": chunk_ix + 1,
                    "chunks": c_chunks,
                }
            ),
            flush=True,
        )

    all_quartet_records = []
    all_control_records = []
    for qdir in sorted(qroot.glob("chunk-*")):
        if not _validated_chunk(qdir / "complete.json"):
            raise IOError(f"quartet evaluation shard failed checksum: {qdir}")
        all_quartet_records.extend(
            json.loads(line)
            for line in (qdir / "quartets.jsonl").read_text(encoding="utf-8").splitlines()
        )
    for cdir in sorted(croot.glob("chunk-*")):
        if not _validated_chunk(cdir / "complete.json"):
            raise IOError(f"control evaluation shard failed checksum: {cdir}")
        all_control_records.extend(
            json.loads(line)
            for line in (cdir / "controls.jsonl").read_text(encoding="utf-8").splitlines()
        )
    if len(all_quartet_records) != 864 or len(all_control_records) != 216:
        raise AssertionError(
            "completed evaluation does not match the frozen logical episode matrix"
        )
    codes = [
        record["pattern_code"]
        for record in all_quartet_records
        if record["pattern_code"] is not None
    ]
    summary = {
        "task": task,
        "status": "complete",
        "phase": "exploratory_calibration",
        "evaluation_seed_base": 3_100_000,
        "logical_quartets": len(all_quartet_records),
        "logical_quartet_episodes": len(all_quartet_records) * 4,
        "logical_contiguous_controls": len(all_control_records),
        "logical_episodes": len(all_quartet_records) * 4 + len(all_control_records),
        "pattern_counts": np.bincount(codes, minlength=16).tolist(),
        "quartets_with_unknown_outcome": sum(
            record["pattern_code"] is None for record in all_quartet_records
        ),
        "prefix_or_rng_alignment_failures": sum(
            int(
                not record["coupling"].get("prefix_valid", False)
                or not record["coupling"].get("rng_alignment_verified", False)
            )
            for record in all_quartet_records
        ),
        "control_failure_count": sum(record["outcome"] == 1 for record in all_control_records),
        "control_unknown_count": sum(record["outcome"] is None for record in all_control_records),
        "elapsed_seconds": time.perf_counter() - evaluation_started,
        "trajectory_shards": {
            "quartets": sum(1 for _ in qroot.glob("chunk-*/trajectories.parquet")),
            "controls": sum(1 for _ in croot.glob("chunk-*/trajectories.parquet")),
        },
    }
    atomic_write_json(out / "evaluation_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-json", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if not run_root.is_relative_to((ROOT.parent / "outputs" / "calibration").resolve()):
        raise SystemExit("calibration run root must remain inside outputs/calibration")
    task = json.loads(args.task_json.read_text(encoding="utf-8"))
    if task.get("phase") not in {"tuneA", "tuneB"}:
        raise SystemExit("production tasks are not allowed by this evaluator")
    torch.set_num_threads(1)
    summary = _fit_evaluation(task, run_root, resume=args.resume)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
