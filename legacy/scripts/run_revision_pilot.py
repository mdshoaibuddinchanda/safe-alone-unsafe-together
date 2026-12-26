"""Opt-in bounded feasibility pilot. Never runs on import."""

import argparse
import csv
import hashlib
import json
import os
import secrets
from pathlib import Path
import time
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/revision_pilot.json"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def jobs(config):
    for track, budgets in config["budgets"].items():
        for algorithm in ("PPO", "DQN"):
            for seed in config["training_seeds"]:
                for budget in budgets:
                    yield dict(
                        track=track,
                        algorithm=algorithm,
                        seed=seed,
                        steps=budget,
                        lr=config["learning_rates"][algorithm],
                    )


def validate(config):
    rows = list(jobs(config))
    assert len(rows) == 24 and len({tuple(r.values()) for r in rows}) == 24
    with (ROOT / "manifest/training.csv").open(newline="", encoding="utf-8") as f:
        old = {int(r["train_seed"]) for r in csv.DictReader(f)}
    fresh = set(config["training_seeds"]) | set(config["reset_seeds"])
    assert len(fresh) == len(config["training_seeds"]) + len(config["reset_seeds"])
    assert not old & fresh
    return rows


def job_id(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:20]


def frozen_hash():
    h = hashlib.sha256()
    paths = [ROOT / "pyproject.toml", ROOT / "uv.lock", ROOT / "manifest/training.csv"]
    paths += sorted((ROOT / "src").rglob("*.py"))
    paths += sorted((ROOT / "scripts").glob("*.py"))
    paths += sorted((ROOT / "configs").glob("*.json"))
    for p in paths:
        h.update(str(p.relative_to(ROOT)).replace("\\", "/").encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def trigger(track, observation):
    if track == "IB":
        return abs(float(observation[1])) >= 0.08
    if track == "LL":
        return float(observation[1]) <= 0.8 or float(observation[3]) <= -0.4
    raise ValueError(track)


def clean_reference(track, seed, act):
    from rl_safety.environments.tracks import make_track

    env = make_track(track)
    try:
        obs, _ = env.reset(seed=seed)
        onset = None
        fallback = True
        total = 0.0
        diagnostics = []
        action_counts = {}
        for t in range(env.track_spec.horizon):
            if onset is None and 4 <= t <= 20 and trigger(track, obs):
                onset = t
                fallback = False
            if t == 20 and onset is None:
                onset = 20
            if track == "LL":
                diagnostics.append(
                    [
                        float(obs[0]),
                        float(obs[1]),
                        float(obs[2]),
                        float(obs[3]),
                        float(obs[4]),
                        float(obs[5]),
                        bool(obs[6]),
                        bool(obs[7]),
                    ]
                )
            action = int(act(obs))
            action_counts[str(action)] = action_counts.get(str(action), 0) + 1
            obs, _, term, trunc, info = env.step(action)
            total += float(info.get("native_reward", 0))
            if term or trunc:
                break
        return {
            "onset": onset if onset is not None else 20,
            "fallback": fallback,
            "length": t + 1,
            "native_return": total,
            "task_success": bool(info.get("task_success", False)),
            "landing_success": info.get("landing_success"),
            "failure_reason": info.get("failure_reason"),
            "terminated": bool(term),
            "truncated": bool(trunc),
            "action_counts": action_counts,
            "ll_observation_diagnostics": diagnostics,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize", action="store_true")
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows = validate(config)
    if not args.authorize:
        print(json.dumps({"fits": len(rows), "jobs": rows}, indent=2))
        return
    if args.worker is None:
        import subprocess

        root = ROOT.parent / "outputs/revision_pilot"
        root.mkdir(parents=True, exist_ok=True)
        lock = root / "supervisor.lock"
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        try:
            deadline_path = root / "deadline.json"
            if not deadline_path.exists():
                atomic_json(
                    deadline_path,
                    {"unix_deadline": time.time() + 86400, "code_config_sha256": frozen_hash()},
                )
            state = json.loads(deadline_path.read_text())
            if state["code_config_sha256"] != frozen_hash():
                raise RuntimeError("Frozen pilot code/config changed")
            deadline = state["unix_deadline"]
            token = secrets.token_hex(32)
            os.environ["REVISION_PILOT_TOKEN"] = token
            atomic_json(root / "worker_token.json", {"token": token})
            for i, job in enumerate(rows):
                if (root / job_id(job) / "complete.json").exists():
                    continue
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError("24-hour pilot deadline exceeded")
                subprocess.run(
                    [os.sys.executable, __file__, "--authorize", "--worker", str(i)],
                    check=True,
                    timeout=remaining,
                )
        finally:
            lock.unlink()
            (root / "worker_token.json").unlink(missing_ok=True)
        return
    root = ROOT.parent / "outputs/revision_pilot"
    state = json.loads((root / "deadline.json").read_text())
    token = json.loads((root / "worker_token.json").read_text())["token"]
    if (
        not (root / "supervisor.lock").exists()
        or not secrets.compare_digest(token, os.environ.get("REVISION_PILOT_TOKEN", ""))
        or state["code_config_sha256"] != frozen_hash()
        or time.time() >= state["unix_deadline"]
    ):
        raise RuntimeError("Invalid supervisor authorization or frozen protocol")
    run_worker(rows[args.worker], config)


def run_worker(job, config):
    import torch
    from rl_safety.training import train_policy
    from rl_safety.environments.tracks import make_track
    from rl_safety.evaluation.clean import make_deterministic_policy
    from rl_safety.counterfactual import run_quartet
    from rl_safety.counterfactual.mujoco_snapshot import run_snapshot_quartet
    from rl_safety.disturbances import EventSchedule
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location(
        "evaluate_calibration_fit", ROOT / "scripts/evaluate_calibration_fit.py"
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(1)
    out = ROOT.parent / "outputs/revision_pilot" / job_id(job)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    checkpoint = out / "policy.pt"
    task = {"track": job["track"], "algorithm": job["algorithm"], "train_seed": str(job["seed"])}
    start = time.perf_counter()
    if not checkpoint.exists():
        started = out / "training_started.json"
        if started.exists():
            raise RuntimeError("Interrupted training cannot be silently repeated")
        atomic_json(started, {"job": job, "started_unix": time.time()})
        result = train_policy(
            job["track"],
            job["algorithm"],
            seed=job["seed"],
            total_steps=job["steps"],
            learning_rate=job["lr"],
            device="cpu",
            threads=1,
        )
        tmp = out / "policy.tmp"
        torch.save({"policy": result.policy_state}, tmp)
        os.replace(tmp, checkpoint)
        atomic_json(
            out / "training.json",
            {
                "job": job,
                "steps": result.steps,
                "returns": list(result.episode_returns),
                "lengths": list(result.episode_lengths),
                "elapsed_s": result.elapsed_s,
            },
        )
    eval_start = time.perf_counter()
    policy, _ = mod._load_policy(task, checkpoint)
    env = make_track(job["track"])
    try:
        act = make_deterministic_policy(policy, env)
        horizon = env.track_spec.horizon
        duration = config["duration"][job["track"]]
        records = []
        clean = {}
        for index, seed in enumerate(config["reset_seeds"]):
            reference = clean_reference(job["track"], seed, act)
            clean[str(seed)] = reference
            for design, anchor in (("fixed", "A"), ("fixed", "B"), ("phase", "A")):
                for band, gap in (("near", 1 + index % 6), ("far", 19 + index % 6)):
                    fixed = (4, 12, 20)[(index // 6) % 3]
                    if anchor == "B":
                        fixed += 25 + duration
                    if design == "phase":
                        fixed = reference["onset"]
                    schedule = EventSchedule.from_anchor(
                        anchor=anchor,
                        fixed_onset=fixed,
                        gap=gap,
                        duration=duration,
                        horizon=horizon,
                        band=band,
                    )
                    evaluate = run_snapshot_quartet if job["track"] == "IB" else run_quartet
                    traces, coupling = evaluate(
                        lambda: make_track(job["track"]),
                        act,
                        seed=seed,
                        mode="hold",
                        schedule=schedule,
                        strict_coupling=False,
                    )
                    arms = {}
                    for arm, trace in traces.items():
                        arms[arm] = {
                            "failure": trace.failure,
                            "reason": trace.failure_reason,
                            "task_success": trace.task_success,
                            "landing_success": trace.landing_success,
                            "endpoint": trace.endpoint_event,
                            "valid": trace.valid,
                            "ll_final_observation": (
                                trace.steps[-1].next_observation.tolist()
                                if job["track"] == "LL" and trace.steps
                                else None
                            ),
                            "length": trace.length,
                            "a_steps": sum(s.event_a_active for s in trace.steps),
                            "b_steps": sum(s.event_b_active for s in trace.steps),
                        }
                    records.append(
                        {
                            "seed": seed,
                            "design": design,
                            "phase_fallback": reference["fallback"] if design == "phase" else None,
                            "schedule": asdict(schedule),
                            "arms": arms,
                            "integration_snapshot_used": job["track"] == "IB",
                            "coupling": asdict(coupling),
                        }
                    )
        atomic_json(out / "clean.json", clean)
        atomic_json(out / "outcomes.json", records)
        atomic_json(
            out / "complete.json",
            {
                "job": job,
                "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "quartets": len(records),
                "evaluation_and_load_s": time.perf_counter() - eval_start,
                "worker_total_s": time.perf_counter() - start,
                "timing_schema": 2,
            },
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
