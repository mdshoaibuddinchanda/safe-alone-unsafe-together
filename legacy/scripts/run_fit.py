"""Run one manifest fit after explicit phase authorization; never batches fits."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket

import torch

from rl_safety.checkpointing.atomic import save_checkpoint, verify_checkpoint
from rl_safety.storage.atomic import atomic_write_json
from rl_safety.storage.journal import ExperimentJournal
from rl_safety.scheduling.manifest import TRACKS
from rl_safety.training import train_policy

ROOT = Path(__file__).resolve().parents[1]


def _validate_completed_artifacts(
    completion: dict,
    job: dict,
    experiment_hash: str,
    outputs_root: Path,
) -> None:
    """Fail closed if a journal-complete task lost or changed its artifacts."""
    summary_path = Path(completion.get("summary_path", "")).resolve()
    checkpoint_path = Path(completion.get("checkpoint_path", "")).resolve()
    outputs_root = outputs_root.resolve()
    if not summary_path.is_relative_to(outputs_root) or not checkpoint_path.is_relative_to(
        outputs_root
    ):
        raise ValueError("completion artifact path lies outside the project outputs directory")
    if not summary_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("completed task summary or checkpoint is missing")
    expected_sha = completion.get("checkpoint_sha256")
    if not isinstance(expected_sha, str) or not verify_checkpoint(checkpoint_path, expected_sha):
        raise ValueError("completed final checkpoint hash or deserialization validation failed")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("task") != job
        or summary.get("experiment_hash") != experiment_hash
        or int(summary.get("steps", -1)) != int(completion.get("steps", -2))
    ):
        raise ValueError(
            "completed task summary does not match journal task identity and step count"
        )
    pointer = json.loads((checkpoint_path.parent / "latest.json").read_text(encoding="utf-8"))
    if (
        pointer.get("path") != checkpoint_path.name
        or pointer.get("sha256") != expected_sha
        or pointer.get("resumable") is not False
    ):
        raise ValueError("latest checkpoint pointer does not identify the verified final artifact")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True, help="exact id from manifest/training.csv")
    parser.add_argument("--phase", required=True, choices=("tuneA", "tuneB"))
    parser.add_argument(
        "--authorization", required=True, choices=("START CALIBRATION", "START PRODUCTION")
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        help="isolated run output/journal root (must be inside project outputs)",
    )
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args()

    if args.phase == "main":
        raise SystemExit("Production is disabled in this release.")
    expected_auth = "START PRODUCTION" if args.phase == "main" else "START CALIBRATION"
    if args.authorization != expected_auth:
        raise SystemExit(f'phase {args.phase} requires --authorization "{expected_auth}"')
    selection_sha256 = None
    if args.phase == "main":
        selection_path = ROOT / "configs" / "hyperparameter_selection.json"
        if not selection_path.is_file():
            raise SystemExit("production is locked until calibration selection is documented")
        selection_sha256 = hashlib.sha256(selection_path.read_bytes()).hexdigest()
        selections = json.loads(selection_path.read_text(encoding="utf-8")).get(
            "selection_by_cell", {}
        )

    with (ROOT / "manifest" / "training.csv").open(encoding="utf-8", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["id"] == args.task_id]
    if len(matches) != 1 or matches[0]["phase"] != args.phase:
        raise SystemExit("task id and authorized phase do not match the frozen manifest")
    job = matches[0]
    if job["algorithm"] not in {"PPO", "DQN", "SAC"}:
        raise SystemExit(f"unsupported manifest algorithm {job['algorithm']}")
    if args.phase == "tuneA":
        learning_rate = 3e-4
    elif args.phase == "tuneB":
        learning_rate = 1e-4
    else:
        key = f"{job['track']}::{job['algorithm']}"
        choice = selections.get(key, {}).get("selected_candidate")
        if choice not in {"A", "B"}:
            raise SystemExit(f"missing valid calibration selection for {key}")
        learning_rate = 3e-4 if choice == "A" else 1e-4

    outputs_root = args.run_root.resolve() if args.run_root else (ROOT.parent / "outputs").resolve()
    if not outputs_root.is_relative_to((ROOT.parent / "outputs").resolve()):
        raise SystemExit("run root must remain inside this project's outputs directory")
    out = outputs_root / args.phase / job["track"] / job["algorithm"] / args.task_id
    out.mkdir(parents=True, exist_ok=True)
    owner = f"{socket.gethostname()}:{os.getpid()}"
    journal_path = (
        outputs_root / "task_journal.sqlite"
        if args.run_root
        else outputs_root / "experiment_journal.sqlite"
    )
    journal = ExperimentJournal(journal_path, max_attempts=2)
    task_payload = json.dumps(
        {"job": job, "learning_rate": learning_rate, "selection_sha256": selection_sha256},
        sort_keys=True,
    )
    experiment_hash = hashlib.sha256(
        (task_payload + hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()).encode()
    ).hexdigest()
    journal.add_task(args.task_id, experiment_hash, args.phase, task_payload)
    journal.recover_stale_leases(stale_after_s=600, phase=args.phase)
    task_status = journal.connection.execute(
        "SELECT status,attempt,completion_json FROM tasks WHERE task_id=?", (args.task_id,)
    ).fetchone()
    if task_status["status"] == "complete":
        try:
            completion = json.loads(task_status["completion_json"] or "{}")
            _validate_completed_artifacts(completion, job, experiment_hash, outputs_root)
        except Exception as exc:
            journal.invalidate_complete(
                args.task_id,
                f"completed_artifact_validation_failed: {type(exc).__name__}: {exc}",
            )
            journal.close()
            raise SystemExit(f"completed task artifacts failed revalidation: {exc}") from exc
        journal.close()
        print(f"Task {args.task_id} is already complete and validated")
        return 0
    if task_status["status"] == "failed":
        journal.retry_failed(args.task_id)
        task_status = journal.connection.execute(
            "SELECT status,attempt FROM tasks WHERE task_id=?", (args.task_id,)
        ).fetchone()
    if task_status["status"] != "queued":
        journal.close()
        raise SystemExit(f"task cannot be claimed while status={task_status['status']}")
    resume = None
    if args.resume_checkpoint:
        checkpoint_path = args.resume_checkpoint.resolve()
        pointer_sha256 = None
        if checkpoint_path.suffix.lower() == ".json":
            pointer = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if not pointer.get("resumable"):
                raise SystemExit(
                    "latest pointer refers to a completed policy, not a resumable checkpoint"
                )
            pointer_sha256 = pointer.get("sha256")
            checkpoint_path = (checkpoint_path.parent / pointer["path"]).resolve()
            if checkpoint_path.parent != args.resume_checkpoint.resolve().parent:
                raise SystemExit(
                    "latest pointer must reference a checkpoint in the same task directory"
                )
        if not checkpoint_path.is_relative_to(outputs_root):
            raise SystemExit("resume checkpoints must be inside this project's outputs directory")
        integrity_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".integrity.json")
        if not integrity_path.is_file():
            raise SystemExit("resume checkpoint integrity record is missing")
        expected_sha256 = json.loads(integrity_path.read_text(encoding="utf-8"))["sha256"]
        if pointer_sha256 is not None and pointer_sha256 != expected_sha256:
            raise SystemExit("latest pointer checksum differs from checkpoint integrity record")
        if not verify_checkpoint(checkpoint_path, expected_sha256):
            raise SystemExit("resume checkpoint hash or deserialization validation failed")
        resume = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (
            resume.get("task") != job
            or float(resume.get("selected_learning_rate", -1)) != learning_rate
            or resume.get("selection_sha256") != selection_sha256
        ):
            raise SystemExit("resume checkpoint does not match this manifest task/configuration")

    def checkpoint(step: int, state: dict) -> None:
        value = {
            "task": job,
            "phase": args.phase,
            "selected_learning_rate": learning_rate,
            "selection_sha256": selection_sha256,
            **state,
        }
        path = out / f"checkpoint-{step:09d}.pt"
        metadata = save_checkpoint(path, value)
        atomic_write_json(str(path) + ".integrity.json", metadata)
        journal.record_checkpoint(
            args.task_id, owner, str(path), metadata["sha256"], step, verified=True
        )
        atomic_write_json(
            out / "latest.json",
            {"path": path.name, "sha256": metadata["sha256"], "step": step, "resumable": True},
        )

    total_steps = int(job["steps"])

    def heartbeat(step: int) -> None:
        journal.heartbeat(args.task_id, owner)
        if args.run_root:
            atomic_write_json(
                out / "training_progress.json",
                {
                    "run_id": outputs_root.name,
                    "status": "running",
                    "phase": "training",
                    "task_id": args.task_id,
                    "track": job["track"],
                    "algorithm": job["algorithm"],
                    "task_step": int(step),
                    "task_total_steps": total_steps,
                    "task_fraction": float(step / total_steps),
                    "worker_pid": os.getpid(),
                    "heartbeat_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            if (outputs_root / "pause.request").exists():
                raise RuntimeError("calibration paused at progress boundary by resource guard")

    track_index = [t.code for t in TRACKS].index(job["track"])
    reset_base = 3_100_000 if args.phase != "main" else 4_100_000
    rep = int(job["rep"])
    evaluation_seeds = tuple(reset_base + track_index * 100_000 + rep * 100 + r for r in range(36))

    journal.claim(args.task_id, owner)
    try:
        result = train_policy(
            job["track"],
            job["algorithm"],
            seed=int(job["train_seed"]),
            total_steps=int(job["steps"]),
            learning_rate=learning_rate,
            checkpoint_callback=checkpoint,
            resume_state=resume,
            evaluation_reset_seeds=evaluation_seeds,
            progress_callback=heartbeat,
        )
        final_meta = save_checkpoint(
            out / "final_policy.pt",
            {
                "task": job,
                "phase": args.phase,
                "selected_learning_rate": learning_rate,
                "selection_sha256": selection_sha256,
                "policy": result.policy_state,
                "effective_config": result.effective_config,
                "training_metrics": result.training_metrics,
            },
        )
        atomic_write_json(str(out / "final_policy.pt") + ".integrity.json", final_meta)
        journal.record_checkpoint(
            args.task_id,
            owner,
            str(out / "final_policy.pt"),
            final_meta["sha256"],
            result.steps,
            verified=True,
        )
        atomic_write_json(
            out / "latest.json",
            {
                "path": "final_policy.pt",
                "sha256": final_meta["sha256"],
                "step": result.steps,
                "resumable": False,
                "status": "training_complete",
            },
        )
        summary = {
            "task": job,
            "algorithm": result.algorithm,
            "track": result.track,
            "seed": result.seed,
            "steps": result.steps,
            "episodes": result.episodes,
            "episode_returns": result.episode_returns,
            "episode_lengths": result.episode_lengths,
            "terminated_episodes": result.terminated_episodes,
            "truncated_episodes": result.truncated_episodes,
            "update_count": result.update_count,
            "elapsed_s": result.elapsed_s,
            "clean_evaluation": None
            if result.clean_evaluation is None
            else {
                "reset_seeds": result.clean_evaluation.reset_seeds,
                "completed": result.clean_evaluation.completed,
                "completion_rate": result.clean_evaluation.completion_rate,
                "native_returns": result.clean_evaluation.native_returns,
                "mean_native_return": result.clean_evaluation.mean_native_return,
                "lengths": result.clean_evaluation.lengths,
            },
            "effective_config": result.effective_config,
            "performance_metrics": result.performance_metrics,
            "selection_sha256": selection_sha256,
            "experiment_hash": experiment_hash,
            "training_metrics": result.training_metrics,
            "checkpoint_resume_status": "episode-boundary reset replay with observation hash/value verification",
        }
        atomic_write_json(out / "training_summary.json", summary)
        if not verify_checkpoint(out / "final_policy.pt", final_meta["sha256"]):
            raise IOError(
                "final checkpoint failed post-publication checksum or deserialization validation"
            )
        journal.finish(
            args.task_id,
            owner,
            {
                "summary_path": str(out / "training_summary.json"),
                "checkpoint_path": str(out / "final_policy.pt"),
                "checkpoint_sha256": final_meta["sha256"],
                "steps": result.steps,
                "experiment_hash": experiment_hash,
            },
            validated=True,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except BaseException as exc:
        try:
            journal.fail(args.task_id, owner, f"{type(exc).__name__}: {exc}", retry=True)
        except ValueError:
            # The task may already be complete or the lease may have been recovered.
            pass
        raise
    finally:
        journal.close()


if __name__ == "__main__":
    raise SystemExit(main())
