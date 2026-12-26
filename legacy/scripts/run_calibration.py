"""Persistent, resumable supervisor for the authorized 84-fit tuneA/tuneB run."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import psutil

from rl_safety.provenance.git import collect_git_provenance
from rl_safety.scheduling.manifest import (
    TRACKS,
    schedule_rows,
    verify_baseline,
    verify_existing_training_csv,
)
from rl_safety.storage.atomic import atomic_write_json
from rl_safety.storage.journal import ExperimentJournal
from rl_safety.telemetry.snapshot import sample_gpu

ROOT = Path(__file__).resolve().parents[1]
CAL_ROOT = (ROOT.parent / "outputs" / "calibration").resolve()
MIN_RAM_BYTES = 6 * 1024**3
RESUME_RAM_BYTES = 8 * 1024**3
MIN_DISK_BYTES = 64 * 1024**3
RESUME_DISK_BYTES = 80 * 1024**3
CPU_PAUSE_PCT = 90.0
CPU_RESUME_PCT = 75.0


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validated_chunk(manifest_path: Path) -> bool:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            path = manifest_path.parent / name
            if not path.is_file() or _sha(path) != expected:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _tree_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _resource_snapshot(worker_pid: int | None = None, *, with_gpu: bool = False) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(CAL_ROOT))
    cpu = psutil.cpu_percent(interval=None)
    worker = None
    if worker_pid:
        try:
            root = psutil.Process(worker_pid)
            descendants = [root, *root.children(recursive=True)]
            worker = {
                "pid": worker_pid,
                "process_count": len(descendants),
                "tree_rss_bytes": sum(
                    proc.memory_info().rss for proc in descendants if proc.is_running()
                ),
                "tree_cpu_seconds": sum(
                    proc.cpu_times().user + proc.cpu_times().system
                    for proc in descendants
                    if proc.is_running()
                ),
            }
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            worker = {"pid": worker_pid, "available": False}
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "cpu_utilization_pct": cpu,
        "ram_total_bytes": vm.total,
        "ram_available_bytes": vm.available,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "gpu_policy": "CPU only; never request CUDA in this run",
        "gpu_whole_device": sample_gpu() if with_gpu else None,
        "worker_tree": worker,
    }


def _copy_batch_l_archive(run_root: Path) -> None:
    archive = run_root / "batch_l_reports"
    sums = archive / "SHA256SUMS"
    if not sums.is_file():
        raise FileNotFoundError(f"Batch L checksum archive is missing: {sums}")
    for line in sums.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = archive / name
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"Batch L report archive checksum mismatch: {name}")


def _manifest_rows() -> tuple[list[dict[str, str]], dict[str, int]]:
    counts = verify_baseline()
    manifest_path = ROOT / "manifest" / "training.csv"
    verify_existing_training_csv(manifest_path)
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["phase"] in {"tuneA", "tuneB"}]
    if len(rows) != 84 or any(row["phase"] == "main" for row in rows):
        raise ValueError("calibration scope must be exactly the 84 tuneA/tuneB manifest rows")
    if sum(int(row["steps"]) for row in rows) != 9_043_968:
        raise ValueError("calibration transition budget differs from the authorized matrix")
    schedule_count = sum(
        len(
            list(
                schedule_rows(
                    TRACKS[[t.code for t in TRACKS].index(row["track"])],
                    int(row["rep"]),
                    development=True,
                )
            )
        )
        for row in rows
    )
    if schedule_count != 84 * 864:
        raise ValueError("calibration schedule matrix differs from the frozen 864 quartets per fit")
    return rows, counts


def _source_hashes() -> dict[str, str]:
    fixed = [
        ROOT / "RL_Safety_Protocol.md",
        ROOT / "uv.lock",
        ROOT / "manifest" / "training.csv",
        ROOT / "scripts" / "verify_manifest.py",
        ROOT / "scripts" / "run_fit.py",
        ROOT / "scripts" / "run_calibration.py",
        ROOT / "scripts" / "evaluate_calibration_fit.py",
        ROOT / "scripts" / "finalize_calibration.py",
    ]
    fixed.extend(sorted((ROOT / "src").rglob("*.py")))
    return {path.relative_to(ROOT).as_posix(): _sha(path) for path in fixed if path.is_file()}


def _write_run_config(
    run_root: Path, run_id: str, tasks: list[dict[str, str]], counts: dict[str, int]
) -> None:
    verify = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_manifest.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if verify.returncode:
        raise RuntimeError(f"manifest/reference preflight failed: {verify.stdout}\n{verify.stderr}")
    git = collect_git_provenance(ROOT)
    env_verification = ROOT / "reports" / "environment_verification.json"
    packages = (
        json.loads(env_verification.read_text(encoding="utf-8"))
        if env_verification.is_file()
        else {}
    )
    configuration = {
        "run_id": run_id,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "exploratory_calibration_only",
        "authorization": "START CALIBRATION",
        "git": git,
        "manifest_sha256": _sha(ROOT / "manifest" / "training.csv"),
        "batch_l_report_archive_manifest_sha256": None,
        "reference_checksum_count": 0,
        "reference_verification_stdout": verify.stdout.strip(),
        "manifest_counts": counts,
        "calibration_fit_count": len(tasks),
        "training_transitions": sum(int(row["steps"]) for row in tasks),
        "logical_quartets": len(tasks) * 864,
        "logical_episodes": len(tasks) * 3_672,
        "evaluation_logical_episodes": 308_448,
        "training_candidates": {"tuneA": {"learning_rate": 3e-4}, "tuneB": {"learning_rate": 1e-4}},
        "algorithm_configurations": "frozen defaults in src/rl_safety/algorithms; manifest task track/algorithm/steps/seeds",
        "tasks": tasks,
        "evaluation": {
            "development_reset_seed_base": 3_100_000,
            "quartets_per_fit": 864,
            "episodes_per_quartet": 4,
            "single_contiguous_controls_per_fit": 216,
            "modes": ["hold", "lag1", "freeze_obs"],
            "output_label": "exploratory_calibration",
        },
        "execution": {
            "workers": 1,
            "torch_threads": 1,
            "device": "cpu",
            "min_available_ram_bytes": MIN_RAM_BYTES,
            "min_free_disk_bytes": MIN_DISK_BYTES,
            "checkpoint_layout": "per-fit atomic checkpoint/latest.json under this run root",
            "resume_layout": "same per-fit latest.json plus .integrity.json checksum",
        },
        "preexisting_outputs": {
            "calibration_entries": sorted(
                path.name
                for path in (ROOT.parent / "outputs" / "calibration").iterdir()
                if path.name != run_root.name
            ),
            "shared_experiment_journal_exists": (
                ROOT.parent / "outputs" / "experiment_journal.sqlite"
            ).exists(),
            "shared_checkpoint_files": sum(
                1 for _ in (ROOT.parent / "outputs" / "checkpoints").rglob("*.pt")
            ),
            "run_specific_journal_exists": (run_root / "task_journal.sqlite").exists(),
        },
        "environment": packages,
        "initial_resource_snapshot": _resource_snapshot(with_gpu=True),
        "source_sha256": _source_hashes(),
        "production": "unauthorized; no main rows may be executed",
    }
    atomic_write_json(run_root / "run_configuration.json", configuration)
    (run_root / "preflight_manifest.txt").write_text(verify.stdout, encoding="utf-8")
    verification_copy = run_root / "environment_verification.json"
    if env_verification.is_file():
        verification_copy.write_bytes(env_verification.read_bytes())
    (run_root / "RESUME.md").write_text(
        "# Calibration supervisor resume\n\n"
        "Run from the project root with the isolated environment:\n\n"
        f"`$env:PYTHONPATH='src'; .venv\\Scripts\\python.exe scripts\\run_calibration.py --run-id {run_id}`\n\n"
        "The supervisor revalidates completed artifacts, resumes checkpointed training, and skips checksum-valid evaluation shards.\n",
        encoding="utf-8",
    )
    atomic_write_json(run_root / "failure_summary.json", {"failures": []})
    atomic_write_json(
        run_root / "resource_summary.json",
        {
            "sample_interval_seconds": 60,
            "samples": [_resource_snapshot(with_gpu=True)],
            "disk_bytes_in_run": _tree_bytes(run_root),
        },
    )
    atomic_write_json(
        run_root / "live_progress.json",
        {
            "run_id": run_id,
            "status": "preflight_complete",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "fit_total": len(tasks),
            "planned_training_transitions": 9_043_968,
            "planned_logical_evaluation_episodes": 308_448,
            "production": "unauthorized",
        },
    )


class SupervisorLock:
    def __init__(self, path: Path):
        import msvcrt

        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a+b")
        self.stream.seek(0)
        if self.stream.read(1) == b"":
            self.stream.seek(0)
            self.stream.write(b"\0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.stream.close()
            raise RuntimeError("another supervisor already owns this calibration run")

    def close(self) -> None:
        import msvcrt

        self.stream.seek(0)
        try:
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.stream.close()


class CalibrationSupervisor:
    def __init__(self, run_root: Path, run_id: str, tasks: list[dict[str, str]]):
        self.run_root, self.run_id, self.tasks = run_root, run_id, tasks
        self.logs = run_root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.last_sample = 0.0
        self.samples: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []
        self.started = time.time()
        self.lock = SupervisorLock(run_root / ".supervisor.lock")
        self.journal = ExperimentJournal(run_root / "task_journal.sqlite", max_attempts=2)
        # Pre-register the manifest fits with the exact payload/hash convention
        # used by run_fit.py so the supervisor and child share one journal.
        lock_sha = _sha(ROOT / "uv.lock")
        for task in tasks:
            learning_rate = 3e-4 if task["phase"] == "tuneA" else 1e-4
            payload = json.dumps(
                {"job": task, "learning_rate": learning_rate, "selection_sha256": None},
                sort_keys=True,
            )
            experiment_hash = hashlib.sha256((payload + lock_sha).encode()).hexdigest()
            self.journal.add_task(task["id"], experiment_hash, task["phase"], payload)
        prior_failures = self.run_root / "failure_summary.json"
        if prior_failures.is_file():
            try:
                self.failures = json.loads(prior_failures.read_text(encoding="utf-8")).get(
                    "failures", []
                )
            except (OSError, ValueError, TypeError):
                self.failures = []
        self.last_disk_scan = 0.0
        self.run_bytes = _tree_bytes(run_root)

    def _counts(self) -> dict[str, int]:
        fit_rows = self.journal.connection.execute(
            "SELECT status,COUNT(*) AS n FROM tasks WHERE phase IN ('tuneA','tuneB') GROUP BY status"
        ).fetchall()
        fit = {str(row["status"]): int(row["n"]) for row in fit_rows}
        ev = self.journal.connection.execute(
            "SELECT status,COUNT(*) AS n FROM tasks WHERE phase='calibration_eval' GROUP BY status"
        ).fetchall()
        eval_counts = {str(row["status"]): int(row["n"]) for row in ev}
        return {
            "fit_complete": fit.get("complete", 0),
            "fit_failed": fit.get("failed", 0),
            "fit_queued": fit.get("queued", 0),
            "fit_running": fit.get("running", 0),
            "evaluation_complete": eval_counts.get("complete", 0),
            "evaluation_failed": eval_counts.get("failed", 0),
            "evaluation_queued": eval_counts.get("queued", 0),
            "evaluation_running": eval_counts.get("running", 0),
        }

    def _write_progress(
        self,
        status: str,
        *,
        task: dict[str, str] | None = None,
        child_pid: int | None = None,
        stage: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        if detail is None and task is not None:
            training_progress = (
                self.run_root
                / task["phase"]
                / task["track"]
                / task["algorithm"]
                / task["id"]
                / "training_progress.json"
            )
            evaluation_progress = (
                self.run_root
                / "evaluation"
                / task["track"]
                / task["algorithm"]
                / task["id"]
                / "progress.json"
            )
            for candidate in (training_progress, evaluation_progress):
                if candidate.is_file():
                    try:
                        detail = json.loads(candidate.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        detail = None
                    if detail is not None:
                        break
        if now - self.last_sample >= 60 or not self.samples:
            self.samples.append(_resource_snapshot(child_pid, with_gpu=True))
            self.last_sample = now
            if now - self.last_disk_scan >= 300 or not self.run_bytes:
                self.run_bytes = _tree_bytes(self.run_root)
                self.last_disk_scan = now
            atomic_write_json(
                self.run_root / "resource_summary.json",
                {
                    "run_id": self.run_id,
                    "sample_interval_seconds": 60,
                    "samples": self.samples,
                    "disk_bytes_in_run": self.run_bytes,
                },
            )
        progress = {
            "run_id": self.run_id,
            "status": status,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": now - self.started,
            "counts": self._counts(),
            "fit_total": len(self.tasks),
            "evaluation_logical_episode_target": 308_448,
            "current_task": task,
            "current_stage": stage,
            "worker_pid": child_pid,
            "resource": _resource_snapshot(child_pid),
            "detail": detail or {},
        }
        atomic_write_json(self.run_root / "live_progress.json", progress)
        atomic_write_json(self.run_root / "failure_summary.json", {"failures": self.failures})
        return progress

    def _pause_needed(self) -> tuple[bool, dict[str, Any]]:
        sample = _resource_snapshot()
        bad = (
            sample["ram_available_bytes"] < MIN_RAM_BYTES
            or sample["disk_free_bytes"] < MIN_DISK_BYTES
            or sample["cpu_utilization_pct"] >= CPU_PAUSE_PCT
        )
        return bad, sample

    def _wait_for_resources(self, task: dict[str, str] | None) -> None:
        pause_file = self.run_root / "pause.request"
        while True:
            sample = _resource_snapshot()
            if pause_file.exists():
                bad = (
                    sample["ram_available_bytes"] < RESUME_RAM_BYTES
                    or sample["disk_free_bytes"] < RESUME_DISK_BYTES
                    or sample["cpu_utilization_pct"] >= CPU_RESUME_PCT
                )
            else:
                bad = (
                    sample["ram_available_bytes"] < MIN_RAM_BYTES
                    or sample["disk_free_bytes"] < MIN_DISK_BYTES
                    or sample["cpu_utilization_pct"] >= CPU_PAUSE_PCT
                )
            if not bad:
                pause_file.unlink(missing_ok=True)
                return
            atomic_write_json(
                pause_file,
                {
                    "requested_utc": datetime.now(timezone.utc).isoformat(),
                    "reason": "RAM/disk/CPU resource guard",
                    "snapshot": sample,
                },
            )
            self._write_progress("paused_resource_guard", task=task, detail=sample)
            time.sleep(30)

    def _run_child(self, args: list[str], *, task: dict[str, str], stage: str) -> int:
        logbase = self.logs / f"{task['id']}-{stage}"
        with (
            logbase.with_suffix(".stdout.log").open("ab") as stdout,
            logbase.with_suffix(".stderr.log").open("ab") as stderr,
        ):
            child = subprocess.Popen(
                args,
                cwd=ROOT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                },
                stdout=stdout,
                stderr=stderr,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            while child.poll() is None:
                self._wait_for_resources(task)
                self._write_progress("running", task=task, child_pid=child.pid, stage=stage)
                time.sleep(10)
            return int(child.returncode or 0)

    def _fit(self, task: dict[str, str]) -> bool:
        phase = task["phase"]
        while True:
            row = self.journal.connection.execute(
                "SELECT status,attempt,owner FROM tasks WHERE task_id=?", (task["id"],)
            ).fetchone()
            if row is not None and row["status"] == "complete":
                args = [
                    sys.executable,
                    str(ROOT / "scripts" / "run_fit.py"),
                    "--task-id",
                    task["id"],
                    "--phase",
                    phase,
                    "--authorization",
                    "START CALIBRATION",
                    "--run-root",
                    str(self.run_root),
                ]
                rc = self._run_child(args, task=task, stage="training_revalidation")
                return rc == 0
            if row is not None and row["status"] == "failed":
                if int(row["attempt"]) >= 2:
                    return False
                self.journal.retry_failed(task["id"])
                continue
            if row is not None and row["status"] == "running":
                owner = str(row["owner"] or "")
                try:
                    pid = int(owner.rsplit(":", 1)[-1])
                    process = psutil.Process(pid)
                    cmdline = " ".join(process.cmdline())
                    active_fit = (
                        process.is_running() and "run_fit.py" in cmdline and task["id"] in cmdline
                    )
                except (ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
                    active_fit = False
                    pid = None
                if active_fit:
                    while process.is_running():
                        current = self.journal.connection.execute(
                            "SELECT status FROM tasks WHERE task_id=?", (task["id"],)
                        ).fetchone()["status"]
                        if current != "running":
                            break
                        self._write_progress(
                            "running", task=task, child_pid=pid, stage="training_attached"
                        )
                        time.sleep(10)
                    continue
                self.journal.recover_stale_leases(stale_after_s=1.0, phase=phase)
                continue
            args = [
                sys.executable,
                str(ROOT / "scripts" / "run_fit.py"),
                "--task-id",
                task["id"],
                "--phase",
                phase,
                "--authorization",
                "START CALIBRATION",
                "--run-root",
                str(self.run_root),
            ]
            pointer = (
                self.run_root
                / phase
                / task["track"]
                / task["algorithm"]
                / task["id"]
                / "latest.json"
            )
            if row is not None and row["status"] == "queued" and pointer.is_file():
                try:
                    if json.loads(pointer.read_text(encoding="utf-8")).get("resumable"):
                        args.extend(["--resume-checkpoint", str(pointer)])
                except (OSError, ValueError):
                    pass
            rc = self._run_child(args, task=task, stage="training")
            status = self.journal.connection.execute(
                "SELECT status FROM tasks WHERE task_id=?", (task["id"],)
            ).fetchone()["status"]
            if rc == 0 and status == "complete":
                continue
            self.failures.append(
                {
                    "task_id": task["id"],
                    "stage": "training",
                    "exit_code": rc,
                    "journal_status": status,
                    "utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            if status in {"queued", "failed"}:
                continue
            return False

    def _evaluation(self, task: dict[str, str]) -> bool:
        evaluator_sha = _sha(ROOT / "scripts" / "evaluate_calibration_fit.py")
        eval_id = "eval-" + task["id"] + "-" + evaluator_sha[:12]
        fit_dir = self.run_root / task["phase"] / task["track"] / task["algorithm"] / task["id"]
        checkpoint = fit_dir / "final_policy.pt"
        payload = {
            "task": task,
            "checkpoint_sha256": _sha(checkpoint),
            "evaluator_sha256": evaluator_sha,
        }
        exp_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self.journal.add_task(
            eval_id, exp_hash, "calibration_eval", json.dumps(payload, sort_keys=True)
        )
        row = self.journal.connection.execute(
            "SELECT status,attempt,completion_json,owner FROM tasks WHERE task_id=?", (eval_id,)
        ).fetchone()
        out = self.run_root / "evaluation" / task["track"] / task["algorithm"] / task["id"]
        out.mkdir(parents=True, exist_ok=True)
        summary_path = out / "evaluation_summary.json"
        task_json = out / "task.json"
        atomic_write_json(task_json, task)
        while True:
            row = self.journal.connection.execute(
                "SELECT status,attempt,completion_json,owner FROM tasks WHERE task_id=?", (eval_id,)
            ).fetchone()
            if row["status"] == "complete":
                summary = (
                    json.loads(summary_path.read_text(encoding="utf-8"))
                    if summary_path.is_file()
                    else {}
                )
                quartet_manifests = list(out.glob("quartets/chunk-*/complete.json"))
                control_manifests = list(out.glob("controls/chunk-*/complete.json"))
                shards_ok = (
                    len(quartet_manifests) == 72
                    and len(control_manifests) == 18
                    and all(
                        _validated_chunk(path) for path in [*quartet_manifests, *control_manifests]
                    )
                )
                return summary.get("logical_episodes") == 3_672 and shards_ok
            if row["status"] == "failed":
                if int(row["attempt"]) >= 2:
                    return False
                self.journal.retry_failed(eval_id)
                continue
            if row["status"] == "running":
                live = {}
                try:
                    live = json.loads(
                        (self.run_root / "live_progress.json").read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    pass
                pid = live.get("worker_pid") if live.get("current_stage") == "evaluation" else None
                try:
                    process = psutil.Process(int(pid)) if pid else None
                    cmdline = " ".join(process.cmdline()) if process else ""
                    active_eval = bool(
                        process
                        and process.is_running()
                        and "evaluate_calibration_fit.py" in cmdline
                    )
                except (ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
                    active_eval = False
                if active_eval:
                    while process.is_running():
                        self._write_progress(
                            "running", task=task, child_pid=int(pid), stage="evaluation_attached"
                        )
                        time.sleep(10)
                    if summary_path.is_file():
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                        if summary.get("logical_episodes") == 3_672:
                            owner = str(row["owner"])
                            self.journal.finish(
                                eval_id,
                                owner,
                                {
                                    "summary_path": str(summary_path),
                                    "logical_episodes": 3_672,
                                    "quartet_records": 864,
                                },
                                validated=True,
                            )
                            continue
                self.journal.recover_stale_leases(stale_after_s=1.0, phase="calibration_eval")
                continue
            owner = f"{psutil.Process().pid}:evaluation"
            self.journal.claim(eval_id, owner)
            args = [
                sys.executable,
                str(ROOT / "scripts" / "evaluate_calibration_fit.py"),
                "--task-json",
                str(task_json),
                "--run-root",
                str(self.run_root),
                "--resume",
            ]
            rc = self._run_child(args, task=task, stage="evaluation")
            if rc == 0 and summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary.get("logical_episodes") == 3_672:
                    self.journal.finish(
                        eval_id,
                        owner,
                        {
                            "summary_path": str(summary_path),
                            "logical_episodes": 3_672,
                            "quartet_records": summary["logical_quartets"],
                        },
                        validated=True,
                    )
                    continue
            try:
                self.journal.fail(
                    eval_id,
                    owner,
                    f"evaluation exit={rc}; complete summary absent/invalid",
                    retry=True,
                )
            except ValueError:
                pass
            self.failures.append(
                {
                    "task_id": task["id"],
                    "stage": "evaluation",
                    "exit_code": rc,
                    "utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            row = self.journal.connection.execute(
                "SELECT status,attempt FROM tasks WHERE task_id=?", (eval_id,)
            ).fetchone()
            if row["status"] == "queued":
                continue
            return False

    def _select_hyperparameters(self) -> dict[str, Any]:
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for task in self.tasks:
            summary_path = (
                self.run_root
                / task["phase"]
                / task["track"]
                / task["algorithm"]
                / task["id"]
                / "training_summary.json"
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            evaluation_path = (
                self.run_root
                / "evaluation"
                / task["track"]
                / task["algorithm"]
                / task["id"]
                / "evaluation_summary.json"
            )
            eval_summary = json.loads(evaluation_path.read_text(encoding="utf-8"))
            if eval_summary.get("logical_episodes") != 3_672:
                raise ValueError(
                    f"incomplete evaluation blocks hyperparameter selection: {task['id']}"
                )
            clean = summary.get("clean_evaluation")
            if not clean or len(clean["completed"]) != 36 or len(clean["native_returns"]) != 36:
                raise ValueError(f"incomplete clean evaluation blocks selection: {task['id']}")
            groups.setdefault((task["track"], task["algorithm"], task["phase"]), []).append(
                {
                    "rep": int(task["rep"]),
                    "train_seed": int(task["train_seed"]),
                    "completion": float(clean["completion_rate"]),
                    "native_return": float(clean["mean_native_return"]),
                    "summary_path": str(summary_path.relative_to(self.run_root)),
                    "summary_sha256": _sha(summary_path),
                }
            )
        selection_by_cell = {}
        for track, algorithm in sorted({(k[0], k[1]) for k in groups}):
            candidates = {}
            for phase, letter in (("tuneA", "A"), ("tuneB", "B")):
                values = sorted(
                    groups.get((track, algorithm, phase), []), key=lambda item: item["rep"]
                )
                if len(values) != 3 or {item["rep"] for item in values} != {0, 1, 2}:
                    raise ValueError(f"expected all matched seeds for {track}/{algorithm}/{phase}")
                candidates[letter] = {
                    "mean_completion": sum(v["completion"] for v in values) / 3,
                    "mean_native_return": sum(v["native_return"] for v in values) / 3,
                    "runs": values,
                }
            a, b = candidates["A"], candidates["B"]
            if a["mean_completion"] != b["mean_completion"]:
                choice = "A" if a["mean_completion"] > b["mean_completion"] else "B"
            elif a["mean_native_return"] != b["mean_native_return"]:
                choice = "A" if a["mean_native_return"] > b["mean_native_return"] else "B"
            else:
                choice = "A"
            selection_by_cell[f"{track}::{algorithm}"] = {
                "selected_candidate": choice,
                "candidates": candidates,
                "selection_rule": "mean clean completion, then mean native return, then A",
            }
        if len(selection_by_cell) != 14:
            raise ValueError(
                f"expected 14 environment-algorithm cells, got {len(selection_by_cell)}"
            )
        selection = {
            "selection_rule": "mean clean completion, then mean native return, then A",
            "exploratory_only": True,
            "selection_by_cell": selection_by_cell,
        }
        atomic_write_json(self.run_root / "hyperparameter_selection.json", selection)
        return selection

    def run(self) -> int:
        try:
            reps = []
            for algorithm, track in (("PPO", "CP"), ("DQN", "CP"), ("SAC", "PC")):
                reps.append(
                    next(
                        task
                        for task in self.tasks
                        if task["phase"] == "tuneA"
                        and task["algorithm"] == algorithm
                        and task["track"] == track
                        and task["rep"] == "0"
                    )
                )
            order = reps + [task for task in self.tasks if task not in reps]
            representative_complete = set()
            for index, task in enumerate(order):
                self._wait_for_resources(task)
                self._write_progress("running", task=task, stage="training")
                trained = self._fit(task)
                if not trained:
                    if index < len(reps):
                        atomic_write_json(
                            self.run_root / "live_progress.json",
                            {
                                "run_id": self.run_id,
                                "status": "blocked_representative_fit",
                                "task": task,
                                "failed": self.failures[-1],
                                "counts": self._counts(),
                            },
                        )
                        return 2
                    continue
                self._write_progress("running", task=task, stage="evaluation")
                evaluated = self._evaluation(task)
                if not evaluated and index < len(reps):
                    atomic_write_json(
                        self.run_root / "live_progress.json",
                        {
                            "run_id": self.run_id,
                            "status": "blocked_representative_evaluation",
                            "task": task,
                            "failed": self.failures[-1],
                            "counts": self._counts(),
                        },
                    )
                    return 2
                if evaluated and task in reps:
                    representative_complete.add(task["algorithm"])
                if len(representative_complete) == 3:
                    atomic_write_json(
                        self.run_root / "representative_gate.json",
                        {
                            "status": "passed",
                            "algorithms": sorted(representative_complete),
                            "utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                self._write_progress("running", task=task, stage="fit_complete")
            counts = self._counts()
            if counts["fit_complete"] == 84 and counts["evaluation_complete"] == 84:
                selection = self._select_hyperparameters()
                self._write_progress(
                    "calibration_fits_and_evaluations_complete",
                    stage="analysis_pending",
                    detail={"selected_cells": len(selection["selection_by_cell"])},
                )
                analysis_task = {
                    "id": "calibration-finalize",
                    "track": "all",
                    "algorithm": "all",
                    "phase": "analysis",
                    "rep": "all",
                }
                rc = self._run_child(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "finalize_calibration.py"),
                        "--run-id",
                        self.run_id,
                    ],
                    task=analysis_task,
                    stage="analysis",
                )
                if rc != 0:
                    self._write_progress(
                        "analysis_blocked",
                        task=analysis_task,
                        stage="analysis_failed",
                        detail={"exit_code": rc},
                    )
                    return 2
                self._write_progress(
                    "calibration_complete_production_unauthorized",
                    stage="complete",
                    detail={"selected_cells": len(selection["selection_by_cell"])},
                )
                return 0
            self._write_progress(
                "incomplete_with_failures",
                stage="stopped",
                detail={"failures": self.failures, "counts": counts},
            )
            return 2
        finally:
            self.journal.close()
            self.lock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--authorize-calibration",
        action="store_true",
        help="explicitly authorize expensive training",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--refresh-preflight", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and not args.authorize_calibration:
        raise SystemExit("Training disabled unless --authorize-calibration is supplied.")
    run_id = args.run_id
    run_root = (CAL_ROOT / run_id).resolve()
    if not run_root.is_relative_to(CAL_ROOT) or not run_root.is_dir():
        raise SystemExit("run id must select an existing isolated outputs/calibration directory")
    config_path = run_root / "run_configuration.json"
    if args.refresh_preflight:
        journal_path = run_root / "task_journal.sqlite"
        if journal_path.is_file():
            with ExperimentJournal(journal_path) as journal:
                if journal.connection.execute("SELECT 1 FROM tasks LIMIT 1").fetchone():
                    raise SystemExit(
                        "cannot refresh preflight after calibration tasks have been registered"
                    )
        tasks, counts = _manifest_rows()
        _write_run_config(run_root, run_id, tasks, counts)
    elif not config_path.is_file():
        tasks, counts = _manifest_rows()
        _write_run_config(run_root, run_id, tasks, counts)
    else:
        tasks, _counts = _manifest_rows()
        recorded = json.loads(config_path.read_text(encoding="utf-8"))
        current_hashes = _source_hashes()
        if recorded.get("source_sha256") != current_hashes:
            revisions = recorded.get("runtime_revisions", [])
            if not revisions or revisions[-1].get("source_sha256") != current_hashes:
                raise SystemExit(
                    "calibration source changed without a recorded runtime repair; refusing resume"
                )
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "run_root": str(run_root),
                    "status": "preflight_complete",
                    "tasks": len(tasks),
                    "training_transitions": 9_043_968,
                    "logical_evaluation_episodes": 308_448,
                },
                indent=2,
            )
        )
        return 0
    supervisor = CalibrationSupervisor(run_root, run_id, tasks)
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
