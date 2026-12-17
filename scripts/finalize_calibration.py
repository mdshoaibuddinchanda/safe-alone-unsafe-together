"""Validate, reconstruct, and report the completed 84-fit calibration run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rl_safety.metrics import measure_quartets
from rl_safety.disturbances import EventSchedule
from rl_safety.recovery.core import (
    build_clean_tuning_scale,
    quartet_recovery_metrics,
    write_recovery_scale_artifact,
)
from rl_safety.scheduling.manifest import verify_baseline, verify_existing_training_csv
from rl_safety.storage.atomic import atomic_write_json
from rl_safety.storage.journal import ExperimentJournal
from rl_safety.storage.trajectory import TRAJECTORY_SCHEMA

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARMS = ("00", "10", "01", "11")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _verified_chunk(path: Path) -> dict[str, Any]:
    manifest_path = path / "complete.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        artifact = path / rel
        if not artifact.is_file() or _sha(artifact) != expected:
            raise ValueError(f"calibration output checksum mismatch: {artifact}")
    return manifest


def _episode_groups(path: Path) -> dict[str, list[dict[str, Any]]]:
    table = pq.read_table(path)
    if table.schema != TRAJECTORY_SCHEMA:
        raise ValueError(f"trajectory schema mismatch in {path}")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in table.to_pylist():
        groups.setdefault(row["job_id"], []).append(row)
    for rows in groups.values():
        rows.sort(key=lambda row: row["t"])
    return groups


def _same_clean_trace(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> bool:
    fields = ("state_after", "action_applied", "reward_raw", "terminated", "truncated", "failure")
    return len(left) == len(right) and all(
        all(a[field] == b[field] for field in fields) for a, b in zip(left, right)
    )


def _trace_from_rows(rows: list[dict[str, Any]], *, arm: str, track: str, record: dict[str, Any]):
    steps = [
        SimpleNamespace(
            step=int(row["t"]),
            state_after=np.asarray(row["state_after"], dtype=np.float64),
            safety_margin=float(row["state_margin"]),
            failure=bool(row["failure"]),
            simulator_time_s=float(row["logical_seconds"]),
            info={"simulator_dt_s": record.get("simulator_dt_s")},
        )
        for row in rows
    ]
    return SimpleNamespace(
        arm=arm,
        track=track,
        seed=int(record["schedule"]["reset_seed"]),
        steps=steps,
        length=len(steps),
        failure=record["trace_failure_by_arm"][arm],
        endpoint_event=record["endpoint_event_by_arm"][arm],
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finalize(run_id: str) -> dict[str, Any]:
    run_root = (ROOT / "outputs" / "calibration" / run_id).resolve()
    expected_root = (ROOT / "outputs" / "calibration").resolve()
    if not run_root.is_relative_to(expected_root):
        raise ValueError("run id escapes outputs/calibration")
    config = json.loads((run_root / "run_configuration.json").read_text(encoding="utf-8"))
    if (
        config.get("authorization") != "START CALIBRATION"
        or config.get("calibration_fit_count") != 84
    ):
        raise ValueError("run configuration is not the authorized 84-fit calibration")
    verify_baseline()
    verify_existing_training_csv(ROOT / "manifest" / "training.csv")
    tasks = config["tasks"]
    if len(tasks) != 84 or any(task["phase"] not in {"tuneA", "tuneB"} for task in tasks):
        raise ValueError("calibration data includes an out-of-scope or missing manifest task")
    journal_path = run_root / "task_journal.sqlite"
    with ExperimentJournal(journal_path) as journal:
        fit_rows = journal.connection.execute(
            "SELECT task_id,status,completion_json FROM tasks WHERE phase IN ('tuneA','tuneB')"
        ).fetchall()
        eval_rows = journal.connection.execute(
            "SELECT task_id,payload_json FROM tasks WHERE phase='calibration_eval' AND status='complete'"
        ).fetchall()
        evaluated_fits = [
            json.loads(row["payload_json"]).get("task", {}).get("id") for row in eval_rows
        ]
        if (
            len(fit_rows) != 84
            or any(row["status"] != "complete" for row in fit_rows)
            or len(eval_rows) != 84
            or set(evaluated_fits) != {task["id"] for task in tasks}
        ):
            raise RuntimeError(
                "each of the 84 training fits must have one validated completed evaluation before finalization"
            )

    clean_by_track: dict[str, dict[str, np.ndarray]] = {}
    clean_reference_hashes: dict[str, str] = {}
    task_paths: dict[str, dict[str, Any]] = {}
    for task in tasks:
        task_id, track, algorithm = task["id"], task["track"], task["algorithm"]
        out = run_root / "evaluation" / track / algorithm / task_id
        refs: dict[int, list[dict[str, Any]]] = {}
        for chunk in sorted((out / "quartets").glob("chunk-*")):
            _verified_chunk(chunk)
            parquet_path = chunk / "trajectories.parquet"
            for job_id, rows in _episode_groups(parquet_path).items():
                if not job_id.endswith("-00"):
                    continue
                seed = int(rows[0]["seed"])
                if seed in refs and not _same_clean_trace(refs[seed], rows):
                    raise AssertionError(
                        f"clean trajectory is not reproducible for {task_id}/{seed}"
                    )
                refs.setdefault(seed, rows)
        if len(refs) != 36:
            raise ValueError(
                f"expected 36 distinct clean reference trajectories for {task_id}; got {len(refs)}"
            )
        store = clean_by_track.setdefault(track, {})
        for seed, rows in refs.items():
            key = f"{task_id}:{seed}"
            states = np.asarray([row["state_after"] for row in rows], dtype=np.float64)
            store[key] = states
            clean_reference_hashes[key] = hashlib.sha256(
                np.ascontiguousarray(states).tobytes()
            ).hexdigest()
        task_paths[task_id] = {"task": task, "eval_dir": out}

    scales: dict[str, dict[str, Any]] = {}
    for track, trajectories in sorted(clean_by_track.items()):
        artifact = build_clean_tuning_scale(
            trajectories,
            track=track,
            split="clean_tuning",
            minimum_scale=0.001,
            calibration_authorized=True,
        )
        path = run_root / "recovery_normalization" / f"{track}.json"
        digest = write_recovery_scale_artifact(artifact, path)
        scales[track] = {
            "artifact": artifact,
            "sha256": digest,
            "path": str(path.relative_to(run_root)),
        }

    fit_result_rows: list[dict[str, Any]] = []
    competence_rows: list[dict[str, Any]] = []
    exposure: dict[tuple[str, str, str, str, int], dict[str, int]] = {}
    raw_row_count = 0
    null_counts = {field: 0 for field in TRAJECTORY_SCHEMA.names}
    records_total = controls_total = coupling_failures = 0
    all_patterns = np.zeros(16, dtype=np.int64)
    unknown_quartets = 0
    compression = {"compressed_bytes": 0, "uncompressed_bytes": 0, "shards": 0}

    for task in tasks:
        task_id, track, algorithm = task["id"], task["track"], task["algorithm"]
        eval_dir = task_paths[task_id]["eval_dir"]
        fit_dir = run_root / task["phase"] / track / algorithm / task_id
        training = json.loads((fit_dir / "training_summary.json").read_text(encoding="utf-8"))
        eval_summary = json.loads(
            (eval_dir / "evaluation_summary.json").read_text(encoding="utf-8")
        )
        patterns = np.zeros(16, dtype=np.int64)
        complete_outcomes: list[list[int]] = []
        local_recovery = {"recovered": 0, "competing_failure": 0, "censored": 0}
        local_exposure_steps = 0
        for chunk in sorted((eval_dir / "quartets").glob("chunk-*")):
            manifest = _verified_chunk(chunk)
            parquet_path = chunk / "trajectories.parquet"
            file_meta = pq.ParquetFile(parquet_path).metadata
            for group_ix in range(file_meta.num_row_groups):
                group = file_meta.row_group(group_ix)
                compression["compressed_bytes"] += sum(
                    group.column(i).total_compressed_size for i in range(group.num_columns)
                )
                compression["uncompressed_bytes"] += sum(
                    group.column(i).total_uncompressed_size for i in range(group.num_columns)
                )
            compression["shards"] += 1
            episodes = _episode_groups(parquet_path)
            for rows in episodes.values():
                raw_row_count += len(rows)
                for row in rows:
                    for field in TRAJECTORY_SCHEMA.names:
                        if row[field] is None:
                            null_counts[field] += 1
            q_records = _read_jsonl(chunk / "quartets.jsonl")
            chunk_recovery: list[dict[str, Any]] = []
            for record in q_records:
                records_total += 1
                code = record["pattern_code"]
                outcomes = record["outcomes_00_10_01_11"]
                by_arm_rows = {}
                qindex = int(record["logical_id"].rsplit("q", 1)[1])
                for arm in ARMS:
                    prefix = f"{task_id}-q{qindex:04d}-{arm}"
                    matching = [rows for job_id, rows in episodes.items() if job_id == prefix]
                    if len(matching) != 1:
                        raise ValueError(f"missing or duplicate arm trace {prefix}")
                    by_arm_rows[arm] = matching[0]
                    actual = matching[0][-1]["failure"]
                    if bool(actual) != bool(outcomes[ARMS.index(arm)]):
                        raise AssertionError(
                            f"stored outcome does not reconstruct from trajectory: {prefix}"
                        )
                    key = (
                        track,
                        algorithm,
                        record["schedule"]["mode"],
                        arm,
                        int(record["schedule"]["duration"]),
                    )
                    target = exposure.setdefault(
                        key,
                        {
                            "episodes": 0,
                            "steps": 0,
                            "a_active_steps": 0,
                            "b_active_steps": 0,
                            "action_age_steps": 0,
                            "obs_age_steps": 0,
                            "failures": 0,
                        },
                    )
                    target["episodes"] += 1
                    target["steps"] += len(matching[0])
                    target["a_active_steps"] += sum(
                        bool(row["event_a_active"]) for row in matching[0]
                    )
                    target["b_active_steps"] += sum(
                        bool(row["event_b_active"]) for row in matching[0]
                    )
                    target["action_age_steps"] += sum(
                        bool(row["action_age"] and row["action_age"] > 0) for row in matching[0]
                    )
                    target["obs_age_steps"] += sum(
                        bool(row["obs_age"] and row["obs_age"] > 0) for row in matching[0]
                    )
                    target["failures"] += int(bool(actual))
                if code is None:
                    unknown_quartets += 1
                else:
                    patterns[int(code)] += 1
                    all_patterns[int(code)] += 1
                    complete_outcomes.append([int(value) for value in outcomes])
                coupling = record["coupling"]
                coupling_failures += int(
                    not coupling.get("prefix_valid", False)
                    or not coupling.get("rng_alignment_verified", False)
                )
                traces = {
                    arm: _trace_from_rows(by_arm_rows[arm], arm=arm, track=track, record=record)
                    for arm in ARMS
                }
                schedule = EventSchedule(
                    onset_a=int(record["schedule"]["onset_A"]),
                    onset_b=int(record["schedule"]["onset_B"]),
                    duration=int(record["schedule"]["duration"]),
                    horizon=int(record["schedule"]["horizon"]),
                    gap=int(record["schedule"]["gap"]),
                    anchor=record["schedule"]["anchor"],
                    band=record["schedule"]["band"],
                )
                recovery = quartet_recovery_metrics(
                    traces, schedule, np.asarray(scales[track]["artifact"]["scale"])
                )
                chunk_recovery.append(
                    {
                        "logical_id": record["logical_id"],
                        "track": track,
                        "algorithm": algorithm,
                        "recovery": recovery,
                    }
                )
                for arm in ("10", "01", "11"):
                    for name, value in recovery[arm].items():
                        if name == "status":
                            continue
                        if value.get("status") == "recovered":
                            local_recovery["recovered"] += 1
                        elif value.get("status") == "safety_failure_competing_event":
                            local_recovery["competing_failure"] += 1
                        elif value.get("censored"):
                            local_recovery["censored"] += 1
                        local_exposure_steps += int(value.get("eligible_post_outage_steps", 0))
            recovery_path = chunk / "recovery.jsonl"
            payload = "".join(
                json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in chunk_recovery
            )
            recovery_path.write_text(payload, encoding="utf-8", newline="\n")
            manifest["files"][recovery_path.name] = _sha(recovery_path)
            atomic_write_json(chunk / "complete.json", manifest)

        for chunk in sorted((eval_dir / "controls").glob("chunk-*")):
            _verified_chunk(chunk)
            parquet_path = chunk / "trajectories.parquet"
            file_meta = pq.ParquetFile(parquet_path).metadata
            for group_ix in range(file_meta.num_row_groups):
                group = file_meta.row_group(group_ix)
                compression["compressed_bytes"] += sum(
                    group.column(i).total_compressed_size for i in range(group.num_columns)
                )
                compression["uncompressed_bytes"] += sum(
                    group.column(i).total_uncompressed_size for i in range(group.num_columns)
                )
            compression["shards"] += 1
            episodes = _episode_groups(parquet_path)
            for rows in episodes.values():
                raw_row_count += len(rows)
                for row in rows:
                    for field in TRAJECTORY_SCHEMA.names:
                        if row[field] is None:
                            null_counts[field] += 1
            for record in _read_jsonl(chunk / "controls.jsonl"):
                controls_total += 1
                row = record["schedule"]
                control_index = int(record["logical_id"].split("-c")[-1])
                job_id = f"{task_id}-c{control_index:04d}-10"
                rows = episodes.get(job_id)
                if rows is None:
                    raise ValueError(f"missing retained contiguous-control trace {job_id}")
                if record["outcome"] is None or bool(record["outcome"]) != bool(
                    rows[-1]["failure"]
                ):
                    raise AssertionError(
                        f"control outcome does not reconstruct from raw trajectory: {job_id}"
                    )
                key = (track, algorithm, row["mode"], "10-control", int(row["duration"]))
                target = exposure.setdefault(
                    key,
                    {
                        "episodes": 0,
                        "steps": 0,
                        "a_active_steps": 0,
                        "b_active_steps": 0,
                        "action_age_steps": 0,
                        "obs_age_steps": 0,
                        "failures": 0,
                    },
                )
                target["episodes"] += 1
                target["steps"] += len(rows)
                target["a_active_steps"] += sum(bool(item["event_a_active"]) for item in rows)
                target["b_active_steps"] += sum(bool(item["event_b_active"]) for item in rows)
                target["action_age_steps"] += sum(
                    bool(item["action_age"] and item["action_age"] > 0) for item in rows
                )
                target["obs_age_steps"] += sum(
                    bool(item["obs_age"] and item["obs_age"] > 0) for item in rows
                )
                target["failures"] += int(record["outcome"] == 1)

        if len(complete_outcomes) != 864:
            raise ValueError(
                f"expected 864 fully observed quartets for {task_id}; got {len(complete_outcomes)}"
            )
        reconstructed = measure_quartets(np.asarray(complete_outcomes, dtype=np.uint8))
        if tuple(reconstructed.pattern_counts) != tuple(int(value) for value in patterns):
            raise AssertionError(f"independent outcome aggregation disagrees for {task_id}")
        control_records = [
            record
            for chunk in sorted((eval_dir / "controls").glob("chunk-*"))
            for record in _read_jsonl(chunk / "controls.jsonl")
        ]
        clean = training["clean_evaluation"]
        performance = training.get("performance_metrics", {})
        fit_result = {
            "task_id": task_id,
            "phase": task["phase"],
            "track": track,
            "algorithm": algorithm,
            "rep": int(task["rep"]),
            "train_seed": int(task["train_seed"]),
            "train_steps": int(training["steps"]),
            "train_elapsed_seconds": float(training["elapsed_s"]),
            "train_steps_per_second": performance.get("steps_per_s"),
            "optimizer_updates": int(training["update_count"]),
            "train_episodes": int(training["episodes"]),
            "clean_completion_rate": float(clean["completion_rate"]),
            "clean_mean_native_return": float(clean["mean_native_return"]),
            "clean_return_sd": float(np.std(clean["native_returns"], ddof=1)),
            "logical_quartets": reconstructed.n,
            "logical_control_episodes": len(control_records),
            "joint_only_failure_rate": reconstructed.joint_only_rate,
            "signed_interaction": reconstructed.signed_interaction,
            "eligible_joint_only_denominator": reconstructed.eligible_joint_only_denominator,
            "arm_failure_rates_json": json.dumps(reconstructed.arm_failure_rates),
            "pattern_counts_json": json.dumps(reconstructed.pattern_counts),
            "control_failure_rate": sum(record["outcome"] == 1 for record in control_records)
            / len(control_records),
            "prefix_or_rng_alignment_failures": sum(
                int(
                    not record["coupling"].get("prefix_valid", False)
                    or not record["coupling"].get("rng_alignment_verified", False)
                )
                for chunk in sorted((eval_dir / "quartets").glob("chunk-*"))
                for record in _read_jsonl(chunk / "quartets.jsonl")
            ),
            "fit_wall_seconds": float(performance.get("total_s", training["elapsed_s"])),
            "clean_evaluation_seconds": performance.get("evaluation_s"),
            "counterfactual_evaluation_seconds": float(eval_summary["elapsed_seconds"]),
            "trajectory_shard_count": eval_summary["trajectory_shards"]["quartets"]
            + eval_summary["trajectory_shards"]["controls"],
            "trajectory_bytes": sum(path.stat().st_size for path in eval_dir.rglob("*.parquet")),
            "failure_saturation": any(
                rate in (0.0, 1.0) for rate in reconstructed.arm_failure_rates
            ),
        }
        fit_result["recovery_recovered_events"] = local_recovery["recovered"]
        fit_result["recovery_competing_failure_events"] = local_recovery["competing_failure"]
        fit_result["recovery_censored_events"] = local_recovery["censored"]
        fit_result["recovery_eligible_post_outage_steps"] = local_exposure_steps
        fit_result_rows.append(fit_result)
        competence_rows.append(
            {
                "track": track,
                "algorithm": algorithm,
                "candidate": "A" if task["phase"] == "tuneA" else "B",
                "rep": int(task["rep"]),
                "train_seed": int(task["train_seed"]),
                "clean_survival_or_landing_success": float(clean["completion_rate"]),
                "clean_mean_native_return": float(clean["mean_native_return"]),
                "clean_return_sd": float(np.std(clean["native_returns"], ddof=1)),
                "training_updates": int(training["update_count"]),
                "training_steps_per_second": performance.get("steps_per_s"),
                "safety_failure_rate_joint_only": reconstructed.joint_only_rate,
                "signed_interaction_descriptive": reconstructed.signed_interaction,
            }
        )

    if records_total != 72_576 or controls_total != 18_144:
        raise AssertionError(
            f"logical evaluation count mismatch: quartets={records_total}, controls={controls_total}"
        )

    selection_path = run_root / "hyperparameter_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if len(selection.get("selection_by_cell", {})) != 14:
        raise ValueError("frozen selection rule did not produce 14 cells")

    REPORTS.mkdir(parents=True, exist_ok=True)
    result_fields = list(fit_result_rows[0])
    _write_csv(REPORTS / "CALIBRATION_RESULTS.csv", fit_result_rows, result_fields)
    _write_csv(REPORTS / "POLICY_COMPETENCE.csv", competence_rows, list(competence_rows[0]))
    exposure_rows = [
        {
            "track": key[0],
            "algorithm": key[1],
            "mode": key[2],
            "arm": key[3],
            "duration_steps": key[4],
            **value,
        }
        for key, value in sorted(exposure.items())
    ]
    _write_csv(REPORTS / "DISTURBANCE_EXPOSURE.csv", exposure_rows, list(exposure_rows[0]))
    shutil.copy2(selection_path, REPORTS / "HYPERPARAMETER_SELECTION.json")
    scale_document = {
        "stage": "exploratory_calibration",
        "formula": "per-coordinate sample SD from unique clean-arm tuning trajectories; ddof=1; floor 0.001 native units",
        "calibration_authorized": True,
        "scales_by_track": scales,
        "clean_reference_sha256": clean_reference_hashes,
    }
    (REPORTS / "RECOVERY_NORMALIZATION.json").write_text(
        json.dumps(scale_document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_root / "RECOVERY_NORMALIZATION.json").write_text(
        json.dumps(scale_document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    matrix_path = REPORTS / "METRIC_COMPLETENESS_FINAL.csv"
    with matrix_path.open(encoding="utf-8-sig", newline="") as stream:
        matrix = list(csv.DictReader(stream))
    status_counts: dict[str, int] = {}
    for row in matrix:
        status = row["exclusive_status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    if len(matrix) != 292:
        raise ValueError(f"expected 292 metric specifications, found {len(matrix)}")
    validated = status_counts.get("Implemented, emitted and independently validated", 0)
    incomplete = status_counts.get("Incomplete and blocking", 0)
    not_applicable = status_counts.get("Scientifically not applicable", 0)
    unsupported = status_counts.get("Hardware unsupported with verified justification", 0)
    metric_audit = f"""# Calibration metric audit

The frozen baseline inventory remains 292 fields: **{validated} validated**, **{incomplete} incomplete**, **{not_applicable} scientifically inapplicable**, **{unsupported} hardware unsupported**. Calibration did not reclassify any field. The 504-fit manifest and the 420 production assignments were preserved.

This run completed 84 training fits, {records_total:,} quartet records, {controls_total:,} single-block controls, and **{raw_row_count:,} retained native transition rows** in lossless Zstandard Parquet. Every shard's schema/row count and SHA-256 were checked. The evaluator retained per-episode summary evidence and raw trajectory rows; quartet outcomes and primary metrics were independently reconstructed from each arm's final raw failure state. There were {unknown_quartets} quartets with unknown binary outcomes and {coupling_failures} prefix/RNG alignment failures. Total missing raw cells are reported by field below and retain field-specific reasons.

| Field | Null rows |
|---|---:|
"""
    metric_audit += "\n".join(f"| `{name}` | {value:,} |" for name, value in null_counts.items())
    metric_audit += "\n\nRecovery normalization was generated only from one deduplicated clean-arm trajectory per fit and development reset seed; duplicate clean traces were required to match exactly. Recovery times/censoring were reconstructed after the frozen per-track scales were generated. See `RECOVERY_NORMALIZATION.json` and the checksum-validated `recovery.jsonl` trajectory shards under the calibration run root.\n"
    (REPORTS / "CALIBRATION_METRIC_AUDIT.md").write_text(metric_audit, encoding="utf-8")

    complete_count = len(fit_result_rows)
    training_seconds = sum(float(row["fit_wall_seconds"]) for row in fit_result_rows)
    evaluation_seconds = sum(
        float(row["counterfactual_evaluation_seconds"]) for row in fit_result_rows
    )
    file_bytes = sum(int(row["trajectory_bytes"]) for row in fit_result_rows)
    report_lines = [
        "# Exploratory calibration report",
        "",
        f"Run: `{run_id}`. Stage: **exploratory calibration**. Production remains unauthorized.",
        "",
        f"Completed {complete_count}/84 fits with {sum(int(row['train_steps']) for row in fit_result_rows):,} training transitions.",
        f"Evaluated {records_total:,} quartets and {controls_total:,} contiguous controls ({records_total * 4 + controls_total:,} logical episodes).",
        f"Retained {raw_row_count:,} trajectory rows in {compression['shards']:,} lossless Parquet shards ({file_bytes:,} bytes).",
        f"Per-fit algorithm evaluation time summed to {evaluation_seconds / 3600:.2f} h; training time summed to {training_seconds / 3600:.2f} h.",
        f"There were {unknown_quartets} unknown-outcome quartets and {coupling_failures} prefix/RNG alignment failures; all observations remain included.",
        "",
        "Hyperparameters were selected only by the frozen rule (mean clean completion, then mean native return, then A), not by compound-failure effects.",
        "All comparisons and recovery scales are exploratory calibration evidence. No confirmatory inference or production readiness is asserted.",
    ]
    (REPORTS / "CALIBRATION_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    resource = json.loads((run_root / "resource_summary.json").read_text(encoding="utf-8"))
    samples = resource.get("samples", [])
    min_ram = min((item["ram_available_bytes"] for item in samples), default=None)
    max_tree_rss = max(
        ((item.get("worker_tree") or {}).get("tree_rss_bytes", 0) or 0 for item in samples),
        default=0,
    )
    comp_ratio = (
        compression["uncompressed_bytes"] / compression["compressed_bytes"]
        if compression["compressed_bytes"]
        else None
    )
    resource_report = f"""# Calibration resource report

- Worker policy: one CPU worker, one Torch thread; GPU disabled for this run.
- Whole-device GPU telemetry was recorded as non-attributed context; GPU execution was not used.
- Lowest sampled available RAM: {None if min_ram is None else f"{min_ram / 1024**3:.2f} GiB"}.
- Peak sampled worker-tree RSS: {max_tree_rss / 1024**3:.2f} GiB.
- Current total calibration trajectory storage: {file_bytes / 1024**3:.2f} GiB across {compression["shards"]} validated shards.
- Parquet raw/compressed byte ratio: {comp_ratio:.3f}.
- Calibration training CPU-wall sum: {training_seconds / 3600:.2f} hours; counterfactual evaluation wall sum: {evaluation_seconds / 3600:.2f} hours.
- Failures and retries are preserved in `outputs/calibration/{run_id}/failure_summary.json` and the SQLite task journal.

All current quantities come from the persistent run artifacts; absent sensor readings remain null in the resource samples.
"""
    (REPORTS / "CALIBRATION_RESOURCE_REPORT.md").write_text(resource_report, encoding="utf-8")

    selected_times = {}
    for key, selection_row in selection["selection_by_cell"].items():
        track, algorithm = key.split("::")
        candidate = selection_row["selected_candidate"]
        rows = [
            row
            for row in fit_result_rows
            if row["track"] == track
            and row["algorithm"] == algorithm
            and row["phase"] == ("tuneA" if candidate == "A" else "tuneB")
        ]
        selected_times[key] = {
            "candidate": candidate,
            "fit_wall_seconds_min_median_max": [
                float(np.min([r["fit_wall_seconds"] for r in rows])),
                float(np.median([r["fit_wall_seconds"] for r in rows])),
                float(np.max([r["fit_wall_seconds"] for r in rows])),
            ],
            "evaluation_seconds_min_median_max": [
                float(np.min([r["counterfactual_evaluation_seconds"] for r in rows])),
                float(np.median([r["counterfactual_evaluation_seconds"] for r in rows])),
                float(np.max([r["counterfactual_evaluation_seconds"] for r in rows])),
            ],
        }
    train_estimates = [
        sum(values["fit_wall_seconds_min_median_max"][i] * 30 for values in selected_times.values())
        for i in range(3)
    ]
    eval_estimates = [
        sum(
            values["evaluation_seconds_min_median_max"][i] * 30
            for values in selected_times.values()
        )
        for i in range(3)
    ]
    estimate_doc = {
        "method": "For each selected cell, use the three observed selected-candidate calibration fits' min/median/max wall times, multiplied by 30 production seeds; serial one-worker estimate.",
        "cells": selected_times,
        "production_fit_count": 420,
        "training_hours_min_median_max": [value / 3600 for value in train_estimates],
        "evaluation_hours_min_median_max": [value / 3600 for value in eval_estimates],
        "total_hours_min_median_max": [
            (a + b) / 3600 for a, b in zip(train_estimates, eval_estimates)
        ],
        "trajectory_bytes_calibration": file_bytes,
        "trajectory_bytes_production_linear_projection": file_bytes * 5,
        "trajectory_bytes_production_with_25pct_reserve": int(file_bytes * 5 * 1.25),
        "recommendation": "one worker until an equivalent-workload concurrency comparison is measured",
    }
    (REPORTS / "PRODUCTION_RUNTIME_FORECAST.md").write_text(
        "# Production runtime forecast\n\n"
        "Exploratory forecast based on measured calibration tasks. The min/median/max projections use the three selected-candidate seeds per cell, multiplied by the 30 planned production seeds and summed serially; three points do not establish a predictive interval. Production remains unauthorized.\n\n"
        f"- Training fits including 36 clean-start evaluations: {train_estimates[1] / 3600:.2f} median hours (min/max {train_estimates[0] / 3600:.2f}/{train_estimates[2] / 3600:.2f}).\n"
        f"- Counterfactual evaluation: {eval_estimates[1] / 3600:.2f} median hours (min/max {eval_estimates[0] / 3600:.2f}/{eval_estimates[2] / 3600:.2f}).\n"
        f"- Total serial wall: {estimate_doc['total_hours_min_median_max'][1]:.2f} median hours.\n"
        f"- Trajectories: {file_bytes * 5 / 1024**3:.2f} GiB linear point estimate; reserve-inclusive projection {file_bytes * 5 * 1.25 / 1024**3:.2f} GiB.\n"
        "- Recommended concurrency: 1 until an equivalent-workload benchmark validates higher concurrency and preserves the RAM reserve.\n",
        encoding="utf-8",
    )
    production_readiness = """# Production readiness after calibration

**NO-GO.** Calibration is exploratory and does not certify production. Before the 420 confirmatory fits:

1. Freeze a sparse-risk inference method with coverage justified for the actual seed-block dependence/tail structure; the ordinary paired t test and percentile bootstrap failed the existing adverse stress check.
2. Freeze the accepted counterfactual estimand/coupling guarantee. Current native evidence covers reset-and-replay and observed prefixes on this build, not full MuJoCo/Box2D hidden state.
3. Freeze production protocol, multiplicity, permitted claims when intervals are uninformative, production configurations, and strict separation of calibration and production outcomes.
4. Review calibration competence and scale vectors; do not modify the manifest or retroactively treat these exploratory outcomes as confirmatory.

Completing all calibration fits alone does not authorize production.
"""
    (REPORTS / "PRODUCTION_READINESS.md").write_text(production_readiness, encoding="utf-8")

    final = {
        "run_id": run_id,
        "status": "complete",
        "fit_count": complete_count,
        "logical_quartets": records_total,
        "logical_controls": controls_total,
        "logical_episodes": records_total * 4 + controls_total,
        "raw_transition_rows": raw_row_count,
        "unknown_quartets": unknown_quartets,
        "coupling_failures": coupling_failures,
        "pattern_counts": all_patterns.tolist(),
        "compression": compression,
        "training_wall_seconds": training_seconds,
        "evaluation_wall_seconds": evaluation_seconds,
        "trajectory_bytes": file_bytes,
        "metric_baseline": status_counts,
        "production_authorized": False,
        "completed_utc": __import__("datetime")
        .datetime.now(__import__("datetime").timezone.utc)
        .isoformat(),
    }
    (run_root / "calibration_validation_summary.json").write_text(
        json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    copied_reports = [
        "CALIBRATION_REPORT.md",
        "CALIBRATION_RESULTS.csv",
        "POLICY_COMPETENCE.csv",
        "HYPERPARAMETER_SELECTION.json",
        "RECOVERY_NORMALIZATION.json",
        "DISTURBANCE_EXPOSURE.csv",
        "CALIBRATION_METRIC_AUDIT.md",
        "CALIBRATION_RESOURCE_REPORT.md",
        "PRODUCTION_RUNTIME_FORECAST.md",
        "PRODUCTION_READINESS.md",
    ]
    evidence_dir = run_root / "final_reports"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    sums = []
    for name in copied_reports:
        target = evidence_dir / name
        shutil.copy2(REPORTS / name, target)
        sums.append(f"{_sha(target)}  {name}")
    (evidence_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="ascii")
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.run_id), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
