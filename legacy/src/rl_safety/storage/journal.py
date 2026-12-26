"""Single-writer SQLite experiment journal with recoverable task leases."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any


class ExperimentJournal:
    def __init__(self, path: str | Path, timeout_s: float = 30.0, max_attempts: int = 2) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one")
        self.max_attempts = max_attempts
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=timeout_s)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=30000")
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                experiment_hash TEXT NOT NULL,
                phase TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('queued','running','complete','failed','invalid')),
                owner TEXT,
                heartbeat_utc REAL,
                attempt INTEGER NOT NULL DEFAULT 0,
                completion_json TEXT,
                created_utc REAL NOT NULL,
                updated_utc REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL REFERENCES tasks(task_id),
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                start_utc REAL NOT NULL,
                end_utc REAL,
                reason TEXT,
                log_path TEXT,
                UNIQUE(task_id, attempt)
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL REFERENCES tasks(task_id),
                path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                step INTEGER NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0,
                created_utc REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS task_status_idx ON tasks(status, phase);
            CREATE INDEX IF NOT EXISTS attempt_task_idx ON attempts(task_id, attempt);
            """
        )
        self.connection.commit()

    def add_task(self, task_id: str, experiment_hash: str, phase: str, payload_json: str) -> None:
        now = time.time()
        self.connection.execute(
            "INSERT OR IGNORE INTO tasks(task_id,experiment_hash,phase,payload_json,status,created_utc,updated_utc) "
            "VALUES(?,?,?,?,?,?,?)", (task_id, experiment_hash, phase, payload_json, "queued", now, now)
        )
        row = self.connection.execute(
            "SELECT experiment_hash,phase,payload_json FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        if row is None or (row["experiment_hash"], row["phase"], row["payload_json"]) != (
            experiment_hash, phase, payload_json
        ):
            raise ValueError("task id already exists with a different frozen configuration")
        self.connection.commit()

    def recover_stale_leases(self, *, stale_after_s: float, phase: str | None = None) -> list[str]:
        """Requeue only leases whose heartbeat is older than the declared timeout."""
        if stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive")
        cutoff = time.time() - stale_after_s
        where = "status='running' AND heartbeat_utc < ?"
        params: tuple[object, ...] = (cutoff,)
        if phase is not None:
            where += " AND phase=?"
            params += (phase,)
        with self.connection:
            rows = self.connection.execute(
                f"SELECT task_id,attempt FROM tasks WHERE {where}", params
            ).fetchall()
            now = time.time()
            ids = [str(row["task_id"]) for row in rows]
            for row in rows:
                status = "queued" if int(row["attempt"]) < self.max_attempts else "failed"
                self.connection.execute(
                    "UPDATE attempts SET status='stale',end_utc=?,reason='stale_heartbeat' "
                    "WHERE task_id=? AND attempt=? AND status='running'",
                    (now, row["task_id"], row["attempt"]),
                )
                self.connection.execute(
                    "UPDATE tasks SET status=?,owner=NULL,heartbeat_utc=NULL,updated_utc=? "
                    "WHERE task_id=? AND status='running'", (status, now, row["task_id"]),
                )
        return ids

    def retry_failed(self, task_id: str) -> None:
        now = time.time()
        with self.connection:
            row = self.connection.execute(
                "SELECT status,attempt FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None or row["status"] != "failed":
                raise ValueError("only failed tasks may be explicitly retried")
            if int(row["attempt"]) >= self.max_attempts:
                raise ValueError("task exhausted its maximum attempt count")
            self.connection.execute(
                "UPDATE tasks SET status='queued',updated_utc=? WHERE task_id=? AND status='failed'",
                (now, task_id),
            )

    def record_checkpoint(self, task_id: str, owner: str, path: str, sha256: str, step: int, *, verified: bool) -> None:
        if step < 0 or len(sha256) != 64:
            raise ValueError("checkpoint step and SHA-256 are invalid")
        import hashlib
        checkpoint_id = hashlib.sha256(f"{task_id}:{step}:{sha256}".encode()).hexdigest()
        row = self.connection.execute(
            "SELECT 1 FROM tasks WHERE task_id=? AND owner=? AND status='running'", (task_id, owner)
        ).fetchone()
        if row is None:
            raise ValueError("checkpoint rejected: task is not leased by this owner")
        self.connection.execute(
            "INSERT OR IGNORE INTO checkpoints(checkpoint_id,task_id,path,sha256,step,verified,created_utc) "
            "VALUES(?,?,?,?,?,?,?)", (checkpoint_id, task_id, path, sha256, step, int(verified), time.time())
        )
        self.connection.commit()

    def claim(self, task_id: str, owner: str) -> int:
        now = time.time()
        with self.connection:
            row = self.connection.execute("SELECT status,attempt FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None or row["status"] != "queued":
                raise ValueError("Only queued tasks can be claimed")
            attempt = int(row["attempt"]) + 1
            changed = self.connection.execute(
                "UPDATE tasks SET status='running',owner=?,heartbeat_utc=?,attempt=?,updated_utc=? "
                "WHERE task_id=? AND status='queued'", (owner, now, attempt, now, task_id)
            ).rowcount
            if changed != 1:
                raise RuntimeError("Task claim lost a race")
            self.connection.execute(
                "INSERT INTO attempts(task_id,attempt,status,start_utc) VALUES(?,?,?,?)",
                (task_id, attempt, "running", now)
            )
        return attempt

    def heartbeat(self, task_id: str, owner: str) -> None:
        now = time.time()
        changed = self.connection.execute(
            "UPDATE tasks SET heartbeat_utc=?,updated_utc=? WHERE task_id=? AND owner=? AND status='running'",
            (now, now, task_id, owner)
        ).rowcount
        self.connection.commit()
        if changed != 1:
            raise ValueError("Heartbeat rejected: task is not leased by this owner")

    def finish(self, task_id: str, owner: str, completion: dict[str, Any], *, validated: bool) -> None:
        status = "complete" if validated else "invalid"
        now = time.time()
        import json
        with self.connection:
            changed = self.connection.execute(
                "UPDATE tasks SET status=?,completion_json=?,updated_utc=?,heartbeat_utc=? "
                "WHERE task_id=? AND owner=? AND status='running'",
                (status, json.dumps(completion, sort_keys=True, allow_nan=False), now, now, task_id, owner)
            ).rowcount
            if changed != 1:
                raise ValueError("Completion rejected: task is not leased by this owner")
            self.connection.execute(
                "UPDATE attempts SET status=?,end_utc=? WHERE task_id=? AND attempt=(SELECT attempt FROM tasks WHERE task_id=?)",
                (status, now, task_id, task_id)
            )

    def invalidate_complete(self, task_id: str, reason: str) -> None:
        """Revoke complete status after post-run artifact revalidation fails."""
        import json

        if not reason.strip():
            raise ValueError("invalidation reason must be nonempty")
        with self.connection:
            row = self.connection.execute(
                "SELECT completion_json,attempt FROM tasks WHERE task_id=? AND status='complete'",
                (task_id,),
            ).fetchone()
            if row is None:
                raise ValueError("only complete tasks may be invalidated")
            completion = json.loads(row["completion_json"] or "{}")
            completion["post_run_validation_failure"] = reason
            now = time.time()
            self.connection.execute(
                "UPDATE tasks SET status='invalid',completion_json=?,updated_utc=? "
                "WHERE task_id=? AND status='complete'",
                (json.dumps(completion, sort_keys=True, allow_nan=False), now, task_id),
            )
            self.connection.execute(
                "UPDATE attempts SET status='invalid',reason=?,end_utc=COALESCE(end_utc,?) "
                "WHERE task_id=? AND attempt=?",
                (reason, now, task_id, int(row["attempt"])),
            )

    def fail(self, task_id: str, owner: str, reason: str, *, retry: bool = True) -> None:
        now = time.time()
        status = "queued" if retry else "failed"
        with self.connection:
            row = self.connection.execute("SELECT attempt FROM tasks WHERE task_id=? AND owner=? AND status='running'", (task_id, owner)).fetchone()
            if row is None:
                raise ValueError("Failure rejected: task is not leased by this owner")
            status = "queued" if retry and int(row["attempt"]) < self.max_attempts else "failed"
            self.connection.execute(
                "UPDATE tasks SET status=?,owner=NULL,heartbeat_utc=NULL,updated_utc=? WHERE task_id=? AND status='running'",
                (status, now, task_id)
            )
            self.connection.execute(
                "UPDATE attempts SET status='failed',end_utc=?,reason=? WHERE task_id=? AND attempt=?",
                (now, reason, task_id, row["attempt"])
            )

    def counts(self, phase: str | None = None) -> dict[str, int]:
        query = "SELECT status,COUNT(*) AS n FROM tasks"
        params: tuple[object, ...] = ()
        if phase is not None:
            query += " WHERE phase=?"
            params = (phase,)
        query += " GROUP BY status"
        rows = self.connection.execute(query, params).fetchall()
        return {row["status"]: int(row["n"]) for row in rows}

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "ExperimentJournal":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
