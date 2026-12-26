"""Validation primitives for experiment shards and quartet coverage."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping

from .atomic import sha256_file


def validate_csv_shard(path: str | Path, *, required_columns: Iterable[str], key_columns: Iterable[str]) -> dict[str, object]:
    p = Path(path)
    required = tuple(required_columns)
    keys = tuple(key_columns)
    seen: set[tuple[str, ...]] = set()
    n = 0
    with p.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in required):
            raise ValueError("Shard header is missing required columns")
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Malformed row at line {row_number}")
            key = tuple(row.get(k, "") for k in keys)
            if any(v == "" for v in key):
                raise ValueError(f"Missing key at line {row_number}")
            if key in seen:
                raise ValueError(f"Duplicate key at line {row_number}: {key}")
            seen.add(key)
            for col, value in row.items():
                if col.endswith("_float") and value:
                    if not math.isfinite(float(value)):
                        raise ValueError(f"Nonfinite {col} at line {row_number}")
            n += 1
    return {"path": str(p), "rows": n, "sha256": sha256_file(p), "bytes": p.stat().st_size}


def validate_quartet_keys(rows: Iterable[Mapping[str, str]], *, id_key: str = "qid", arm_key: str = "arm") -> int:
    arms = {"00", "10", "01", "11"}
    groups: dict[str, set[str]] = {}
    for row in rows:
        qid, arm = row[id_key], row[arm_key]
        if arm not in arms:
            raise ValueError(f"Unknown quartet arm: {arm}")
        group = groups.setdefault(qid, set())
        if arm in group:
            raise ValueError(f"Duplicate quartet arm {arm} for {qid}")
        group.add(arm)
    incomplete = [qid for qid, got in groups.items() if got != arms]
    if incomplete:
        raise ValueError(f"Incomplete quartet coverage: {len(incomplete)} qids")
    return len(groups)
