"""Validated, lossless Parquet shard writing with Zstandard compression."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from .atomic import sha256_file


def write_parquet_atomic(
    path: str | Path,
    tables: Iterable[pa.Table],
    *,
    schema: pa.Schema,
    row_group_size: int = 65_536,
    overwrite: bool = False,
) -> dict[str, object]:
    """Write a single-file shard, reread it, verify schema/count/hash, then publish."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to replace existing validated shard: {target}")
    temp = target.with_name(f".{target.name}.{os.getpid()}.partial")
    rows = 0
    try:
        with pq.ParquetWriter(temp, schema, compression="zstd", use_dictionary=True) as writer:
            for table in tables:
                if not table.schema.equals(schema, check_metadata=True):
                    raise ValueError("Parquet input schema differs from frozen shard schema")
                writer.write_table(table, row_group_size=row_group_size)
                rows += table.num_rows
        with temp.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        reopened = pq.ParquetFile(temp)
        try:
            if reopened.schema_arrow != schema or reopened.metadata.num_rows != rows:
                raise IOError("Parquet reread validation failed")
        finally:
            reopened.close()
        digest = sha256_file(temp)
        os.replace(temp, target)
        return {"path": str(target), "sha256": digest, "rows": rows, "bytes": target.stat().st_size,
                "schema": str(schema), "codec": "zstd"}
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
