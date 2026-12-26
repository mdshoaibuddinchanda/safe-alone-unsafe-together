"""Atomic checkpoint publication and checksum registry."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> dict[str, object]:
    """Save a local trusted checkpoint atomically, then reopen and checksum it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".partial", dir=target.parent)
    os.close(fd)
    temp = Path(name)
    try:
        torch.save(payload, temp)
        # Windows requires a writable descriptor for FlushFileBuffers/fsync.
        with temp.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        loaded = torch.load(temp, map_location="cpu", weights_only=False)
        if not isinstance(loaded, dict) or not loaded:
            raise IOError("Checkpoint reread validation failed")
        digest = _sha256_file(temp)
        os.replace(temp, target)
        return {"path": str(target), "sha256": digest, "bytes": target.stat().st_size}
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def verify_checkpoint(path: str | Path, expected_sha256: str) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    digest = _sha256_file(p)
    if digest != expected_sha256:
        return False
    try:
        value = torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(value, dict) and bool(value)
