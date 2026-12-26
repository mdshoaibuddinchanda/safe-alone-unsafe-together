"""Reproducible local Git identity and uncommitted-change hashing."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
from typing import Any


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args], check=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def collect_git_provenance(repo_root: str | Path) -> dict[str, Any]:
    """Return HEAD and a SHA-256 over tracked diffs plus nonignored untracked files.

    The diff is always hashed, including the empty clean diff. This makes clean
    and modified states distinguishable without retroactively changing old runs.
    Ignored files are excluded through Git's normal exclude rules.
    """
    root = Path(repo_root).resolve()
    commit = _git(root, "rev-parse", "--verify", "HEAD").decode("ascii").strip()
    tracked_diff = _git(root, "diff", "--binary", "--no-ext-diff", "HEAD", "--")
    untracked_raw = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    paths = sorted(path for path in untracked_raw.split(b"\0") if path)
    digest = hashlib.sha256(b"rl_safety_dirty_diff_v1\0")
    digest.update(tracked_diff)
    for rel_bytes in paths:
        rel = rel_bytes.decode("utf-8", errors="surrogateescape")
        path = root / rel
        if path.is_file():
            digest.update(b"untracked\0" + rel_bytes + b"\0")
            digest.update(path.read_bytes())
        elif path.is_symlink():
            digest.update(b"symlink\0" + rel_bytes + b"\0")
            digest.update(str(path.readlink()).encode("utf-8", errors="surrogateescape"))
    return {
        "git_commit": commit,
        "dirty_diff_sha": digest.hexdigest(),
        "dirty": bool(tracked_diff or paths),
        "uncommitted_paths": [path.decode("utf-8", errors="replace") for path in paths],
    }
