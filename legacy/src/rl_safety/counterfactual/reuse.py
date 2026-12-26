"""Content-addressed trajectory reuse with exact-key and coupling-verification gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

from rl_safety.storage.atomic import atomic_write_bytes, atomic_write_json, sha256_file


@dataclass(frozen=True)
class TrajectoryIdentity:
    track: str
    policy_sha256: str
    source_sha256: str
    package_lock_sha256: str
    simulator_sha256: str
    wrapper_sha256: str
    initial_state_sha256: str
    environment_rng_sha256: str
    exogenous_stream_sha256: str
    action_mapping_sha256: str
    schedule_sha256: str
    evaluation_settings_sha256: str
    precision: str = "float64_native_state_float32_policy"

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name == "precision":
                continue
            if not value:
                raise ValueError(f"trajectory identity field {name} cannot be empty")
            if name.endswith("sha256") and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")

    @property
    def key(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TrajectoryCache:
    """Lossless content store; refuses use before exact replay coupling is certified."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _paths(self, identity: TrajectoryIdentity) -> tuple[Path, Path]:
        shard = self.root / identity.key[:2] / f"{identity.key}.bin"
        return shard, shard.with_suffix(".json")

    def get(self, identity: TrajectoryIdentity, *, exact_replay_verified: bool) -> bytes | None:
        if not exact_replay_verified:
            return None
        payload_path, metadata_path = self._paths(identity)
        if not payload_path.is_file() or not metadata_path.is_file():
            return None
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("identity_key") != identity.key or sha256_file(payload_path) != metadata.get("payload_sha256"):
            raise IOError("trajectory cache integrity or identity mismatch")
        return payload_path.read_bytes()

    def put(self, identity: TrajectoryIdentity, payload: bytes, *, exact_replay_verified: bool) -> bool:
        if not exact_replay_verified:
            return False
        payload_path, metadata_path = self._paths(identity)
        if payload_path.exists() or metadata_path.exists():
            existing = self.get(identity, exact_replay_verified=True)
            if existing != payload:
                raise ValueError("conflicting trajectory payload for identical verified identity")
            return False
        atomic_write_bytes(payload_path, payload)
        atomic_write_json(metadata_path, {
            "identity_key": identity.key,
            "identity": asdict(identity),
            "payload_sha256": sha256_file(payload_path),
            "payload_bytes": len(payload),
            "codec": "raw lossless bytes; caller declares trace serialization",
        })
        return True

    def get_or_compute(
        self,
        identity: TrajectoryIdentity,
        factory: Callable[[], bytes],
        *,
        exact_replay_verified: bool,
    ) -> tuple[bytes, bool]:
        cached = self.get(identity, exact_replay_verified=exact_replay_verified)
        if cached is not None:
            return cached, True
        payload = factory()
        if not isinstance(payload, bytes):
            raise TypeError("trajectory cache serializer must return lossless bytes")
        self.put(identity, payload, exact_replay_verified=exact_replay_verified)
        return payload, False
