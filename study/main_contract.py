"""Verify the released immutable scientific configuration and source."""
import hashlib
import json
from study_paths import CONFIG, ROOT

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()

def verify_protocol():
    protocol=CONFIG/"main_protocol_FINAL.json"
    if sha(protocol)!="2639a0434bb47ff12055411d0dfe2ba310a8a157636ad86cb37748693c7054df":
        raise RuntimeError("Frozen protocol checksum mismatch")
    cfg=json.loads(protocol.read_text(encoding="utf-8"))
    for name in ("main_manifest_LOCKED.csv","evaluation_cells.csv","recovery_scales_FROZEN.json","source_snapshot_hashes.json"):
        if sha(CONFIG/name)!=cfg["artifact_sha256"][name]:raise RuntimeError("Changed configuration: "+name)
    original=json.loads((CONFIG/"source_snapshot_hashes.json").read_text(encoding="utf-8"))
    for name,expected in original.items():
        if sha(ROOT/name)!=expected:raise RuntimeError("Changed study source: "+name)
    return cfg
