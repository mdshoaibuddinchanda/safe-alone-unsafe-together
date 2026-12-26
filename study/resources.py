"""Summarize measured worker times and storage from completed runs."""
import csv,json,zipfile
from study_paths import OUTPUT

def main():
    rows=[];npy_bytes=npz_bytes=0
    for folder in sorted((OUTPUT/"fits").iterdir()):
        if not folder.is_dir():continue
        c=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
        receipts=[json.loads(p.read_text(encoding="utf-8")) for p in (folder/"evaluation").glob("*.receipt.json")]
        if len(receipts)!=12:raise ValueError(f"Incomplete evaluation: {folder.name}")
        for p in (folder/"evaluation").glob("*.npz"):
            npz_bytes+=p.stat().st_size
            with zipfile.ZipFile(p) as z:npy_bytes+=sum(i.file_size for i in z.infolist())
        rows.append(dict(job=folder.name,track=c["job"]["track"],steps=c["steps"],
            training_and_clean_seconds=c["elapsed_s"],evaluation_shard_seconds=sum(r["elapsed_s"] for r in receipts),
            evaluation_transitions=sum(r["transitions"] for r in receipts),evaluation_bytes=sum(r["bytes"] for r in receipts),
            checkpoint_bytes=sum(p.stat().st_size for p in folder.glob("*.pt"))))
    if not rows:raise ValueError("No completed policies")
    out=OUTPUT/"tables";out.mkdir(parents=True,exist_ok=True)
    with (out/"runtime_by_policy.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    total=lambda k:sum(r[k] for r in rows)
    d=dict(policies=len(rows),planned_training_transitions=total("steps"),evaluation_transitions=total("evaluation_transitions"),
        training_and_clean_worker_hours=total("training_and_clean_seconds")/3600,
        evaluation_worker_hours=total("evaluation_shard_seconds")/3600,compressed_shard_bytes=total("evaluation_bytes"),
        checkpoint_bytes=total("checkpoint_bytes"),npz_bytes=npz_bytes,uncompressed_npy_bytes=npy_bytes)
    (out/"resource_reconstruction.json").write_text(json.dumps(d,indent=2),encoding="utf-8")
    print(json.dumps(d,indent=2))
if __name__=="__main__":main()
