"""One explicitly authorized main fit. The supervisor owns attempt accounting."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import argparse,csv,gzip,hashlib,json,time
from pathlib import Path
from study_paths import CONFIG, OUTPUT
import numpy as np
import torch
from study_env import make_env
from rl_safety.training import train_policy
from rl_safety.checkpoints.atomic import save_checkpoint as _save_checkpoint,verify_checkpoint
R=Path(__file__).resolve().parent
def save_checkpoint(path,payload):
    for attempt in range(100):
        try:return _save_checkpoint(path,payload)
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic_json(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf-8")
    for attempt in range(100):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def identity():
    h=hashlib.sha256()
    for p in (R/"study_env.py",R/"main_worker.py",CONFIG/"main_protocol_FINAL.json",
              CONFIG/"main_manifest_LOCKED.csv"):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--id",required=True);ap.add_argument("--resume",action="store_true");ap.add_argument("--authorize-main",action="store_true",required=True)
    args=ap.parse_args()
    from main_contract import verify_protocol
    verify_protocol()
    import os
    from main_contract import sha
    if os.environ.get("TEN_WEEK_MAIN_AUTHORIZATION")!=sha(CONFIG/"main_protocol_FINAL.json"): raise SystemExit("Missing explicit main authorization")
    with (CONFIG/"main_manifest_LOCKED.csv").open(encoding="utf-8",newline="") as f:
        matches=[j for j in csv.DictReader(f) if j["id"]==args.id]
    if len(matches)!=1:raise SystemExit("Only frozen main jobs are supported")
    job=matches[0];out=OUTPUT/"fits"/job["id"];out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():raise SystemExit("Job already complete")
    ident=identity();resume=None
    if args.resume:
        ptr=json.loads((out/"latest.json").read_text(encoding="utf-8"))
        path=out/ptr["path"]
        if path.parent!=out or not verify_checkpoint(path,ptr["sha256"]):
            raise SystemExit("Invalid recovery checkpoint")
        resume=torch.load(path,map_location="cpu",weights_only=False)
        if resume["identity"]!=ident or resume["job"]!=job:raise SystemExit("Recovery identity mismatch")
        resume=resume["state"]
    elif (out/"latest.json").exists():raise SystemExit("Existing checkpoint requires explicit resume")
    torch.set_num_threads(1)
    start=time.perf_counter()
    def checkpoint(step,state):
        path=out/f"checkpoint-{step:09d}.pt"
        meta=save_checkpoint(path,dict(identity=ident,job=job,state=state))
        atomic_json(out/"latest.json",dict(path=path.name,sha256=meta["sha256"],step=step,bytes=meta["bytes"]))
        return meta["bytes"]
    def progress(step):
        atomic_json(out/"progress.json",dict(step=step,elapsed_s=time.perf_counter()-start,utc=time.time()))
        if (OUTPUT/"pause.request").exists():raise RuntimeError("Resource pause requested")
    family=0 if job["track"].startswith("LL") else 1
    # Independent clean resets, shared only within the predeclared development seed block.
    clean=tuple(22000000+family*100000+int(job["seed_block"])*1000+i for i in range(200))
    # Keep reset seeds within uint32 for Gymnasium and disjoint from all training seeds.
    assert not clean or max(clean)<2**32
    res=train_policy("IB" if job["track"]=="IBN" else "LL",job["algorithm"],
        seed=int(job["seed"]),total_steps=int(job["steps"]),learning_rate=float(job["lr"]),
        device="cpu",threads=1,env_factory=lambda:make_env(job["track"]),
        checkpoint_callback=checkpoint,resume_state=resume,evaluation_reset_seeds=clean,
        progress_callback=progress,progress_interval_s=5)
    final=save_checkpoint(out/"final_policy.pt",dict(identity=ident,job=job,policy=res.policy_state))
    bins={}
    for row in res.training_metrics:
        k=(int(row["env_step"])//8192,str(row["record_type"]))
        b=bins.setdefault(k,dict(count=0,loss_sum=0.,loss_count=0,nan_count=0))
        b["count"]+=1;b["nan_count"]+=int(row.get("nan_count") or 0)
        if row.get("loss") is not None:
            b["loss_sum"]+=float(row["loss"]);b["loss_count"]+=1
    pm={k:v for k,v in res.performance_metrics.items() if k not in ("phase_timing_samples_s","inference_latency_histogram")}
    pm["phase_sample_counts"]={k:len(v) for k,v in res.performance_metrics["phase_timing_samples_s"].items()}
    ce=res.clean_evaluation
    result=dict(job=job,identity=ident,steps=res.steps,elapsed_s=time.perf_counter()-start,
        training_elapsed_s=res.elapsed_s,updates=res.update_count,
        clean_seeds=list(ce.reset_seeds) if ce else [],clean_success=list(ce.completed) if ce else [],
        clean_returns=list(ce.native_returns) if ce else [],clean_lengths=list(ce.lengths) if ce else [],
        episode_returns=list(res.episode_returns),episode_lengths=list(res.episode_lengths),
        terminated=res.terminated_episodes,truncated=res.truncated_episodes,
        training_bins=[dict(step_bin=k[0],record_type=k[1],**v) for k,v in sorted(bins.items())],
        performance=pm,final_checkpoint=final)
    with gzip.open(out/"training_evidence.json.gz.tmp","wt",encoding="utf-8") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
    os.replace(out/"training_evidence.json.gz.tmp",out/"training_evidence.json.gz")
    atomic_json(out/"complete.json",dict(job=job,identity=ident,steps=res.steps,
                elapsed_s=result["elapsed_s"],final_sha256=final["sha256"],
                clean_success=sum(ce.completed) if ce else None,clean_n=len(clean)))
    print(job["id"],"complete",round(result["elapsed_s"],2),flush=True)
if __name__=="__main__":main()
