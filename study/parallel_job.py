"""Execute one authorized frozen job, without writing the shared journal."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import argparse,csv,json,sys,subprocess,time
from pathlib import Path
from study_paths import ROOT as R, CONFIG, OUTPUT
S=Path(__file__).resolve().parent;O=OUTPUT/"operations"
from main_contract import sha,verify_protocol
from execution_guard import StudyGuard

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    for _ in range(100):
        try:os.replace(tmp,path);return
        except PermissionError:time.sleep(.05)
    raise RuntimeError("Cannot publish status")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-main",action="store_true",required=True);p.add_argument("--id",required=True);p.add_argument("--train",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.resume and not a.train: p.error("--resume requires --train")
    cfg=verify_protocol()
    start=json.loads((OUTPUT/"run_identity.json").read_text(encoding="utf-8"))["start_epoch"]
    guard=StudyGuard(OUTPUT,start+1680*3600);guard(force=True)
    with (CONFIG/"main_manifest_LOCKED.csv").open(encoding="utf-8",newline="") as f:
        jobs=[j for j in csv.DictReader(f) if j["id"]==a.id]
    if len(jobs)!=1:raise ValueError("Unknown job")
    import faulthandler
    faultpath=O/"parallel_logs"/("native-"+a.id+".log")
    faultpath.parent.mkdir(parents=True,exist_ok=True)
    faultfile=faultpath.open("a",encoding="utf-8")
    faulthandler.enable(file=faultfile,all_threads=True)
    j=jobs[0];folder=OUTPUT/"fits"/a.id
    state=O/"parallel_state"/(a.id+".json")
    verified={}
    def status(stage,**kw):
        save(state,dict(job=a.id,stage=stage,verified_blocks=verified,utc=time.time(),**kw))
    status("starting")
    if a.train:
        if (folder/"complete.json").exists():raise RuntimeError("Training already complete")
        env=dict(os.environ,TEN_WEEK_MAIN_AUTHORIZATION=sha(CONFIG/"main_protocol_FINAL.json"),PYTHONFAULTHANDLER="1")
        cmd=[sys.executable,str(S/"main_worker.py"),"--id",a.id,"--authorize-main"]
        if a.resume:cmd.append("--resume")
        status("training")
        faultpath=O/"parallel_logs"/(a.id+".training.log")
        faultpath.parent.mkdir(parents=True,exist_ok=True)
        with faultpath.open("ab") as faultlog:
            proc=subprocess.Popen(cmd,env=env,cwd=R,stdout=faultlog,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                guard();time.sleep(5)
        except BaseException:
            if proc.poll() is None:
                import psutil
                try:
                    parent=psutil.Process(proc.pid)
                    children=parent.children(recursive=True)
                    for child in reversed(children):
                        try:child.terminate()
                        except psutil.NoSuchProcess:pass
                    proc.terminate();proc.wait(timeout=30)
                except (psutil.NoSuchProcess,ProcessLookupError):pass
            raise
        if proc.returncode:raise RuntimeError("Training failed: "+str(proc.returncode))
    c=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    if sha(folder/"final_policy.pt")!=c["final_sha256"]:raise RuntimeError("Policy checksum mismatch")
    import study_env
    import torch,numpy as np,sqlite3
    torch.set_num_threads(1)
    from rl_safety.algorithms.ppo import PPO,PPOConfig
    from evaluate_policy import shard
    from verify_shards import verify
    tr=j["track"];dim,actions=(4,2) if tr=="IBN" else (8,4)
    st=torch.load(folder/"final_policy.pt",map_location="cpu",weights_only=False)["policy"]
    model=PPO(dim,actions,discrete=True,config=PPOConfig(**st["config"]))
    model.load_state_dict(st)
    policy=lambda obs,t:model.act(obs,deterministic=True)[0]
    scale=json.loads((CONFIG/"recovery_scales_FROZEN.json").read_text(encoding="utf-8"))["scales"][tr]
    db=sqlite3.connect("file:"+str(OUTPUT/"execution_journal.sqlite").replace("\\","/")+"?mode=ro",uri=True,timeout=60)
    try:known=dict(db.execute("SELECT block,receipt FROM main_evaluations WHERE job=?",(a.id,)))
    finally:db.close()
    for block in range(12):
        guard()
        base=folder/"evaluation"/f"reset-{block:03}"
        receipt=base.with_suffix(".receipt.json")
        if block in known:
            if not receipt.exists() or sha(receipt)!=known[block]:raise RuntimeError("Journal receipt mismatch")
        else:
            if not receipt.exists():
                seed=21000000+(1 if tr=="IBN" else 0)*100000+int(j["seed_block"])*1000+block
                shard(tr,policy,seed,block,base.parent,np.asarray(scale["scale"]))
            checks=verify(base,scale)
            if checks["quartets"]!=192:raise RuntimeError("Incomplete shard")
        verified[str(block)]=sha(receipt)
        status("evaluation",block=block)
    status("complete")

if __name__=="__main__":
    main()
