"""Main execution requires an explicit authorization flag and a frozen protocol."""
import os
for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[n]="1"
import argparse,csv,json,hashlib,sqlite3,subprocess,sys,time
from pathlib import Path
from study_paths import CONFIG, OUTPUT
import psutil
import numpy as np
import torch
from main_contract import verify_protocol,sha
from evaluate_policy import shard
from verify_shards import verify
from execution_guard import StudyGuard,exclusive_run,verified_retry_checkpoint
from rl_safety.algorithms.ppo import PPO,PPOConfig
R=Path(__file__).resolve().parent
def save(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    for attempt in range(100):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def run_start():
    p=OUTPUT/"run_identity.json"
    if not p.exists():save(p,{"start_epoch":time.time(),"protocol_sha256":sha(CONFIG/"main_protocol_FINAL.json")})
    identity=json.loads(p.read_text(encoding="utf-8"))
    if identity["protocol_sha256"]!=sha(CONFIG/"main_protocol_FINAL.json"):raise RuntimeError("Run protocol changed")
    return identity["start_epoch"]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--authorize-main",action="store_true",required=True);ap.parse_args()
    cfg=verify_protocol();auth=sha(CONFIG/"main_protocol_FINAL.json");torch.set_num_threads(1)
    start=run_start();guard=StudyGuard(OUTPUT,start+1680*3600)
    scales=json.loads((CONFIG/"recovery_scales_FROZEN.json").read_text(encoding="utf-8"))["scales"]
    with (CONFIG/"main_manifest_LOCKED.csv").open(encoding="utf-8",newline="") as f:jobs=list(csv.DictReader(f))
    jobs.sort(key=lambda j:(int(j["seed_block"])//10,j["track"],int(j["steps"]),int(j["seed_block"])))
    db=sqlite3.connect(OUTPUT/"execution_journal.sqlite",timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, job TEXT, kind TEXT, pid INTEGER, start REAL, end REAL, status TEXT, code INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS completed (job TEXT PRIMARY KEY, sha TEXT, elapsed REAL)")
    db.execute("CREATE TABLE IF NOT EXISTS main_evaluations (job TEXT, block INTEGER, receipt TEXT, PRIMARY KEY(job,block))")
    db.commit()
    def progress(job,stage,block=None):
        v=guard(force=True);v.update(stage=stage,job=job,block=block,utc=time.time(),
            completed=db.execute("SELECT count(*) FROM completed WHERE job LIKE 'main-%'").fetchone()[0],
            evaluated_blocks=db.execute("SELECT count(*) FROM main_evaluations").fetchone()[0])
        save(OUTPUT/"live_progress.json",v)
        with (OUTPUT/"resource_telemetry.csv").open("a",encoding="utf-8",newline="") as f:
            csv.writer(f).writerow((time.time(),job,v["free_disk_bytes"],v["study_bytes"],
                                    v["available_ram_bytes"],psutil.cpu_percent()))
    def fail(job,e):
        with (OUTPUT/"failure_log.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(job=job,error=str(e),utc=time.time()))+"\n")
    try:
        for j in jobs:
            job=j["id"];out=OUTPUT/"fits"/job
            progress(job,"main_training")
            while not (out/"complete.json").exists():
                db.execute("BEGIN IMMEDIATE")
                old=db.execute("SELECT pid,status FROM attempts WHERE job=? ORDER BY id DESC LIMIT 1",(job,)).fetchone()
                if old and old[1]=="launching" and not old[0]:
                    db.rollback();raise RuntimeError("Unresolved launch record: "+job)
                if old and old[1] in ("running","launching") and old[0] and psutil.pid_exists(old[0]):
                    db.rollback();raise RuntimeError("Existing worker may still be active: "+job)
                resume=(out/"latest.json").exists()
                if old and not resume:db.rollback();raise RuntimeError("No verified checkpoint to resume: "+job)
                n=db.execute("SELECT count(*) FROM attempts WHERE job LIKE 'main-%'").fetchone()[0]
                total=db.execute("SELECT count(*) FROM attempts").fetchone()[0]
                if n>=270 or total>=300:db.rollback();raise RuntimeError("Fit attempt budget exhausted")
                cur=db.execute("INSERT INTO attempts(job,kind,start,status) VALUES(?,?,?,?)",
                               (job,"resume" if resume else "start",time.time(),"launching"))
                aid=cur.lastrowid;db.commit()
                cmd=[sys.executable,str(R/"main_worker.py"),"--id",job,"--authorize-main"]+(["--resume"] if resume else [])
                env=dict(os.environ,TEN_WEEK_MAIN_AUTHORIZATION=auth)
                logpath=OUTPUT/"main_worker_stdout.log"
                with logpath.open("ab") as log:
                    offset=log.tell()
                    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
                    db.execute("UPDATE attempts SET pid=?,status='running' WHERE id=?",(p.pid,aid));db.commit()
                    try:
                        while p.poll() is None:
                            guard();time.sleep(10)
                    except BaseException:
                        if p.poll() is None:p.terminate();p.wait(timeout=30)
                        db.execute("UPDATE attempts SET end=?,status='paused',code=? WHERE id=?",(time.time(),p.returncode,aid));db.commit();raise
                    code=p.wait()
                db.execute("UPDATE attempts SET end=?,status=?,code=? WHERE id=?",
                           (time.time(),"complete" if code==0 else "failed",code,aid));db.commit()
                if code or not (out/"complete.json").exists():
                    fail(job,"worker exit "+str(code))
                    with logpath.open("rb") as log:
                        log.seek(offset);message=log.read().decode("utf-8",errors="replace")
                    tries=db.execute("SELECT count(*) FROM attempts WHERE job=?",(job,)).fetchone()[0]
                    if verified_retry_checkpoint(out,message,tries):
                        guard(force=True);continue
                    raise RuntimeError("Worker failed: "+job)
            c=json.loads((out/"complete.json").read_text(encoding="utf-8"))
            if sha(out/"final_policy.pt")!=c["final_sha256"]:raise RuntimeError("Policy checksum: "+job)
            db.execute("INSERT OR REPLACE INTO completed VALUES(?,?,?)",(job,c["final_sha256"],c["elapsed_s"]));db.commit()
            ck={p.name:sha(p) for p in sorted(out.glob("*.pt"))}
            mf=OUTPUT/"checkpoint_manifest.json"
            prior=json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
            prior[job]=ck;save(mf,prior)
            tr=j["track"];dim,actions=(4,2) if tr=="IBN" else (8,4)
            st=torch.load(out/"final_policy.pt",map_location="cpu",weights_only=False)["policy"]
            model=PPO(dim,actions,discrete=True,config=PPOConfig(**st["config"]));model.load_state_dict(st)
            policy=lambda obs,t:model.act(obs,deterministic=True)[0]
            for block in range(12):
                progress(job,"main_evaluation",block)
                seed=21000000+(1 if tr=="IBN" else 0)*100000+int(j["seed_block"])*1000+block
                dest=out/"evaluation";base=dest/f"reset-{block:03}"
                receipt=base.with_suffix(".receipt.json")
                if not receipt.exists():
                    shard(tr,policy,seed,block,dest,np.asarray(scales[tr]["scale"]))
                checks=verify(base,scales[tr])
                if checks["quartets"]!=192:raise RuntimeError("Incomplete evaluation shard")
                db.execute("INSERT OR REPLACE INTO main_evaluations VALUES(?,?,?)",(job,block,sha(receipt)));db.commit()
            progress(job,"main_fit_complete")
            if int(j["seed_block"])%10==9:
                cohort=[x for x in jobs if x["track"]==tr and x["steps"]==j["steps"]
                        and int(x["seed_block"])//10==int(j["seed_block"])//10]
                cs=[json.loads((OUTPUT/"fits"/x["id"]/"complete.json").read_text(encoding="utf-8")) for x in cohort]
                threshold=.9 if tr=="IBN" else .6
                report=dict(track=tr,steps=int(j["steps"]),block=int(j["seed_block"])//10,
                    fits=len(cs),competent=sum(c["clean_success"]/c["clean_n"]>=threshold for c in cs),
                    utc=time.time(),elapsed_s=time.time()-start,**guard())
                folder=OUTPUT/"cohort_reports";folder.mkdir(exist_ok=True)
                save(folder/(tr+"-"+j["steps"]+"-"+str(report["block"])+".json"),report)
        progress(None,"main_complete")
    except BaseException as e:
        fail("main_supervisor",e);raise
    finally:db.close()
if __name__=="__main__":
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with exclusive_run(OUTPUT):main()
