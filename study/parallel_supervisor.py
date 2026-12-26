"""Six-slot execution coordinator. Frozen scientific files are never edited."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import collections,csv,json,sqlite3,subprocess,sys,time
import psutil
from pathlib import Path
from study_paths import ROOT as R, CONFIG, OUTPUT
S=Path(__file__).resolve().parent;O=OUTPUT/"operations"
from main_supervisor import run_start
from main_contract import verify_protocol,sha
from execution_guard import StudyGuard,exclusive_run
SLOTS=6
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf-8")
    for _ in range(100):
        try:os.replace(t,p);return
        except PermissionError:time.sleep(.05)
    raise RuntimeError("Cannot publish "+str(p))
def event(msg,**kw):
    with (O/"parallel_events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(utc=time.time(),event=msg,**kw))+"\n")
def initialize_journal(db):
    db.execute("CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, job TEXT, kind TEXT, pid INTEGER, start REAL, end REAL, status TEXT, code INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS completed (job TEXT PRIMARY KEY, sha TEXT, elapsed REAL)")
    db.execute("CREATE TABLE IF NOT EXISTS main_evaluations (job TEXT, block INTEGER, receipt TEXT, PRIMARY KEY(job,block))")
    db.commit()
def main():
    # Adopt surviving job runners after a coordinator crash. Never duplicate a fit.
    class Adopted:
        def __init__(self,p,job):
            self.proc=p;self.pid=p.pid;self.born=p.create_time();self.job=job
        def poll(self):
            try:
                if self.proc.is_running() and self.proc.create_time()==self.born:return None
            except psutil.Error:pass
            try:
                st=read(O/"parallel_state"/(self.job+".json"))
                return 0 if st.get("stage")=="complete" and len(st.get("verified_blocks",{}))==12 else 1
            except (OSError,ValueError):return 1
        def wait(self):
            while self.poll() is None:time.sleep(5)
            return self.poll()
    runners={}
    for proc in psutil.process_iter(["pid","cmdline","ppid"]):
        try:
            args=proc.info["cmdline"] or []
            if any(str(R).lower() in x.lower() and Path(x).name.lower()=="parallel_job.py" for x in args):
                job=args[args.index("--id")+1]
                runners[proc.pid]=(proc,job,proc.info["ppid"])
        except (psutil.Error,ValueError,IndexError):pass
    roots=[(p,j) for pid,(p,j,parent) in runners.items() if parent not in runners]
    # An orphaned training child without its runner must finish before admission.
    for proc in psutil.process_iter(["pid","cmdline"]):
        try:
            args=proc.info["cmdline"] or []
            if any(str(R).lower() in x.lower() and Path(x).name.lower()=="main_worker.py" for x in args):
                ancestors={p.pid for p in proc.parents()}
                if not ancestors.intersection(runners):
                    raise RuntimeError("Orphan training worker still active: "+str(proc.pid))
        except psutil.NoSuchProcess:pass
    cfg=verify_protocol();guard=StudyGuard(OUTPUT,run_start()+1680*3600)
    with (CONFIG/"main_manifest_LOCKED.csv").open(encoding="utf-8",newline="") as f:jobs=list(csv.DictReader(f))
    jobs.sort(key=lambda j:(int(j["seed_block"])//10,j["track"],int(j["steps"]),int(j["seed_block"])))
    active={};failures=[];eval_retries=collections.Counter();byjob={j["id"]:j for j in jobs};started=time.time();lastsample=0
    for proc,job in roots:
        if job in active:raise RuntimeError("Duplicate surviving job "+job)
        active[job]=(Adopted(proc,job),None)
        event("adopted",job=job,pid=proc.pid)
    db=sqlite3.connect(OUTPUT/"execution_journal.sqlite",timeout=60)
    assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    initialize_journal(db)
    def counts():
        return (db.execute("SELECT count(*) FROM completed WHERE job LIKE 'main-%'").fetchone()[0],
                db.execute("SELECT count(*) FROM main_evaluations").fetchone()[0])
    def sync(job):
        folder=OUTPUT/"fits"/job;complete=folder/"complete.json"
        if complete.exists() and not db.execute("SELECT 1 FROM completed WHERE job=?",(job,)).fetchone():
            c=read(complete)
            if sha(folder/"final_policy.pt")!=c["final_sha256"]:raise RuntimeError("Invalid policy "+job)
            db.execute("INSERT OR REPLACE INTO completed VALUES(?,?,?)",(job,c["final_sha256"],c["elapsed_s"]))
            db.execute("UPDATE attempts SET status='complete',end=? WHERE job=? AND status IN ('running','launching')",(time.time(),job))
            db.commit()
            mf=OUTPUT/"checkpoint_manifest.json";manifest=read(mf) if mf.exists() else {}
            manifest[job]={p.name:sha(p) for p in sorted(folder.glob("*.pt"))}
            save(mf,manifest)
        state=O/"parallel_state"/(job+".json")
        if state.exists():
            try:v=read(state)
            except (OSError,ValueError):return
            for b,h in v.get("verified_blocks",{}).items():
                b=int(b)
                old=db.execute("SELECT receipt FROM main_evaluations WHERE job=? AND block=?",(job,b)).fetchone()
                if old:
                    if old[0]!=h:raise RuntimeError("Receipt changed "+job)
                    continue
                p=folder/"evaluation"/f"reset-{b:03}.receipt.json"
                if not 0<=b<12 or sha(p)!=h:raise RuntimeError("Invalid receipt "+job)
                db.execute("INSERT INTO main_evaluations VALUES(?,?,?)",(job,b,h))
            db.commit()
    try:
        # Reconcile completed files left by an interrupted sequential supervisor.
        for j in jobs:sync(j["id"])
        pending=[]
        for j in jobs:
            job=j["id"];folder=OUTPUT/"fits"/job
            n=db.execute("SELECT count(*) FROM main_evaluations WHERE job=?",(job,)).fetchone()[0]
            if job in active:continue
            if n==12:continue
            old=db.execute("SELECT id,status FROM attempts WHERE job=? ORDER BY id DESC LIMIT 1",(job,)).fetchone()
            if old and old[1] in ("running","launching"):
                if not (folder/"complete.json").exists():
                    if old[1]=="launching" or not (folder/"latest.json").exists():raise RuntimeError("Uncertain attempt "+job)
                    ptr=read(folder/"latest.json");p=folder/ptr["path"]
                    if p.parent!=folder or not p.is_file() or sha(p)!=ptr["sha256"]:raise RuntimeError("Invalid checkpoint "+job)
                    db.execute("UPDATE attempts SET status='interrupted',end=? WHERE id=?",(time.time(),old[0]));db.commit()
            pending.append(j)
        event("started",slots=SLOTS,pending=len(pending))
        def launch(j):
            job=j["id"];folder=OUTPUT/"fits"/job;training=not (folder/"complete.json").exists()
            cmd=[sys.executable,str(S/"parallel_job.py"),"--authorize-main","--id",job];aid=None
            if training:
                old=db.execute("SELECT id,status FROM attempts WHERE job=? ORDER BY id DESC LIMIT 1",(job,)).fetchone()
                resume=(folder/"latest.json").exists()
                if old and not resume:raise RuntimeError("No verified resume point "+job)
                if resume:
                    ptr=read(folder/"latest.json");p=folder/ptr["path"]
                    if p.parent!=folder or sha(p)!=ptr["sha256"]:raise RuntimeError("Invalid resume point "+job)
                db.execute("BEGIN IMMEDIATE")
                n=db.execute("SELECT count(*) FROM attempts WHERE job LIKE 'main-%'").fetchone()[0]
                total=db.execute("SELECT count(*) FROM attempts").fetchone()[0]
                if n>=270 or total>=300:
                    db.rollback();raise RuntimeError("Attempt cap reached")
                cur=db.execute("INSERT INTO attempts(job,kind,start,status) VALUES(?,?,?,'launching')",(job,"resume" if resume else "start",time.time()))
                aid=cur.lastrowid;db.commit();cmd.append("--train")
                if resume:cmd.append("--resume")
            logdir=O/"parallel_logs";logdir.mkdir(exist_ok=True)
            with (logdir/(job+".log")).open("ab") as f:
                p=subprocess.Popen(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            if aid:
                db.execute("UPDATE attempts SET pid=?,status='running' WHERE id=?",(p.pid,aid));db.commit()
            active[job]=(p,aid);event("launched",job=job,pid=p.pid,training=training)
        def surviving_runner(job):
            matches=[]
            for proc in psutil.process_iter(["pid","ppid","cmdline"]):
                try:
                    args=proc.info["cmdline"] or []
                    if "--id" not in args or args[args.index("--id")+1]!=job:continue
                    if any(str(R).lower() in x.lower() and Path(x).name.lower()=="parallel_job.py" for x in args):
                        matches.append(proc)
                except (psutil.Error,IndexError):pass
            ids={p.pid for p in matches}
            return next((p for p in matches if p.ppid() not in ids),None)
        while pending or active:
            for job,(p,aid) in list(active.items()):
                sync(job)
                code=p.poll()
                if code is None:continue
                sync(job)
                n=db.execute("SELECT count(*) FROM main_evaluations WHERE job=?",(job,)).fetchone()[0]
                if code or n!=12:
                    survivor=surviving_runner(job)
                    if survivor is not None:
                        active[job]=(Adopted(survivor,job),aid)
                        event("adopted_survivor",job=job,pid=survivor.pid)
                        continue
                    folder=OUTPUT/"fits"/job
                    if (folder/"complete.json").exists() and n<12 and eval_retries[job]<2:
                        c=read(folder/"complete.json")
                        if sha(folder/"final_policy.pt")!=c["final_sha256"]:raise RuntimeError("Invalid completed policy "+job)
                        eval_retries[job]+=1
                        pending.insert(0,byjob[job])
                        event("retry_evaluation_only",job=job,code=code,blocks=n)
                    else:
                        failures.append(job);event("job_failed",job=job,code=code,blocks=n)
                        if aid and not (folder/"complete.json").exists():
                            db.execute("UPDATE attempts SET status='failed',end=?,code=? WHERE id=?",(time.time(),code,aid));db.commit()
                else:event("job_complete",job=job)
                del active[job]
            try:res=guard()
            except RuntimeError:
                failures.append("hard resource guard");event("resource_guard_stopping")
                res=dict(study_bytes=guard.used,free_disk_bytes=psutil.disk_usage(str(R)).free,
                         available_ram_bytes=psutil.virtual_memory().available)
            if res["study_bytes"]>143_000_000_000 or res["free_disk_bytes"]<47_000_000_000 or res["available_ram_bytes"]<4_000_000_000:
                if not failures:event("admissions_paused",resources=res)
                failures.append("resource guard")
            if not failures:
                while pending and len(active)<SLOTS:launch(pending.pop(0))
            completed,blocks=counts()
            status=dict(slots=SLOTS,active_jobs=list(active),completed_fits=completed,remaining_fits=270-completed,
                completed_blocks=blocks,total_blocks=3240,utc=time.time(),**res,failures=failures)
            save(O/"parallel_progress.json",status)
            save(OUTPUT/"live_progress.json",dict(stage="main_parallel",job=None,completed=completed,evaluated_blocks=blocks,utc=time.time(),**res))
            if time.time()-lastsample>=60:
                with (O/"parallel_resources.csv").open("a",encoding="utf-8",newline="") as f:
                    csv.writer(f).writerow((time.time(),psutil.cpu_percent(),res["available_ram_bytes"],res["free_disk_bytes"],res["study_bytes"],len(active)))
                lastsample=time.time()
            for tr in ("LL0","LLW","IBN"):
                for steps in sorted({j["steps"] for j in jobs if j["track"]==tr},key=int):
                    for block in range(3):
                        subset=[j for j in jobs if j["track"]==tr and j["steps"]==steps and int(j["seed_block"])//10==block]
                        if len(subset)!=10:continue
                        path=OUTPUT/"cohort_reports"/f"{tr}-{steps}-{block}.json"
                        if path.exists():continue
                        if not all(db.execute("SELECT count(*) FROM main_evaluations WHERE job=?",(j["id"],)).fetchone()[0]==12 for j in subset):continue
                        cs=[read(OUTPUT/"fits"/j["id"]/"complete.json") for j in subset]
                        save(path,dict(track=tr,steps=int(steps),block=block,fits=10,
                            competent=sum(c["clean_success"]/c["clean_n"]>=(.9 if tr=="IBN" else .6) for c in cs),
                            utc=time.time(),elapsed_s=time.time()-started,**res))
            if failures and not active:raise RuntimeError("Admissions stopped: "+str(failures))
            if active:time.sleep(10)
        completed,blocks=counts()
        if (completed,blocks)!=(270,3240):raise RuntimeError("Incomplete study")
        save(OUTPUT/"live_progress.json",dict(stage="main_complete",job=None,completed=completed,evaluated_blocks=blocks,utc=time.time(),**guard(force=True)))
        event("main_complete",fits=completed,blocks=blocks)
    finally:
        # Preserve healthy jobs on coordinator errors; each child enforces the hard guard.
        for proc,_ in active.values():proc.wait()
        db.close()
if __name__=="__main__":
    try:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("--authorize-main",action="store_true",required=True)
        parser.parse_args()
        OUTPUT.mkdir(parents=True,exist_ok=True);O.mkdir(parents=True,exist_ok=True)
        with exclusive_run(OUTPUT):main()
        save(O/"pipeline_complete.json",dict(status="complete",utc=time.time()))
    except Exception as e:
        if O.exists():
            event("stopped",error=repr(e));save(O/"parallel_blocked.json",dict(error=repr(e),utc=time.time()))
        raise
