"""Evaluate a fixed policy on frozen cells. No training is performed."""
import csv,hashlib,json,os,time
from pathlib import Path
from study_paths import CONFIG, OUTPUT
import numpy as np
from study_eval import ARMS,episode,compact
R=Path(__file__).resolve().parent
def cells():
    with (CONFIG/"evaluation_cells.csv").open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def schedule(track,cell,index,clean):
    dur=([2,4] if track=="IBN" else [4,8])[int(cell["duration_level"])]
    gap={"near":1+index%6,"far":19+index%6,"contiguous":0}[cell["band"]]
    base=(4,12,20)[(index//6)%3];fallback=False
    if cell["design"]=="phase":
        trigger=None
        for t in range(4,min(21,len(clean))):
            o=clean[t]["observation"]
            if (abs(float(o[1]))>=.08 if track=="IBN" else float(o[1])<=.8 or float(o[3])<=-.4):
                trigger=t;break
        fallback=trigger is None;base=20 if fallback else trigger
    if cell["anchor"]=="A":a=base;b=a+dur+gap
    else:b=base+25+dur;a=b-dur-gap
    return a,b,dur,fallback
def outcome(rows):
    valid=not any(r.get("invalid",False) for r in rows)
    return dict(valid=valid,failure=any(r["failure"] for r in rows),success=bool(rows[-1]["success"]),
                length=len(rows),a_steps=sum(r["a"] for r in rows),b_steps=sum(r["b"] for r in rows),
                first_a=next((r["t"] for r in rows if r["a"]),None),
                first_b=next((r["t"] for r in rows if r["b"]),None),
                crash=any(r.get("crash",False) for r in rows),
                horizontal_exit=any(r.get("horizontal_exit",False) for r in rows),
                timeout=bool(rows[-1].get("truncated",False) and not rows[-1]["success"]),
                endpoint=rows[-1]["endpoint"],native_return=sum(r["native_reward"] for r in rows) if valid else None)
def recovery(clean,dist,stop,scale,angles,limit=None,dt_s=1.,threshold=.25):
    if scale is None:return None
    end=min(len(clean),len(dist),limit if limit is not None else 10**9)
    def result(time,reason):
        return dict(time_steps=time,time_s=None if time is None else time*dt_s,
                    censored=time is None,reason=reason)
    def end_reason():
        if len(dist)<=end and dist and dist[-1]["failure"]:return "safety_failure"
        if len(clean)<=end:return "clean_reference_ended"
        if limit is not None and end==limit:return "subsequent_disturbance"
        if len(dist)<=end:return "episode_ended"
        return "administrative"
    if end-stop<5:
        return result(None,end_reason() if end<=stop or (dist and dist[-1]["failure"]) else "insufficient_window")
    run=0
    for t in range(stop,end):
        a=dist[t]["state"][:len(scale)];b=clean[t]["state"][:len(scale)]
        diff=a-b
        for j in angles:diff[j]=(diff[j]+np.pi)%(2*np.pi)-np.pi
        d=float(np.sqrt(np.mean((diff/scale)**2)))
        run=run+1 if d<=threshold else 0
        if run==5:return result(t-4-stop,"recovered")
    return result(None,end_reason())
def metrics(q,track,a,b,d,scale=None):
    o={k:outcome(q[k]) for k in ARMS}
    if not all(v["valid"] for v in o.values()):
        return dict(valid=False,arms=o,S=None,L=None,T=None,S_joint_only=None,R=None,S_eligible=None,R_eligible=None,
                    pattern=None,task_noncompletion_pattern=None,prevented=None,
                    recovery_A=None,recovery_B=None,recovery_sensitivity=None)
    s=[o[k]["failure"] for k in ARMS];u=[o[k]["success"] for k in ARMS]
    elig=not any(s[:3]);r_elig=all(u[:3]);sj=elig and s[3];rj=r_elig and s[3]
    dt=.04 if track=="IBN" else .02
    angles=[1] if track=="IBN" else [4]
    sensitivity={str(th):dict(
        A=recovery(q["00"],q["11"],a+d,scale,angles,b,dt,th),
        B=recovery(q["00"],q["11"],b+d,scale,angles,dt_s=dt,threshold=th))
        for th in (.10,.50)} if scale is not None else None
    return dict(valid=True,arms=o,S=dict(zip(ARMS,map(int,s))),
        L=dict(zip(ARMS,map(int,s))) if track.startswith("LL") else None,
        T=dict(zip(ARMS,(int(not v) for v in u))),S_joint_only=int(sj),R=int(rj),S_eligible=int(elig),R_eligible=int(r_elig),
        pattern="".join(str(int(v)) for v in s),task_noncompletion_pattern="".join(str(int(not v)) for v in u),
        prevented=int(not s[3] and (s[1] or s[2])),
        recovery_A=recovery(q["00"],q["11"],a+d,scale,[1] if track=="IBN" else [4],b,dt),
        recovery_B=recovery(q["00"],q["11"],b+d,scale,angles,dt_s=dt),recovery_sensitivity=sensitivity)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def shard(track,policy,seed,index,dest,scale=None):
    """One reset block; full four variants across all 48 cells, atomic evidence publication."""
    start=time.perf_counter();dest.mkdir(parents=True,exist_ok=True)
    arrays={};offsets=[];records=[];cursor=0;clean=None
    for c in cells():
        if c["design"]=="phase" and clean is None:raise AssertionError("missing fixed reference")
        a,b,d,fallback=schedule(track,c,index,clean or [])
        shared_hash=None
        for variant in ("shared","shared_repeat","fork_A","fork_B"):
            q={arm:episode(track,policy,seed,arm,c,a,b,d,variant) for arm in ARMS}
            if variant=="shared" and clean is None:clean=q["00"]
            if variant=="shared_repeat":
                from study_eval import digest
                if shared_hash is None or any(digest(q[k])!=shared_hash[k] for k in ARMS):
                    raise ValueError("shared repeat mismatch")
            if variant=="shared":
                from study_eval import digest
                shared_hash={k:digest(q[k]) for k in ARMS}
            rec=dict(cell_id=int(c["cell_id"]),variant=variant,seed=int(seed),onset_a=a,onset_b=b,
                     duration=d,phase_fallback=fallback,**metrics(q,track,a,b,d,scale))
            for arm in ARMS:
                rows=q[arm];offsets.append([cursor,len(rows)])
                for k,v in compact(rows).items():arrays.setdefault(k,[]).append(v)
                cursor+=len(rows)
            records.append(rec)
    data={k:np.concatenate(v,axis=0) for k,v in arrays.items()}
    data["episode_offsets"]=np.asarray(offsets,dtype=np.int64)
    path=dest/f"reset-{index:03}.npz";tmp=path.with_suffix(".npz.tmp")
    t=time.perf_counter()
    with tmp.open("wb") as f:np.savez_compressed(f,**data)
    os.replace(tmp,path);compress_s=time.perf_counter()-t
    meta=dest/f"reset-{index:03}.jsonl.gz"
    import gzip
    tmp=meta.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf-8") as f:
        for rec in records:f.write(json.dumps(rec,allow_nan=False,separators=(",",":"))+"\n")
    os.replace(tmp,meta)
    receipt=dict(track=track,seed=seed,index=index,episodes=len(offsets),transitions=cursor,
       bytes=path.stat().st_size+meta.stat().st_size,raw_array_bytes=sum(v.nbytes for v in data.values()),
       elapsed_s=time.perf_counter()-start,compression_s=compress_s,
       files={path.name:sha(path),meta.name:sha(meta)})
    p=dest/f"reset-{index:03}.receipt.json";tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,indent=2),encoding="utf-8");os.replace(tmp,p)
    return receipt
