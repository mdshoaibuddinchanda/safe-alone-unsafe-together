"""Independent reconstruction of serialized quartet endpoints and recovery times."""
import argparse,gzip,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(base,scale=None):
    rec=json.loads(base.with_suffix(".receipt.json").read_text(encoding="utf-8"))
    for n,h in rec["files"].items():assert sha(base.parent/n)==h,(n,"hash")
    with np.load(base.with_suffix(".npz"),allow_pickle=False) as z:data={k:z[k] for k in z.files}
    with gzip.open(base.with_suffix(".jsonl.gz"),"rt",encoding="utf-8") as f:records=[json.loads(l) for l in f]
    off=data["episode_offsets"];assert len(off)==4*len(records)
    assert sum(int(n) for _,n in off)==rec["transitions"]
    counts=dict(quartets=0,arms=0,recovery_checks=0,repeat_checks=0,invalid_quartets=0)
    def segment(i):
        a,n=map(int,off[i]);return {k:v[a:a+n] for k,v in data.items() if k!="episode_offsets"}
    for i,r in enumerate(records):
        arms={};valid=True
        for j,k in enumerate(("00","10","01","11")):
            v=segment(i*4+j)
            assert len(v["t"])>0 and np.array_equal(v["t"],np.arange(len(v["t"])))
            out=r["arms"][k];s=bool(v["failure"].any());u=bool(v["success"][-1])
            ok=not bool(v["invalid"].any()) if "invalid" in v else True
            valid=valid and ok
            assert out.get("valid",True)==ok
            assert (s,u)==(out["failure"],out["success"])
            assert (len(v["t"]),int(v["a"].sum()),int(v["b"].sum()))==(out["length"],out["a_steps"],out["b_steps"])
            if ok:assert np.isclose(v["native_reward"].sum(),out["native_return"],rtol=1e-10,atol=1e-8)
            else:assert out["native_return"] is None
            arms[k]=(s,u);counts["arms"]+=1
        s=[arms[k][0] for k in ("00","10","01","11")]
        u=[arms[k][1] for k in ("00","10","01","11")]
        if valid:
            assert r["pattern"]=="".join(str(int(v)) for v in s)
            if "S_joint_only" in r:
                assert r["S"]==dict(zip(("00","10","01","11"),map(int,s)))
                assert r["T"]==dict(zip(("00","10","01","11"),(int(not v) for v in u)))
            assert (r.get("S_joint_only",r["S"]),r["R"],r["S_eligible"],r["R_eligible"])==(
                int(not any(s[:3]) and s[3]),int(all(u[:3]) and s[3]),int(not any(s[:3])),int(all(u[:3])))
        else:
            assert r.get("valid") is False and r["R"] is None
            counts["invalid_quartets"]+=1
        if r["variant"]=="shared_repeat":
            assert records[i-1]["variant"]=="shared" and records[i-1]["cell_id"]==r["cell_id"]
            for j in range(4):
                a,b=segment((i-1)*4+j),segment(i*4+j)
                for k in a:
                    assert np.array_equal(a[k],b[k],equal_nan=True) if a[k].dtype.kind in "fc" else np.array_equal(a[k],b[k])
            counts["repeat_checks"]+=1
        if scale is not None and valid:
            a,b=segment(i*4),segment(i*4+3);sd=np.asarray(scale["scale"]);angles=scale["angles"]
            for field,start,stop in (("A",r["onset_a"]+r["duration"],r["onset_b"]),
                                     ("B",r["onset_b"]+r["duration"],10**9)):
                n=min(len(a["t"]),len(b["t"]),stop)
                diff=b["state"][start:n,:len(sd)]-a["state"][start:n,:len(sd)]
                for j in angles:diff[:,j]=(diff[:,j]+np.pi)%(2*np.pi)-np.pi
                distance=np.sqrt(np.mean((diff/sd)**2,axis=1))
                for threshold in (.25,.10,.50):
                    good=distance<=threshold
                    hits=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,dtype=int),"valid")==5) if len(good)>=5 else []
                    expected=int(hits[0]) if len(hits) else None
                    observed=r["recovery_"+field] if threshold==.25 else r["recovery_sensitivity"][str(threshold)][field]
                    assert observed["time_steps"]==expected and observed["censored"]==(expected is None)
                    counts["recovery_checks"]+=1
        counts["quartets"]+=1
    return counts
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--shard",type=Path,required=True,help="Path without the .npz suffix")
    p.add_argument("--track",choices=("LL0","LLW","IBN"),required=True)
    from study_paths import CONFIG
    a=p.parse_args();scales=json.loads((CONFIG/"recovery_scales_FROZEN.json").read_text(encoding="utf-8"))["scales"]
    print(json.dumps(verify(a.shard,scales[a.track]),indent=2))
if __name__=="__main__":main()
