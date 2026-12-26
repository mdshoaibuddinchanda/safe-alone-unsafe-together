"""Reconstruct main results from retained quartet records after the main cohort finishes."""
import collections,csv,gzip,json,math,statistics
from pathlib import Path
from study_paths import CONFIG, OUTPUT
import numpy as np
from main_contract import verify_protocol
R=Path(__file__).resolve().parent
ARMS=("00","10","01","11")
def csvwrite(path,rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def readcsv(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def readjson(p):return json.loads(p.read_text(encoding="utf-8"))
def summarize(rs):
    valid=[r for r in rs if r.get("valid",True)]
    n=len(valid);d=dict(scheduled=len(rs),valid=n,invalid=len(rs)-n)
    if not n:
        d.update(R_rate=None,R_lower=0.,R_upper=1.)
        return d
    s=np.array([[r["arms"][a]["failure"] for a in ARMS] for r in valid],dtype=bool)
    u=np.array([[r["arms"][a]["success"] for a in ARMS] for r in valid],dtype=bool)
    es=~s[:,:3].any(axis=1);er=u[:,:3].all(axis=1)
    sj=es&s[:,3];rj=er&s[:,3]
    d.update(S_events=int(sj.sum()),R_events=int(rj.sum()),S_eligible=int(es.sum()),
        R_eligible=int(er.sum()),S_rate=float(sj.mean()),R_rate=float(rj.mean()) if n==len(rs) else None,
        R_rate_valid=float(rj.mean()),R_lower=float(rj.sum()/len(rs)),
        R_upper=float((rj.sum()+len(rs)-n)/len(rs)),
        S_conditional=float(sj.sum()/es.sum()) if es.any() else None,
        R_conditional=float(rj.sum()/er.sum()) if er.any() else None,
        prevented=int((~s[:,3]&(s[:,1]|s[:,2])).sum()),
        factorial=float((s[:,3].astype(int)-s[:,1]-s[:,2]+s[:,0]).mean()))
    for i,a in enumerate(ARMS):
        d["safety_"+a]=float(s[:,i].mean());d["success_"+a]=float(u[:,i].mean())
        for k in ("a","b"):
            z=[r["arms"][a][k+"_steps"] for r in valid]
            d["reach_"+a+"_"+k]=float(np.mean(np.asarray(z)>0))
            d["full_"+a+"_"+k]=float(np.mean(np.asarray(z)>=np.asarray([r["duration"] for r in valid])))
    for label,flags in (("S",np.column_stack((~s[:,:3],s[:,3]))),
                        ("R",np.column_stack((u[:,:3],s[:,3])))):
        m=flags.mean(axis=0);d[label+"_marginal_lower"]=max(0.,float(m.sum()-3))
        d[label+"_marginal_upper"]=float(m.min())
    codes=s.astype(int)@np.array([8,4,2,1])
    for i in range(16):d["pattern_"+format(i,"04b")]=int((codes==i).sum())
    for k in ("recovery_A","recovery_B"):
        rr=[r[k] for r in valid if r.get(k) is not None]
        times=[x["time_steps"] for x in rr if x["time_steps"] is not None]
        d[k+"_observed"]=len(times);d[k+"_total"]=len(rr)
        d[k+"_median_steps"]=float(np.median(times)) if times else None
        for reason,count in collections.Counter(x["reason"] for x in rr).items():
            d[k+"_"+reason]=count
    return d
def main():
    verify_protocol()
    jobs=readcsv(CONFIG/"main_manifest_LOCKED.csv");cs={int(c["cell_id"]):c for c in readcsv(CONFIG/"evaluation_cells.csv")}
    if len(list((OUTPUT/"fits").glob("*/evaluation/*.receipt.json")))!=270*12:
        raise SystemExit("Main evaluation is incomplete; refusing a complete-cohort analysis")
    out=OUTPUT/"analysis";out.mkdir(exist_ok=True)
    panels=[];coupling=[];primary=[];competence=[]
    for j in jobs:
        d=OUTPUT/"fits"/j["id"];c=readjson(d/"complete.json")
        gate=c["clean_success"]/c["clean_n"] >= (.9 if j["track"]=="IBN" else .6)
        competence.append(dict(job=j["id"],track=j["track"],steps=j["steps"],seed=j["seed"],
            successes=c["clean_success"],resets=c["clean_n"],competent=gate))
        grouped=collections.defaultdict(list);matched=collections.defaultdict(dict)
        for block in range(12):
            with gzip.open(d/"evaluation"/f"reset-{block:03}.jsonl.gz","rt",encoding="utf-8") as f:
                for line in f:
                    r=json.loads(line);cell=cs[r["cell_id"]]
                    key=(r["cell_id"],r["variant"])
                    grouped[key].append(r);matched[(block,r["cell_id"])][r["variant"]]=r
        for (cid,v),rs in sorted(grouped.items()):
            cell=cs[cid]
            head=dict(job=j["id"],track=j["track"],steps=j["steps"],seed=j["seed"],seed_block=j["seed_block"],
                competent=gate,cell_id=cid,mode=cell["mode"],duration_level=cell["duration_level"],
                design=cell["design"],anchor=cell["anchor"],band=cell["band"],variant=v)
            panels.append({**head,**summarize(rs)})
        for (block,cid),variants in matched.items():
            base=variants["shared"]
            for name in ("fork_A","fork_B"):
                alt=variants[name]
                if not base.get("valid",True) or not alt.get("valid",True):continue
                bs=[base["arms"][a]["failure"] for a in ARMS];vs=[alt["arms"][a]["failure"] for a in ARMS]
                coupling.append(dict(job=j["id"],track=j["track"],steps=j["steps"],seed=j["seed"],
                    competent=gate,block=block,cell_id=cid,variant=name,vector_agree=int(bs==vs),
                    S_gain=int(alt.get("S_joint_only",alt["S"])>base.get("S_joint_only",base["S"])),
                    S_loss=int(alt.get("S_joint_only",alt["S"])<base.get("S_joint_only",base["S"])),
                    R_gain=int(alt["R"]>base["R"]),R_loss=int(alt["R"]<base["R"]),
                    eligibility_change=int(alt["R_eligible"]!=base["R_eligible"]),
                    marginal_delta_sum=sum(int(a)-int(b) for a,b in zip(vs,bs))))
        if j["steps"]==("1048576" if j["track"]=="IBN" else "2097152"):
            means={}
            for band in ("near","far"):
                rows=[r for (cid,v),rs in grouped.items() if v=="shared" and
                    cs[cid]["mode"]=="hold" and cs[cid]["duration_level"]=="0" and
                    cs[cid]["design"]=="fixed" and cs[cid]["band"]==band for r in rs]
                means[band]=summarize(rows)
            near,far=means["near"],means["far"]
            primary.append(dict(job=j["id"],track=j["track"],seed=j["seed"],seed_block=j["seed_block"],
                competent=gate,near=means["near"]["R_rate"],far=means["far"]["R_rate"],
                far_minus_near=(far["R_rate"]-near["R_rate"]) if far["R_rate"] is not None and near["R_rate"] is not None else None,
                difference_lower=far["R_lower"]-near["R_upper"],difference_upper=far["R_upper"]-near["R_lower"]))
    # Rows can have different recovery reason counts. Use a union of columns.
    def unionwrite(path,rows):
        if not rows:return
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    unionwrite(out/"policy_cell_metrics.csv",panels)
    agg=collections.defaultdict(list)
    keys=("track","steps","mode","duration_level","design","anchor","band","variant")
    for p in panels:
        for stratum in ("all","competent" if p["competent"] else "incompetent"):
            agg[tuple(p[k] for k in keys)+(stratum,)].append(p)
    summaries=[]
    for k,rows in sorted(agg.items()):
        d=dict(zip(keys+('competence_stratum',),k))
        n=sum(x["valid"] for x in rows);scheduled=sum(x["scheduled"] for x in rows)
        d.update(policies=len(rows),scheduled=scheduled,valid=n,invalid=scheduled-n)
        for field in ("S_events","R_events","S_eligible","R_eligible","prevented"):
            d[field]=sum(x.get(field,0) for x in rows)
        for label in ("S","R"):
            count=d[label+"_events"];eligible=d[label+"_eligible"]
            d[label+"_rate_lower"]=count/scheduled
            d[label+"_rate_upper"]=(count+scheduled-n)/scheduled
            d[label+"_conditional"]=count/eligible if eligible else None
        for a in ARMS:
            for field in ("safety_"+a,"success_"+a,"reach_"+a+"_a","reach_"+a+"_b",
                          "full_"+a+"_a","full_"+a+"_b"):
                d[field]=sum(x.get(field,0)*x["valid"] for x in rows)/n if n else None
        for i in range(16):
            field="pattern_"+format(i,"04b");d[field]=sum(x.get(field,0) for x in rows)
        for field in ("recovery_A_observed","recovery_A_total","recovery_B_observed","recovery_B_total"):
            d[field]=sum(x.get(field,0) for x in rows)
        summaries.append(d)
    unionwrite(out/"aggregate_metrics.csv",summaries)
    csvwrite(out/"competence.csv",competence);csvwrite(out/"primary_seed_effects.csv",primary)
    csvwrite(out/"coupling_pairs.csv",coupling)
    intervals=[]
    for tr in ("LL0","LLW","IBN"):
        rr=[r for r in primary if r["track"]==tr]
        n=len(rr);rad=math.sqrt(2*math.log(2/(.05/3))/n)
        lower=statistics.mean(r["difference_lower"] for r in rr);upper=statistics.mean(r["difference_upper"] for r in rr)
        intervals.append(dict(track=tr,n=n,mean=lower if lower==upper else None,lower=max(-1.,lower-rad),
            upper=min(1.,upper+rad),method="bounded Hoeffding, Bonferroni 3; missing-data bounds",
            historical_threshold=.03))
    csvwrite(out/"primary_intervals.csv",intervals)
    print("Wrote",len(panels),"policy cells",len(primary),"primary seed effects",len(coupling),"coupling pairs")
if __name__=="__main__":main()
