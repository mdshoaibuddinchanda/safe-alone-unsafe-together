"""Descriptive post-run summaries and competence sensitivity, with policy-level resampling."""
import collections,csv,json,math,random,statistics,sys
from pathlib import Path
from study_paths import OUTPUT
A=OUTPUT/"analysis";O=OUTPUT/"audit"
def read(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def cp(x,n,alpha=.05):
    def cdf(k,p):
        if p<=0:return 1.
        if p>=1:return float(k>=n)
        return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
    def solve(k,target):
        lo,hi=0.,1.
        for _ in range(48):
            mid=(lo+hi)/2
            if cdf(k,mid)>target:lo=mid
            else:hi=mid
        return (lo+hi)/2
    return (0. if x==0 else solve(x-1,1-alpha/2),1. if x==n else solve(x,alpha/2))
def main():
    comp=read(A/"competence.csv");lookup={r["job"]:r for r in comp};assert len(lookup)==270
    ci=[]
    for c in comp:
        lo,hi=cp(int(c["successes"]),int(c["resets"]))
        ci.append(dict(**c,clean_lower_95=lo,clean_upper_95=hi))
    write(O/"competence_intervals.csv",ci)
    # Collapse each policy's cells before resampling training seeds.
    p=collections.defaultdict(collections.Counter)
    with (A/"policy_cell_metrics.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            k=(row["job"],row["variant"])
            g=p[k]
            for field in ("scheduled","valid","invalid","S_events","R_events","S_eligible","R_eligible","prevented"):
                g[field]+=int(row.get(field) or 0)
    policy=[];strata=collections.defaultdict(collections.Counter)
    boots=collections.defaultdict(list)
    for (job,v),g in sorted(p.items()):
        c=lookup[job];track=c["track"];steps=c["steps"];score=int(c["successes"])/int(c["resets"])
        policy.append(dict(job=job,track=track,steps=steps,seed=c["seed"],variant=v,clean_success=score,**g))
        thresholds=(.5,.6,.7,.8) if track!="IBN" else (.5,.7,.8,.9,.95)
        for th in thresholds:
            for label in ("all","passing" if score>=th else "failing"):
                h=strata[(track,steps,v,th,label)]
                h.update(g);h["policies"]+=1
        if v=="shared":
            boots[(track,steps)].append(g["R_events"]/g["scheduled"])
    write(O/"policy_totals.csv",policy)
    result=[]
    for k,g in sorted(strata.items()):
        row=dict(zip(("track","steps","variant","threshold","stratum"),k));row.update(g)
        row.update(R_scheduled_lower=g["R_events"]/g["scheduled"],
            R_scheduled_upper=(g["R_events"]+g["invalid"])/g["scheduled"],
            R_conditional=g["R_events"]/g["R_eligible"] if g["R_eligible"] else None)
        result.append(row)
    write(O/"competence_sensitivity.csv",result)
    rng=random.Random(815732);result=[]
    for (track,steps),vals in sorted(boots.items()):
        n=len(vals);means=sorted(sum(rng.choice(vals) for _ in range(n))/n for _ in range(2000))
        result.append(dict(track=track,steps=steps,policies=n,mean=statistics.mean(vals),
            seed_sd=statistics.stdev(vals) if n>1 else None,bootstrap_lower=means[49],
            bootstrap_upper=means[1949],replicates=2000,
            note="Descriptive percentile bootstrap of lower-bound scheduled risk; not a confirmatory interval"))
    write(O/"seed_variability.csv",result)
    (O/"summary_complete.json").write_text(json.dumps(dict(policies=len(comp),status="PASS")),encoding="utf-8")
    print("Summarized",len(comp),"policies and",len(policy),"policy-coupling records")
if __name__=="__main__":main()
