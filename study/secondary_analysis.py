"""Exploratory summaries from retained records. No simulator imports."""
from pathlib import Path
from collections import defaultdict
import os, csv, json, statistics as st, math
from study_paths import OUTPUT
D=OUTPUT/"tables";D.mkdir(parents=True,exist_ok=True)
R=OUTPUT
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name,rows):
    rows=list(rows)
    if not rows:return
    with (D/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def div(a,b):return a/b if b else None
pol=read(D/"policy_baseline.csv")
comp={x["job"]:x for x in read(R/"analysis"/"competence.csv")}
for x in pol:
    x.update(n=x["scheduled"],eligible=x["R_eligible"],R=x["R_events"],S=x["S_events"])
    x["block"]=x["job"].split("-")[-1]
    x["clean"]=int(comp[x["job"]]["successes"])/int(comp[x["job"]]["resets"])
def summarize(rows):
    n=sum(int(x["n"]) for x in rows); e=sum(int(x["eligible"]) for x in rows)
    r=sum(int(x["R"]) for x in rows); s=sum(int(x["S"]) for x in rows)
    cr=[int(x["R"])/int(x["eligible"]) for x in rows if int(x["eligible"])]
    sr=[int(x["R"])/int(x["n"]) for x in rows]
    return dict(policies=len(rows),scheduled=n,eligible=e,original=s,restricted=r,
        scheduled_risk=div(r,n),eligibility=div(e,n),conditional_risk=div(r,e),
        policy_mean_scheduled=st.mean(sr) if sr else None,
        policy_mean_conditional=st.mean(cr) if cr else None,
        zero_eligibility_policies=len(rows)-len(cr),
        policy_sd_scheduled=st.stdev(sr) if len(sr)>1 else None,
        mean_clean=st.mean(x["clean"] for x in rows) if rows else None)
groups=defaultdict(list)
for x in pol:
    for level,keys in [("track", (x["track"],)),("track_budget",(x["track"],x["steps"])),
        ("lander",("LL",)),("lander_budget",("LL",x["steps"]))]:
        if level.startswith("lander") and not x["track"].startswith("LL"):continue
        groups[(level,":".join(keys),x["competent"])].append(x)
write("denominator_strata.csv",[dict(level=k[0],stratum=k[1],competent=k[2],**summarize(v)) for k,v in sorted(groups.items())])
out=[]
for x in pol:
    n=int(x["n"]);e=int(x["eligible"]);r=int(x["R"])
    out.append(dict(job=x["job"],track=x["track"],steps=x["steps"],block=x["block"],
        competent=x["competent"],clean=x["clean"],scheduled=n,eligible=e,restricted=r,
        scheduled_risk=div(r,n),conditional_risk=div(r,e),eligibility=div(e,n)))
write("policy_reliability.csv",out)
bg=defaultdict(list)
for x in comp.values():bg[(x["track"],x["steps"])].append(x)
write("budget_competence_counts.csv",[dict(track=k[0],steps=k[1],policies=len(v),
    **{"pass":sum(x["competent"]=="True" for x in v)},
    clean_successes=sum(int(x["successes"]) for x in v),clean_resets=sum(int(x["resets"]) for x in v))
    for k,v in sorted(bg.items())])
distribution=[]
for track in ("LL0","LLW","IBN","LL"):
    a=[x for x in out if x["track"]==track or track=="LL" and x["track"].startswith("LL")]
    vals=sorted(x["restricted"] for x in a); total=sum(vals)
    def quant(q):
        pos=(len(vals)-1)*q;lo=int(pos);hi=math.ceil(pos)
        return vals[lo]+(vals[hi]-vals[lo])*(pos-lo)
    distribution.append(dict(track=track,policies=len(a),with_event=sum(v>0 for v in vals),
        total=total,min=min(vals),q1=quant(.25),median=quant(.5),q3=quant(.75),max=max(vals),
        top_decile_share=div(sum(sorted(vals,reverse=True)[:math.ceil(len(vals)*.1)]),total)))
write("policy_distribution.csv",distribution)
coupling=[]
for x in read(D/"coupling_summary.csv"):
    n=int(x["n"]);g=int(x["R_gain"]);l=int(x["R_loss"]);b=int(x["R_both"])
    y=dict(track=x["track"],variant=x["variant"],n=n,gains=g,losses=l,both=b,
        net=(g-l)/n,gross=(g+l)/n,retention=div(b,b+l),jaccard=div(b,b+g+l),
        positive_agreement=div(2*b,2*b+g+l),vector_agreement=float(x["vector_agreement"]),
        original_agreement=float(x["S_agreement"]),restricted_agreement=float(x["R_agreement"]),
        eligibility_gain=int(x["elig_gain"]),eligibility_loss=int(x["elig_loss"]))
    for arm in ("00","10","01","11"):
        y["failure_change_"+arm]=int(x["delta_failure_"+arm])/n
        for z in ("a","b"):
            for p in ("reach","full"):
                y[p+"_"+arm+z]=int(x["delta_"+p+"_"+arm+z])/n
    coupling.append(y)
write("coupling_agreement.csv",coupling)
per=read(D/"coupling_by_policy.csv")
summ=[]
for track in ("LL0","LLW","IBN"):
    for variant in ("fork_A","fork_B","shared_repeat"):
        a=[x for x in per if x["track"]==track and x["variant"]==variant]
        v=[float(x["R_gross"]) for x in a]
        summ.append(dict(track=track,variant=variant,policies=len(v),min=min(v),
            median=st.median(v),max=max(v),sd=st.stdev(v)))
write("coupling_policy_variation.csv",summ)
leave=[]
for t in ("LL0","LLW","IBN","LL"):
    a=[x for x in pol if x["track"]==t or t=="LL" and x["track"].startswith("LL")]
    for block in sorted({x["block"] for x in a}):
        leave.append(dict(track=t,omitted_block=block,**summarize([x for x in a if x["block"]!=block])))
write("leave_block_out.csv",leave)
