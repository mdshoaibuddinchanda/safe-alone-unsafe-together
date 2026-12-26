import csv,collections,json,statistics,math
from pathlib import Path
import os
from study_paths import OUTPUT
D=OUTPUT/"tables";D.mkdir(parents=True,exist_ok=True);R=OUTPUT
def read(p):
 with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(n,rows):
 rows=list(rows)
 if not rows:return
 with (D/n).open("w",encoding="utf8",newline="") as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
cells=[x for x in read(R/"analysis"/"policy_cell_metrics.csv") if x["variant"]=="shared"]
audit=[x for x in read(R/"audit"/"endpoint_audit.csv") if x["variant"]=="shared"]
comp=read(R/"analysis"/"competence.csv")
arms=("00","10","01","11")
bounds=[]
for x in cells:
 n=int(x["scheduled"]);v=int(x["valid"])
 p=[float(x["safety_"+a]) for a in arms];u=[float(x["success_"+a]) for a in arms]
 lo=max(0,p[3]-sum(p[:3]));hi=min(p[3],*(1-z for z in p[:3]))
 rl=max(0,sum(u[:3])+p[3]-3);ru=min(p[3],*u[:3])
 s=int(x["S_events"])/v if v else None;r=int(x["R_events"])/v if v else None
 assert s is None or lo-1e-8<=s<=hi+1e-8,(x["job"],x["cell_id"],lo,s,hi)
 assert r is None or rl-1e-8<=r<=ru+1e-8,(x["job"],x["cell_id"],rl,r,ru)
 bounds.append(dict(job=x["job"],track=x["track"],cell_id=x["cell_id"],valid=v,S=s,R=r,S_lower=lo,S_upper=hi,R_lower=rl,R_upper=ru,factorial=p[3]-p[1]-p[2]+p[0]))
write("identification_bounds.csv",bounds)
def aggregate(keys,name):
 g=collections.defaultdict(collections.Counter)
 for x in cells:
  c=g[tuple(x[k] for k in keys)]
  for k in ("scheduled","valid","invalid","S_events","R_events","S_eligible","R_eligible","prevented"):c[k]+=int(x[k])
  for k in ("safety_11","reach_11_a","reach_11_b","full_11_a","full_11_b"):c[k]+=round(float(x[k])*int(x["valid"]))
 out=[]
 for k,c in sorted(g.items()):
  n=c["scheduled"];v=c["valid"];e=c["R_eligible"]
  out.append(dict(zip(keys,k),**c,excluded=c["S_events"]-c["R_events"],S_risk=c["S_events"]/n,R_risk=c["R_events"]/n,R_conditional=c["R_events"]/e if e else None,eligibility=e/n))
 write(name,out)
aggregate(("track","steps"),"risk_by_budget.csv")
aggregate(("track","competent"),"risk_by_competence.csv")
aggregate(("track","mode","duration_level","design","anchor","band"),"risk_by_schedule.csv")
aggregate(("track","mode","duration_level"),"risk_by_mechanism_duration.csv")
aggregate(("track","steps","competent","mode"),"risk_by_budget_competence_mode.csv")
patterns=[]
for t in ("LL0","LLW","IBN"):
 rows=[x for x in audit if x["track"]==t]
 for i in range(16):
  pat=format(i,"04b")
  patterns.append(dict(track=t,pattern=pat,safety_count=sum(int(x.get("pattern_"+pat) or 0) for x in rows),task_noncompletion_count=sum(int(x.get("task_pattern_"+pat) or 0) for x in rows)))
write("outcome_patterns.csv",patterns)
rec=[]
for t in ("LL0","LLW","IBN"):
 rows=[x for x in audit if x["track"]==t]
 for threshold in ("0.1","0.25","0.5"):
  for a in ("A","B"):
   pre="recovery_"+a+"_"+threshold+"_"
   keys=sorted({k[len(pre):] for x in rows for k in x if k.startswith(pre)}-{"steps_sum","seconds_sum","observed"})
   n=sum(int(x["scheduled"]) for x in rows)
   for reason in keys:
    count=sum(int(x.get(pre+reason) or 0) for x in rows)
    rec.append(dict(track=t,threshold=threshold,disturbance=a,reason=reason,scheduled=n,count=count,fraction=count/n))
write("recovery_reasons.csv",rec)
sens=[x for x in read(R/"audit"/"competence_sensitivity.csv") if x["variant"]=="shared"]
write("threshold_sensitivity.csv",sens)
