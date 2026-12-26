import csv, gzip, json, collections, math, statistics, itertools, hashlib
from pathlib import Path
import os
from study_paths import CONFIG, OUTPUT
R=OUTPUT
D=OUTPUT/"tables"
D.mkdir(parents=True,exist_ok=True)
A=("00","10","01","11")
def read(p):
 with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name,rows):
 rows=list(rows)
 if not rows:return
 keys=list(dict.fromkeys(k for x in rows for k in x))
 with (D/name).open("w",encoding="utf8",newline="") as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def extract(q):
 s=tuple(int(q["arms"][a]["failure"]) for a in A)
 u=tuple(int(q["arms"][a]["success"]) for a in A)
 return s,u,int(not any(s[:3]) and s[3]),int(all(u[:3]) and s[3]),tuple(int(all(u[:3])) for _ in [0])[0],tuple((int(q["arms"][a]["a_steps"]),int(q["arms"][a]["b_steps"])) for a in A)
jobs=read(CONFIG/"main_manifest_LOCKED.csv")
comp={x["job"]:x for x in read(R/"analysis"/"competence.csv")}
assert len(jobs)==len(comp) and jobs
checks=collections.Counter(); baseline=collections.defaultdict(collections.Counter); pairs=collections.defaultdict(collections.Counter)
for j in jobs:
 job=j["id"]; track=j["track"]; budget=int(j["steps"]); competent=comp[job]["competent"]
 for block in range(12):
  path=R/"fits"/job/"evaluation"/f"reset-{block:03}.jsonl.gz"
  matched={}; durations={}
  with gzip.open(path,"rt",encoding="utf8") as f:
   for line in f:
    q=json.loads(line);checks["scheduled"]+=1
    key=(q["cell_id"],q["seed"]);v=q["variant"]
    durations[key]=q["duration"]
    slot=matched.setdefault(key,{})
    assert v not in slot,(job,block,key,v)
    if not q["valid"]:
     checks["invalid"]+=1;slot[v]=None;continue
    z=extract(q);slot[v]=z
    s,u,sj,r,elig,ex=z
    assert sj==int(q["S_joint_only"]) and r==int(q["R"])
    checks["valid"]+=1
    if v=="shared":
     checks["shared"]+=1;checks["original"]+=sj;checks["restricted"]+=r
     checks["non_nested"]+=int(r>sj)
     b=baseline[(track,budget,competent)]
     b["n"]+=1;b["S"]+=sj;b["R"]+=r;b["excluded"]+=int(sj and not r);b["eligible"]+=elig
     b["nesting_violations"]+=int(r>sj)
  for key,vs in matched.items():
   assert set(vs)=={"shared","shared_repeat","fork_A","fork_B"},(job,block,key,set(vs))
   if vs["shared"] is None:continue
   s,u,sj,r,elig,ex=vs["shared"]
   for v in ("shared_repeat","fork_A","fork_B"):
    if vs[v] is None:continue
    ss,uu,jj,rr,ee,xx=vs[v]
    c=pairs[(job,track,budget,competent,v)]
    c["n"]+=1;c["vector_agree"]+=int(s==ss);c["S_agree"]+=int(sj==jj);c["R_agree"]+=int(r==rr)
    c["S_gain"]+=int(jj>sj);c["S_loss"]+=int(jj<sj);c["R_gain"]+=int(rr>r);c["R_loss"]+=int(rr<r)
    c["S_both"]+=int(sj and jj);c["R_both"]+=int(r and rr)
    c["elig_gain"]+=int(ee>elig);c["elig_loss"]+=int(ee<elig)
    for i,a in enumerate(A):
     c["delta_failure_"+a]+=ss[i]-s[i]
     for k,z in enumerate(("a","b")):
      c["delta_reach_"+a+z]+=int(xx[i][k]>0)-int(ex[i][k]>0)
      c["delta_full_"+a+z]+=int(xx[i][k]>=durations[key])-int(ex[i][k]>=q["duration"])
assert checks["scheduled"]==len(jobs)*576*4 and checks["shared"]==len(jobs)*576 and checks["non_nested"]==0
def metrics(c):
 n=c["n"];out=dict(c)
 for e in ("S","R"):
  g,l,b=c[e+"_gain"],c[e+"_loss"],c[e+"_both"]
  out[e+"_agreement"]=c[e+"_agree"]/n
  out[e+"_net"]=(g-l)/n;out[e+"_gross"]=(g+l)/n
  out[e+"_jaccard"]=b/(b+g+l) if b+g+l else None
 out["vector_agreement"]=c["vector_agree"]/n
 return out
write("coupling_by_policy.csv",[dict(zip(("job","track","steps","competent","variant"),k),**metrics(c)) for k,c in sorted(pairs.items())])
pool=collections.defaultdict(collections.Counter)
for (job,t,b,c,v),x in pairs.items():pool[(t,v)].update(x)
write("coupling_summary.csv",[dict(track=t,variant=v,**metrics(c)) for (t,v),c in sorted(pool.items())])
write("baseline_reconstruction.csv",[dict(zip(("track","steps","competent"),k),**c) for k,c in sorted(baseline.items())])
(D/"reconstruction_checks.json").write_text(json.dumps(dict(checks),indent=2),encoding="utf8")
# Reuse audited cell summaries for descriptive secondary analyses.
cells=[x for x in read(R/"analysis"/"policy_cell_metrics.csv") if x["variant"]=="shared"]
fields=("scheduled","valid","invalid","S_events","R_events","S_eligible","R_eligible","prevented")+tuple("safety_"+a for a in A)+tuple(p+a+"_"+z for p in ("reach_","full_") for a in A for z in ("a","b"))
def aggregate(keys,filename,rows=cells):
 d=collections.defaultdict(collections.Counter)
 for x in rows:
  k=tuple(x[z] for z in keys);c=d[k]
  for f in fields:c[f]+=int(round(float(x.get(f) or 0)*(int(x["scheduled"]) if f.startswith(("safety_","reach_","full_")) else 1)))
 for k,c in d.items():
  n=c["scheduled"];c["excluded"]=c["S_events"]-c["R_events"]
  c["exclusion_fraction"]=c["excluded"]/c["S_events"] if c["S_events"] else None
  c["S_rate"]=c["S_events"]/n if n else None;c["R_rate"]=c["R_events"]/n if n else None
  c["R_conditional"]=c["R_events"]/c["R_eligible"] if c["R_eligible"] else None
  p=[c["safety_"+a]/n for a in A]
  c["S_bound_lower"]=max(0,p[3]-sum(p[:3]));c["S_bound_upper"]=min(p[3],*(1-z for z in p[:3]))
  c["factorial"]=p[3]-p[1]-p[2]+p[0]
 write(filename,[dict(zip(keys,k),**c) for k,c in sorted(d.items())])
aggregate(("track","steps","competent"),"budget_competence.csv")
aggregate(("track","mode","duration_level","design","anchor","band"),"mechanism_schedule.csv")
aggregate(("job","track","steps","competent"),"policy_baseline.csv")
# Rankings compare average single-arm risk with restricted event rate within track.
by=collections.defaultdict(collections.Counter)
for x in cells:
 c=by[(x["track"],x["job"])]
 for f in fields:c[f]+=int(round(float(x.get(f) or 0)*(int(x["scheduled"]) if f.startswith(("safety_","reach_","full_")) else 1)))
rank=[]
for t in ("LL0","LLW","IBN"):
 vals=[(j,(c["safety_10"]+c["safety_01"])/(2*c["scheduled"]),c["R_events"]/c["scheduled"]) for (tr,j),c in by.items() if tr==t]
 discord=concord=ties=0
 for (_,a,b),(_,aa,bb) in itertools.combinations(vals,2):
  d=(a-aa)*(b-bb)
  if d<0:discord+=1
  elif d>0:concord+=1
  else:ties+=1
 rank.append(dict(track=t,policies=len(vals),discordant=discord,concordant=concord,tied=ties,comparable=discord+concord,discordance=discord/(discord+concord) if discord+concord else None))
write("ranking_disagreement.csv",rank)
# Sensitivity of pooled baseline and frozen primary contrast to seed block and budget.
prim=read(R/"analysis"/"primary_seed_effects.csv")
sens=[]
for t in ("LL0","LLW","IBN"):
 pp=[x for x in prim if x["track"]==t]
 for x in pp:
  keep=[y for y in pp if y["seed_block"]!=x["seed_block"]]
  sens.append(dict(track=t,analysis="primary_leave_seed_block_out",omitted=x["seed_block"],n=len(keep),value=statistics.mean(float(y["far_minus_near"]) for y in keep)))
 for b in sorted({x["steps"] for x in cells if x["track"]==t}):
  keep=[x for x in cells if x["track"]==t and x["steps"]!=b]
  n=sum(int(x["scheduled"]) for x in keep);r=sum(int(x["R_events"]) for x in keep)
  sens.append(dict(track=t,analysis="pooled_R_leave_budget_out",omitted=b,n=n,value=r/n))
write("leave_out_sensitivity.csv",sens)
print(json.dumps(dict(checks),indent=2))
