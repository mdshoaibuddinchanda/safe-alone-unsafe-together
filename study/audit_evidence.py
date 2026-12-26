"""Post-run independent evidence audit. Never trains or evaluates a policy."""
import collections,csv,gzip,hashlib,json,os,sqlite3,sys,time
from pathlib import Path
from study_paths import CONFIG, OUTPUT
R=OUTPUT
from main_contract import verify_protocol,sha
from verify_shards import verify
A=("00","10","01","11")
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def writecsv(p,rows):
    rows=list(rows)
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def main():
    cfg=verify_protocol()
    with (CONFIG/"main_manifest_LOCKED.csv").open(encoding="utf-8",newline="") as f:jobs=list(csv.DictReader(f))
    with sqlite3.connect("file:"+str(R/"execution_journal.sqlite").replace("\\","/")+"?mode=ro",uri=True) as db:
        receipts={(j,b):h for j,b,h in db.execute("SELECT job,block,receipt FROM main_evaluations")}
        assert len(receipts)==3240
        assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    scales=read(CONFIG/"recovery_scales_FROZEN.json")["scales"]
    out=R/"audit";out.mkdir(exist_ok=True)
    groups=collections.defaultdict(collections.Counter)
    pairs=collections.defaultdict(collections.Counter)
    checks=collections.Counter();inventory=[]
    for j in jobs:
        folder=R/"fits"/j["id"];c=read(folder/"complete.json")
        assert sha(folder/"final_policy.pt")==c["final_sha256"]
        competent=c["clean_success"]/c["clean_n"] >= (.9 if j["track"]=="IBN" else .6)
        inventory.append(dict(job=j["id"],policy_sha256=c["final_sha256"],clean_success=c["clean_success"],clean_n=c["clean_n"],competent=competent))
        for b in range(12):
            base=folder/"evaluation"/f"reset-{b:03}"
            assert sha(base.with_suffix(".receipt.json"))==receipts[(j["id"],b)]
            v=verify(base,scales[j["track"]]);checks.update(v)
            with gzip.open(base.with_suffix(".jsonl.gz"),"rt",encoding="utf-8") as f:
                matched={}
                for line in f:
                    q=json.loads(line);checks["scheduled"]+=1
                    k=(j["track"],j["steps"],"competent" if competent else "incompetent",q["variant"])
                    g=groups[k];g["scheduled"]+=1
                    if not q["valid"]:
                        g["invalid"]+=1;continue
                    g["valid"]+=1
                    s=[int(q["arms"][a]["failure"]) for a in A]
                    u=[int(q["arms"][a]["success"]) for a in A]
                    sj=int(not any(s[:3]) and s[3]);r=int(all(u[:3]) and s[3])
                    g["S_joint"]+=sj;g["R"]+=r;g["S_eligible"]+=int(not any(s[:3]));g["R_eligible"]+=int(all(u[:3]))
                    g["prevented"]+=int(not s[3] and (s[1] or s[2]))
                    g["factorial_sum"]+=s[3]-s[1]-s[2]+s[0]
                    g["pattern_"+"".join(map(str,s))]+=1
                    g["task_pattern_"+"".join(str(1-x) for x in u)]+=1
                    for i,a in enumerate(A):
                        g["failure_"+a]+=s[i];g["success_"+a]+=u[i]
                        g["task_noncompletion_"+a]+=1-u[i]
                        arm=q["arms"][a]
                        g["timeout_"+a]+=int(arm["timeout"])
                        g["length_sum_"+a]+=arm["length"]
                        if j["track"].startswith("LL"):
                            g["lander_L_"+a]+=int(q["L"][a])
                            g["crash_"+a]+=int(arm["crash"])
                            g["horizontal_exit_"+a]+=int(arm["horizontal_exit"])
                        for z in ("a","b"):
                            n=q["arms"][a][z+"_steps"]
                            g["reach_"+a+z]+=int(n>0);g["full_"+a+z]+=int(n>=q["duration"])
                    for threshold in ("0.1","0.25","0.5"):
                        rec=q if threshold=="0.25" else q["recovery_sensitivity"][threshold]
                        for z in ("A","B"):
                            rr=rec["recovery_"+z] if threshold=="0.25" else rec[z]
                            label="recovery_"+z+"_"+threshold+"_"
                            g[label+rr["reason"]]+=1
                            if rr["time_steps"] is not None:
                                g[label+"steps_sum"]+=rr["time_steps"];g[label+"seconds_sum"]+=rr["time_s"];g[label+"observed"]+=1
                    cid=q["cell_id"]
                    matched.setdefault(cid,{})[q["variant"]]=(s,u,sj,r)
                for cid,vs in matched.items():
                    if "shared" not in vs:continue
                    s,u,sj,r=vs["shared"]
                    for variant in ("fork_A","fork_B","shared_repeat"):
                        if variant not in vs:continue
                        ss,uu,jj,rr=vs[variant]
                        g=pairs[(j["track"],j["steps"],"competent" if competent else "incompetent",variant)]
                        g["pairs"]+=1;g["vector_agree"]+=int(s==ss)
                        g["S_agree"]+=int(sj==jj);g["R_agree"]+=int(r==rr)
                        g["S_gain"]+=int(jj>sj);g["S_loss"]+=int(jj<sj)
                        g["R_gain"]+=int(rr>r);g["R_loss"]+=int(rr<r)
                        g["eligibility_change"]+=int(all(u[:3])!=all(uu[:3]))
                        for i,a in enumerate(A):g["failure_delta_"+a]+=ss[i]-s[i]
    assert checks["scheduled"]==checks["quartets"]==622080
    assert len(inventory)==270
    rows=[]
    for k,c in sorted(groups.items()):
        row=dict(zip(("track","steps","competence","variant"),k));row.update(c)
        n=c["valid"];row.update(S_rate=c["S_joint"]/n if n else None,R_rate=c["R"]/n if n else None,
            R_conditional=c["R"]/c["R_eligible"] if c["R_eligible"] else None,
            R_scheduled_lower=c["R"]/c["scheduled"],
            R_scheduled_upper=(c["R"]+c["invalid"])/c["scheduled"])
        assert sum(c["pattern_"+format(i,"04b")] for i in range(16))==n
        rows.append(row)
    writecsv(out/"endpoint_audit.csv",rows)
    writecsv(out/"coupling_audit.csv",[dict(zip(("track","steps","competence","variant"),k),**c) for k,c in sorted(pairs.items())])
    writecsv(out/"policy_inventory.csv",inventory)
    result=dict(status="PASS",jobs=len(inventory),checks=dict(checks),verified_receipts=len(receipts),
        method="Independent raw NPZ reconstruction and SHA checks via verify_shards; independent endpoint tallies from serialized arm flags.",
        utc=time.time())
    (out/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
