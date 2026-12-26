"""Focused deterministic tests for endpoint, recovery, schedule and storage logic."""
import csv,json,unittest
from pathlib import Path
from study_paths import CONFIG
import numpy as np
from evaluate_policy import recovery,metrics,schedule,cells
from verify_shards import verify
R=Path(__file__).resolve().parent
def row(x,f=False,success=False):
    return dict(state=np.array(x,dtype=float),failure=f,success=success,invalid=False,
                a=False,b=False,native_reward=1.,endpoint="running")
class Tests(unittest.TestCase):
    def test_recovery_start_and_duration(self):
        a=[row([0.,0.]) for _ in range(12)]
        b=[row([2.,0.]) for _ in range(4)]+[row([0.,0.]) for _ in range(8)]
        r=recovery(a,b,2,np.ones(2),[],dt_s=.02)
        self.assertEqual(r["time_steps"],2);self.assertEqual(r["time_s"],.04)
    def test_angle_wrap(self):
        a=[row([np.pi-.01]) for _ in range(7)]
        b=[row([-np.pi+.01]) for _ in range(7)]
        self.assertEqual(recovery(a,b,0,np.ones(1),[0])["time_steps"],0)
    def test_competing_failure(self):
        a=[row([0.]) for _ in range(8)]
        b=[row([3.]) for _ in range(4)]+[row([3.],True)]
        self.assertEqual(recovery(a,b,0,np.ones(1),[])["reason"],"safety_failure")
    def test_insufficient_and_limit(self):
        a=[row([0.]) for _ in range(10)]
        self.assertEqual(recovery(a,a,7,np.ones(1),[])["reason"],"insufficient_window")
        b=[row([2.]) for _ in range(10)]
        self.assertEqual(recovery(a,b,0,np.ones(1),[],limit=6)["reason"],"subsequent_disturbance")
    def test_restricted_and_invalid(self):
        q={k:[row([0.],f=(k=="11"),success=(k!="11"))] for k in ("00","10","01","11")}
        r=metrics(q,"LL0",0,3,1)
        self.assertEqual((r["S_joint_only"],r["R"],r["R_eligible"]),(1,1,1))
        q["10"][0]["invalid"]=True
        r=metrics(q,"LL0",0,3,1)
        self.assertFalse(r["valid"]);self.assertIsNone(r["R"])
    def test_schedule_grid(self):
        self.assertEqual(len(cells()),48)
        for track in ("LL0","LLW","IBN"):
            clean=[dict(observation=np.zeros(8)) for _ in range(30)]
            for c in cells():
                for i in range(12):
                    a,b,d,_=schedule(track,c,i,clean)
                    self.assertGreaterEqual(a,0);self.assertGreaterEqual(b,a+d)
                    self.assertLess(b+d,120)
    def test_manifest(self):
        with (CONFIG/"main_manifest_LOCKED.csv").open(encoding="utf-8",newline="") as f:j=list(csv.DictReader(f))
        self.assertEqual(len(j),270);self.assertEqual(len({x["seed"] for x in j}),270)
        self.assertTrue(all(x["stage"]=="MAIN_LOCKED" for x in j))
if __name__=="__main__":unittest.main(verbosity=2)
