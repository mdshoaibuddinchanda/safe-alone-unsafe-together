import json
from pathlib import Path
from check_config import check
from evaluate_policy import metrics,recovery
from study_paths import CONFIG,OUTPUT
import numpy as np

def test_frozen_configuration():
    result=check()
    assert result["scheduled_quartets"]==622080

def test_endpoints_independent_of_cached_flags():
    def step(f,u):return dict(failure=f,success=u,invalid=False,a=False,b=False,native_reward=1.,endpoint="test",state=np.zeros(2))
    arms={a:[step(a=="11",a!="11")] for a in ("00","10","01","11")}
    r=metrics(arms,"LL0",0,3,1)
    assert r["S_joint_only"]==r["R"]==r["R_eligible"]==1
    arms["10"][0]["success"]=False
    r=metrics(arms,"LL0",0,3,1)
    assert r["S_joint_only"]==1 and r["R"]==0

def test_recovery_and_censoring():
    clean=[dict(state=np.zeros(2),failure=False) for _ in range(12)]
    dist=[dict(state=np.ones(2),failure=False) for _ in range(2)]+clean[2:]
    assert recovery(clean,dist,0,np.ones(2),[],dt_s=.02)["time_steps"]==2
    assert recovery(clean,dist,0,np.ones(2),[],limit=4)["censored"]

def test_output_is_separate_from_configuration():
    assert not OUTPUT.is_relative_to(CONFIG)
    assert json.loads((CONFIG/"recovery_scales_FROZEN.json").read_text(encoding="utf-8"))["scales"]
