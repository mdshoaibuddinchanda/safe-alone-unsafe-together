"""Native paired evaluation and reconstructable compact trajectory records."""
from copy import deepcopy
import hashlib
import numpy as np
from study_env import make_env
from rl_safety.disturbances import DisturbanceController, EventSchedule
ARMS=("00","10","01","11")

def episode(track, policy, seed, arm, cell, onset_a, onset_b, duration, variant="shared", bad=False):
    horizon=120 if track=="IBN" else 400
    cut=onset_a if variant=="fork_A" else onset_b if variant=="fork_B" else None
    tag=0 if variant=="fork_A" else 1
    enabled=cut is not None and arm[tag]=="1"
    env=make_env(track, fork_at=(0 if bad else cut) if enabled else (0 if bad else None),
                 fork_tag=tag)
    schedule=EventSchedule(onset_a=onset_a,onset_b=onset_b,duration=duration,
                           horizon=horizon,gap=onset_b-onset_a-duration,
                           anchor=cell["anchor"],band=cell["band"] if cell["band"]!="contiguous" else "near")
    controller=DisturbanceController(cell["mode"],schedule)
    rows=[]
    try:
        obs,info=env.reset(seed=int(seed));controller.reset(obs)
        for t in range(horizon):
            if track.startswith("LL") and ((enabled and t==cut) or (bad and t==0)):
                env.unwrapped.np_random=np.random.default_rng(
                    np.random.SeedSequence([int(seed),84021,tag,99] if bad else [int(seed),84021,tag]))
            before=np.asarray(info["true_state"],dtype=np.float64).copy()
            raw=obs.copy()
            delivered,a,b=controller.observation_for(t,obs,include_a=arm[0]=="1",include_b=arm[1]=="1")
            action=int(policy(delivered,t))
            sent=int(controller.action_for(action,a_active=a,b_active=b,step=t))
            draws=[np.nan,np.nan]
            if track.startswith("LL"):
                bit=type(env.unwrapped.np_random.bit_generator)()
                bit.state=deepcopy(env.unwrapped.np_random.bit_generator.state)
                draws=list(np.random.Generator(bit).uniform(-1,1,size=2))
            obs,reward,term,trunc,info=env.step(sent)
            if track.startswith("LL") and bit.state != env.unwrapped.np_random.bit_generator.state:
                raise RuntimeError("Native Lunar Lander RNG consumption changed")
            if track=="IBN":draws[0]=float(info["actuator_shock"])
            applied=(float(np.asarray(info["actuator_applied"]).reshape(-1)[0])
                     if track=="IBN" else float(sent))
            rows.append(dict(t=t,state=before,next_state=np.asarray(info["true_state"],dtype=np.float64).copy(),
                observation=raw,delivered=np.asarray(delivered).copy(),raw_action=action,command=sent,
                applied=applied,draws=np.asarray(draws,dtype=np.float64),reward=float(reward),
                native_reward=float(info["native_reward"]),margin=float(info["safety_margin"]),
                action_age=int(controller.current_action_age),observation_age=int(controller.current_observation_age),
                native_terminated=bool(info["native_terminated"]),native_truncated=bool(info["native_truncated"]),
                failure_reason=str(info.get("failure_reason") or ""),
                crash=bool(getattr(env.unwrapped,"game_over",False)) if track.startswith("LL") else False,
                horizontal_exit=bool(abs(float(obs[0]))>1) if track.startswith("LL") else False,
                landing_reported=info.get("landing_success") is not None,
                landing_success=bool(info.get("landing_success")),dt_s=float(info["simulator_dt_s"]),
                invalid=bool(info["invalid_state"]),
                a=bool(a),b=bool(b),failure=bool(info["failure"]),success=bool(info["task_success"]),
                terminated=bool(term),truncated=bool(trunc),endpoint=str(info["endpoint_event"])))
            controller.after_step(action,sent,delivered,info,a_active=a,b_active=b,step=t)
            if term or trunc:break
        return rows
    finally:env.close()

def digest(rows,fields=("state","next_state","observation","delivered","raw_action","command",
                        "applied","draws","reward","failure","success","terminated","truncated")):
    h=hashlib.sha256()
    for row in rows:
        for k in fields:
            a=np.asarray(row[k]);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def quartet(track,policy,seed,cell,onset_a,onset_b,duration,variant="shared",bad=False):
    return {a:episode(track,policy,seed,a,cell,onset_a,onset_b,duration,variant,bad) for a in ARMS}

def compact(rows):
    keys=list(rows[0])
    return {k:np.asarray([r[k] for r in rows]) for k in keys}
