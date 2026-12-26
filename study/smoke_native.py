"""Check native reset and replay on one short quartet per track."""
import argparse
import json
import torch
from rl_safety.algorithms.ppo import PPO, PPOConfig
from evaluate_policy import cells
from study_eval import digest, quartet
from main_contract import verify_protocol

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--track",choices=("LL0","LLW","IBN","all"),default="all")
    args=parser.parse_args()
    verify_protocol()
    torch.set_num_threads(1)
    torch.manual_seed(71421)
    cell=next(c for c in cells() if c["mode"]=="hold" and c["design"]=="fixed")
    results=[]
    for track in ("LL0","LLW","IBN") if args.track=="all" else (args.track,):
        dim,actions=(4,2) if track=="IBN" else (8,4)
        model=PPO(dim,actions,discrete=True,config=PPOConfig())
        policy=lambda obs,t:model.act(obs,deterministic=True)[0]
        args=(track,policy,71422,cell,4,12,2)
        first=quartet(*args)
        repeat=quartet(*args)
        assert all(digest(first[a])==digest(repeat[a]) for a in first)
        results.append(dict(track=track,arms=len(first),repeat_exact=True,
                            transitions=sum(len(v) for v in first.values())))
    print(json.dumps(results,indent=2))

if __name__=="__main__":
    main()
