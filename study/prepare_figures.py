"""Extract the inputs to the publication plots from locally generated evidence."""
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import json
import shutil

from study_paths import OUTPUT

def write(name,rows):
    with (OUTPUT/'tables'/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    out=OUTPUT/'tables';out.mkdir(parents=True,exist_ok=True)
    for name in ('primary_intervals.csv','primary_seed_effects.csv'):
        shutil.copyfile(OUTPUT/'analysis'/name,out/name)
    bins=defaultdict(list)
    for p in sorted((OUTPUT/'fits').glob('*/training_evidence.json.gz')):
        with gzip.open(p,'rt',encoding='utf-8') as f:x=json.load(f)
        elapsed=0;local=defaultdict(list)
        for reward,length in zip(x['episode_returns'],x['episode_lengths']):
            elapsed+=length;b=min(19,int(20*elapsed/x['steps']));local[b].append(reward)
        for b,values in local.items():bins[(x['job']['track'],x['steps'],b)].append(sum(values)/len(values))
    if not bins:raise ValueError('No training records found')
    write('training_curve.csv',[dict(track=k[0],budget=k[1],bin=k[2],policies=len(v),mean_return=sum(v)/len(v))
        for k,v in sorted(bins.items())])
    # Select the first shared restricted LL0 event in sorted shard order.
    import numpy as np
    for p in sorted((OUTPUT/'fits').glob('main-LL0-*/evaluation/reset-*.jsonl.gz')):
        with gzip.open(p,'rt',encoding='utf-8') as f:records=[json.loads(l) for l in f]
        hit=next((i for i,r in enumerate(records) if r['variant']=='shared' and r['R']==1),None)
        if hit is None:continue
        q=records[hit];rows=[]
        with np.load(p.with_name(p.name.replace('.jsonl.gz','.npz')),allow_pickle=False) as z:
            for j,arm in enumerate(('00','10','01','11')):
                start,n=map(int,z['episode_offsets'][4*hit+j])
                rows.extend(dict(arm=arm,t=int(t),height=float(y)) for t,y in
                    zip(z['t'][start:start+n],z['state'][start:start+n,1]))
        write('example_trajectory.csv',rows)
        (out/'example_identity.json').write_text(json.dumps(dict(job=p.parents[1].name,cell_id=q['cell_id'],
            reset=q['seed'],onset_a=q['onset_a'],onset_b=q['onset_b'],duration=q['duration']),indent=2),encoding='utf-8')
        break
    else:raise ValueError('No shared restricted LL0 example found')

if __name__=='__main__':main()
