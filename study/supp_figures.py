from pathlib import Path
import csv,json
import matplotlib.pyplot as plt
import numpy as np
from study_paths import OUTPUT
DATA=OUTPUT/'tables'
FIG=OUTPUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
def read(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10,
                     'axes.labelsize':9, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.grid':True, 'grid.alpha':.18, 'pdf.fonttype':42,
                     'figure.facecolor':'white', 'savefig.facecolor':'white'})
C = ['#2166ac','#b35806','#4d9221']; tracks = ['LL0','LLW','IBN']
def save(fig, n):
    fig.tight_layout()
    number={2:1,6:2,7:3,12:4,13:5,14:6,15:7}[n]
    for ext in ('pdf','png'):
        fig.savefig(FIG / f'SFig{number}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
def panels(n=2):
    return plt.subplots(1,n,figsize=((6.3,2.6) if n==1 else (6.8,2.7)),squeeze=False)
def tag(ax, s): ax.set_title(s,loc='left',fontweight='bold')
def vals(rows,k): return [float(r[k]) for r in rows]
def group(rows,t): return [r for r in rows if r['track']==t]

fig,ax=plt.subplots(figsize=(6.5,2.5)); ax.set(xlim=(0,10),ylim=(-.5,3.5),xlabel='Relative episode time (schematic)')
for y,(a,b) in enumerate([(2,4),(6,8)]):
    ax.broken_barh([(a,b-a)],(y+1,.55),facecolors=C[y]); ax.text(a+.1,y+1.27,'A' if y==0 else 'B',color='white',va='center')
ax.set_yticks([0,1.25,2.25],['Clean','A window','B window']); ax.set_xticks([]); save(fig,2)

fig,aa=panels(3); p=read('outcome_patterns')
for ax,t in zip(aa[0],tracks):
    a=sorted(group(p,t),key=lambda r:r['pattern']);ax.bar(range(16),[100*int(r['safety_count'])/51840 for r in a],color=C[tracks.index(t)])
    ax.set(title=t,xlabel='Safety pattern',ylabel='Quartets (%)',xticks=range(0,16,3),xticklabels=[format(i,'04b') for i in range(0,16,3)]);ax.tick_params(axis='x',rotation=45)
save(fig,6)

fig,aa=panels(1);ax=aa[0,0];a=read('risk_by_competence'); labels=[];v=[]
for r in a:
    labels.append(r['track']+(' pass' if r['competent']=='True' else ' below'));v.append(100*int(r['excluded'])/int(r['S_events']) if int(r['S_events']) else np.nan)
ax.bar(labels,v,color=C[0]);ax.tick_params(axis='x',rotation=30);ax.set_ylabel('Original events excluded (%)');save(fig,7)

fig,aa=panels(1);ax=aa[0,0];r=read('primary_intervals')
for j,x in enumerate(r):
    m,l,h=[100*float(x[k]) for k in ('mean','lower','upper')];ax.errorbar(m,j,xerr=[[m-l],[h-m]],fmt='o',color=C[j],capsize=3)
ax.axvline(0,color='black',lw=.7);ax.set(yticks=range(3),yticklabels=[x['track'] for x in r],xlabel='Far minus near (percentage points)');save(fig,12)

fig,aa=panels(1);ax=aa[0,0];r=read('recovery_reasons'); reasons=sorted(set(x['reason'] for x in r if float(x['threshold'])==.25));bottom=np.zeros(6)
for j,reason in enumerate(reasons):
    v=[sum(int(x['count']) for x in r if x['track']==t and x['disturbance']==d and x['reason']==reason and float(x['threshold'])==.25)/518.4 for t in tracks for d in ('A','B')]
    ax.bar(range(6),v,bottom=bottom,label=reason.replace('_',' '),color=plt.cm.tab20(j));bottom+=v
ax.set(xticks=range(6),xticklabels=[t+'\n'+d for t in tracks for d in ('A','B')],ylabel='Scheduled records (%)');ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3);save(fig,13)

fig,aa=panels(1);ax=aa[0,0];r=read('leave_block_out')
for j,t in enumerate(tracks):
    a=sorted(group(r,t),key=lambda x:int(x['omitted_block']));ax.plot(range(len(a)),[100*float(x['scheduled_risk']) for x in a],color=C[j],label=t)
ax.set(xlabel='Omitted seed block (sorted)',ylabel='Scheduled risk (%)');ax.legend();save(fig,14)

fig,aa=panels();ax,bx=aa[0];r=json.loads((DATA/'resource_reconstruction.json').read_text())
ax.bar(['Training + clean','Evaluation'],[r['training_and_clean_worker_hours'],r['evaluation_worker_hours']],color=C[:2]);ax.set_ylabel('Worker hours');tag(ax,'(a) Worker time')
bx.bar(['Shards','Checkpoints'],[r['compressed_shard_bytes']/1e9,r['checkpoint_bytes']/1e9],color=C[:2]);bx.set_ylabel('Decimal GB');tag(bx,'(b) Storage');save(fig,15)
