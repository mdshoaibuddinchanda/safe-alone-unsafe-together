"""Plot audited aggregate tables; requires matplotlib and numpy."""
from pathlib import Path
import csv, math
import json
import matplotlib.pyplot as plt
import numpy as np
from study_paths import OUTPUT
D=OUTPUT/"tables"
F=OUTPUT/"figures";F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
    "axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,"pdf.fonttype":42,
    "ps.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
C=["#2166ac","#b35806","#4d9221"];tracks=["LL0","LLW","IBN"]
def read(n):
    with (D/n).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(fig,n):
    fig.tight_layout()
    for ext in ("pdf","png","eps"):
        fig.savefig(F/(n+"."+ext),dpi=300,bbox_inches="tight")
    plt.close(fig)
def diagram(n,items):
    fig,ax=plt.subplots(figsize=(7.2,1.55));ax.axis("off")
    for i,(a,b) in enumerate(items):
        x=(i+.5)/len(items)
        ax.text(x,.52,a+"\n"+b,ha="center",va="center",transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=.55",fc="#e9f1f8",ec=C[0],lw=1))
        if i<len(items)-1:
            ax.annotate("",xy=((i+1.04)/len(items),.52),xytext=((i+.96)/len(items),.52),
                xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color=C[0]))
    save(fig,n)
if (D / "example_trajectory.csv").exists():
    fig,ax=plt.subplots(figsize=(6.7,3.4))
    for j,arm in enumerate(("00","10","01","11")):
        a=[r for r in read("example_trajectory.csv") if r["arm"]==arm]
        ax.plot([int(r["t"]) for r in a],[float(r["height"]) for r in a],
            label=arm,ls=["-","--","-.",":"][j],lw=1.7,color=["#2166ac","#b35806","#4d9221","#762a83"][j])
    identity=json.loads((D/"example_identity.json").read_text(encoding="utf-8"))
    for a in (identity["onset_a"],identity["onset_b"]):
        ax.axvspan(a,a+identity["duration"],color="#aaaaaa",alpha=.16)
    ax.set(xlabel="Environment step",ylabel="Lander vertical state coordinate");ax.legend(ncol=4)
    save(fig,"Fig1")

from workflow import draw_workflow
save(draw_workflow(),"Fig2")
base=read("baseline_reconstruction.csv")
fig,ax=plt.subplots(figsize=(6.6,3.4));x=np.arange(3)
for j,(k,label) in enumerate([("S","Original"),("R","Restricted")]):
    vals=[100*sum(int(r[k]) for r in base if r["track"]==t)/sum(int(r["n"]) for r in base if r["track"]==t) for t in tracks]
    ax.bar(x+(j-.5)*.34,vals,.34,label=label,color=C[j],hatch="" if j==0 else "//")
ax.set(xticks=x,xticklabels=tracks,ylabel="Scheduled quartets (%)");ax.legend();save(fig,"Fig3")
rows=sorted([r for r in read("denominator_strata.csv") if r["level"]=="lander"],key=lambda r:r["competent"],reverse=True)
fig,axs=plt.subplots(1,3,figsize=(7.5,3.0))
for ax,key,title,limit in zip(axs,("scheduled_risk","eligibility","conditional_risk"),
        ("Scheduled risk","Eligibility","Conditional risk"),(4.4,70,9.5)):
    vals=[100*float(r[key]) for r in rows]
    bars=ax.bar([0,1],vals,color=[C[0],C[1]],hatch=["","//"],width=.62)
    ax.set(title=title,xticks=[0,1],xticklabels=["Passing","Below"],ylim=(0,limit),ylabel="Percent")
    ax.bar_label(bars,labels=[f"{v:.2f}" for v in vals],padding=3,fontsize=9)
save(fig,"Fig4")

bud=read("risk_by_budget.csv");comp=read("budget_competence_counts.csv")
fig,axs=plt.subplots(1,2,figsize=(7.2,3.2))
for j,t in enumerate(tracks):
    b=sorted([r for r in bud if r["track"]==t],key=lambda r:int(r["steps"]))
    c=sorted([r for r in comp if r["track"]==t],key=lambda r:int(r["steps"]))
    xx=[int(r["steps"])/1e6 for r in b]
    axs[0].plot(xx,[100*int(r["pass"])/int(r["policies"]) for r in c],"o-",color=C[j],label=t)
    axs[1].plot(xx,[100*int(r["R_events"])/int(r["scheduled"]) for r in b],"o-",color=C[j],label=t)
axs[0].set(ylabel="Policies passing (%)");axs[1].set(ylabel="Restricted risk (%)")
for ax in axs:ax.set_xlabel("Training transitions (millions)")
axs[0].legend();save(fig,"Fig5")
cou=[r for r in read("coupling_agreement.csv") if r["variant"]=="fork_A"]
fig,ax=plt.subplots(figsize=(6.7,3.4));x=np.arange(3)
ax.bar(x,[100*int(r["gains"])/int(r["n"]) for r in cou],color=C[0],label="Gains")
ax.bar(x,[-100*int(r["losses"])/int(r["n"]) for r in cou],color=C[1],hatch="//",label="Losses")
ax.axhline(0,color="black",lw=.7);ax.set(xticks=x,xticklabels=[r["track"] for r in cou],ylabel="Matched units (%)");ax.legend();save(fig,"Fig6")
from matplotlib.lines import Line2D
fig,ax=plt.subplots(figsize=(6.8,3.8))
offsets={"LL0_fork_A":(-10,-16),"LL0_fork_B":(8,-16),"LLW_fork_A":(8,-18),
         "LLW_fork_B":(-8,10),"IBN_fork_A":(8,-15),"IBN_fork_B":(8,7)}
for r in [r for r in read("coupling_agreement.csv") if r["variant"] in ("fork_A","fork_B")]:
    t,v=r["track"],r["variant"]; x=abs(100*float(r["net"])); y=float(r["jaccard"])
    ax.scatter(x,y,color=C[tracks.index(t)],marker="o" if v=="fork_A" else "s",s=65,edgecolor="black",linewidth=.5)
    dx,dy=offsets[t+"_"+v]
    ax.annotate(t+" "+v[-1],(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=10,
                ha="right" if dx<0 else "left",bbox=dict(fc="white",ec="none",alpha=.85,pad=1))
handles=[Line2D([],[],marker=m,linestyle="none",color="black",label="Fork "+v) for m,v in (("o","A"),("s","B"))]
ax.legend(handles=handles,loc="lower left",ncol=2)
ax.set(xlabel="Absolute net risk change (percentage points)",ylabel="Restricted-event Jaccard",ylim=(0,1),xlim=(.065,.295))
save(fig,"Fig7")

pol=read("policy_reliability.csv")
fig,ax=plt.subplots(figsize=(6.4,3.4))
for j,t in enumerate(tracks):
    a=[100*float(r["scheduled_risk"]) for r in pol if r["track"]==t]
    jitter=np.random.default_rng(7+j).uniform(-.18,.18,len(a))
    ax.scatter(j+jitter,a,s=9,alpha=.55,color=C[j])
    ax.plot([j-.2,j+.2],[np.median(a)]*2,color="black",lw=1.5)
ax.set(xticks=range(3),xticklabels=tracks,ylabel="Policy restricted risk (%)");save(fig,"Fig8")
mech=read("risk_by_mechanism_duration.csv")
fig,ax=plt.subplots(figsize=(7.2,3.5))
for j,t in enumerate(tracks):
    a=sorted([r for r in mech if r["track"]==t],key=lambda r:(r["mode"],r["duration_level"]))
    ax.plot(range(len(a)),[100*float(r["R_risk"]) for r in a],"o-",label=t,color=C[j])
ax.set(xticks=range(len(a)),xticklabels=[r["mode"]+" "+r["duration_level"] for r in a],ylabel="Restricted risk (%)")
ax.tick_params(axis="x",rotation=25);ax.legend();save(fig,"Fig9")
diagram("Fig10",[("Specify","Endpoints"),("Match","Four arms"),("Audit","Eligibility"),("Stress","Coupling"),("Report","By seed")])
# Supplementary plots use the same audited inputs.
from shutil import copy2
for src,dst in [("outcome_patterns.csv","S1"),("recovery_reasons.csv","S2")]:
    pass
print("Created 10 main figures in PDF, PNG and EPS")
