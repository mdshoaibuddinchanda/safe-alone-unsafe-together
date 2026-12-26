"""Draw the study design without using experimental observations."""
import matplotlib.pyplot as plt

def draw_workflow():
    fig,ax=plt.subplots(figsize=(8.4,6.4))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    edge='#2166ac';light='#edf4fa'
    def box(x,y,text,fill=light,size=9):
        ax.text(x,y,text,ha='center',va='center',fontsize=size,transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=.45',fc=fill,ec=edge,lw=1.1),zorder=3)
    def arrow(x1,y1,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),xycoords='axes fraction',
            arrowprops=dict(arrowstyle='->',color=edge,lw=1.1),zorder=1)
    def bus(xs,top,bottom):
        ax.plot([min(xs),max(xs)],[top,top],color=edge,lw=1,transform=ax.transAxes)
        for x in xs:arrow(x,top,x,bottom)
    box(.25,.94,'1  Historical calibration\n84 fits · design development')
    box(.75,.94,'2  Independent pilot\n24 fits · feasibility')
    arrow(.25,.89,.43,.81);arrow(.75,.89,.57,.81)
    box(.5,.78,'3  Frozen main experiment\n270 PPO policies · 3 budgets × 30 seeds per track')
    ax.plot([.5,.5],[.745,.70],color=edge,lw=1,transform=ax.transAxes)
    bus([.17,.5,.83],.70,.655)
    for x,label in zip([.17,.5,.83],['Lander · wind off','Lander · wind on','Noisy pendulum']):
        box(x,.625,label)
    for x in [.17,.5,.83]:ax.plot([x,x],[.595,.55],color=edge,lw=1,transform=ax.transAxes)
    ax.plot([.17,.83],[.55,.55],color=edge,lw=1,transform=ax.transAxes)
    arrow(.5,.55,.5,.52)
    box(.5,.495,'4  Matched four-arm evaluation')
    ax.plot([.5,.5],[.47,.445],color=edge,lw=1,transform=ax.transAxes)
    bus([.13,.38,.62,.87],.445,.408)
    for x,label in zip([.13,.38,.62,.87],['Clean','A only','B only','A + B']):
        box(x,.38,label)
        ax.plot([x,x],[.355,.32],color=edge,lw=1,transform=ax.transAxes)
    ax.plot([.13,.87],[.32,.32],color=edge,lw=1,transform=ax.transAxes)
    arrow(.5,.32,.5,.29)
    box(.5,.26,'5  Coupling sensitivity\nShared · exact repeat · fork at A · fork at B')
    arrow(.5,.22,.5,.17)
    box(.5,.115,'6  Scientific outputs\nSafety and restricted events · eligibility · competence\nCoupling disagreement · recovery and exposure · seed uncertainty')
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02)
    return fig
