#!/usr/bin/env python3
"""Figure 4 (Module 4, bacterial replication): 2x3 multi-panel, editable SVG."""
import os, sys, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
M4=os.path.join(ROOT,"m4_bacteria"); RES=os.path.join(M4,"results")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)
CLADE_COL={"Firmicutes":BLUE,"Gammaproteobacteria":VERM,"Actinobacteria":GREEN}
def ab(s): return s.split()[0][0]+". "+s.split()[1]

def main():
    act=pd.read_parquet(os.path.join(M4,"data","proc","activity.parquet"))
    d=pd.read_csv(os.path.join(RES,"transfer.csv"))
    p=d[d["pool"]!="(none)"].copy()
    base=d[d["pool"]=="(none)"]

    fig,axes=plt.subplots(2,3,figsize=(7.2,4.7))
    fig.subplots_adjust(left=0.125,right=0.985,top=0.93,bottom=0.115,
                        wspace=0.60,hspace=0.62)

    # (a) compounds per organism, coloured by clade
    ax=axes[0,0]
    c=act.groupby(["target_organism","clade"]).size().reset_index(name="n").sort_values("n")
    ax.barh(range(len(c)),c["n"],0.66,color=[CLADE_COL[k] for k in c["clade"]])
    for i,v in enumerate(c["n"]): ax.text(v+220,i,f"{v:,}",va="center",fontsize=5.4,color=INK2)
    ax.set_yticks(range(len(c))); ax.set_yticklabels([ab(s) for s in c["target_organism"]],fontsize=5.6)
    ax.set_xlabel("compounds"); ax.set_xlim(0,c["n"].max()*1.28)
    ax.legend(handles=[plt.Line2D([],[],marker="s",ls="",ms=3.4,color=v,label=k)
                       for k,v in CLADE_COL.items()],loc="lower right",fontsize=4.5,
              borderpad=0.15)
    grid_axis(ax,"x"); despine(ax)

    # (b) target-only baselines
    ax=axes[0,1]
    tg=sorted(base["target"].unique())
    rng=np.random.default_rng(0)
    for i,t in enumerate(tg):
        v=base[base.target==t]["roc"].values
        col=CLADE_COL[base[base.target==t]["target_clade"].iloc[0]]
        ax.scatter(i+rng.uniform(-0.09,0.09,len(v)),v,s=12,color=col,alpha=0.5,linewidths=0,zorder=3)
        ax.plot([i-0.26,i+0.26],[v.mean()]*2,color=col,lw=2.0,zorder=5,solid_capstyle="round")
    ax.set_xticks(range(len(tg))); ax.set_xticklabels([ab(t) for t in tg],fontsize=5.4)
    ax.set_ylabel("ROC-AUC, target only"); ax.axhline(0.5,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xlim(-0.5,len(tg)-0.5)
    grid_axis(ax,"y"); despine(ax)

    # (c) KEY PANEL: delta per donor, grouped by target
    ax=axes[0,2]
    t=(p.groupby(["target","pool","same_clade"])["delta"].mean().reset_index())
    ypos=[]; lab=[]; k=0; spans=[]
    for tgt in tg:
        g=t[t.target==tgt].sort_values("delta")
        k0=k
        for _,r in g.iterrows():
            col=GREEN if r.same_clade else MUTED
            ax.barh(k,r["delta"],0.68,color=col); ypos.append(k); lab.append(ab(r["pool"])); k+=1
        spans.append((tgt,k0,k-1)); k+=1.5
    ax.axvline(0,lw=0.8,color=INK2)
    ax.set_yticks(ypos); ax.set_yticklabels(lab,fontsize=4.3)
    ax.set_xlabel("Δ ROC-AUC vs target-only")
    ax.legend(handles=[plt.Line2D([],[],marker="s",ls="",ms=3.4,color=GREEN,label="same clade"),
                       plt.Line2D([],[],marker="s",ls="",ms=3.4,color=MUTED,label="different clade")],
              loc="upper left",bbox_to_anchor=(0.0,-0.13),ncol=2,fontsize=4.7)
    lo,hi=ax.get_xlim()
    for tgt,a,b in spans:
        ax.text(hi,(a+b)/2,"target:\n"+ab(tgt),ha="right",va="center",fontsize=4.6,
                color=INK,fontweight="bold")
    ax.set_xlim(lo,hi*1.05)
    ax.invert_yaxis(); grid_axis(ax,"x"); despine(ax)

    # (d) within-target paired comparison
    ax=axes[1,0]
    ok=[tg_ for tg_,g in p.groupby("target") if g.same_clade.nunique()>1]
    sub=p[p.target.isin(ok)]
    pv=sub.groupby(["target","rep","same_clade"])["delta"].mean().unstack().dropna()
    pv.columns=["different","same"]
    for _,r in pv.iterrows():
        ax.plot([0,1],[r["same"],r["different"]],color=MUTED,lw=0.6,alpha=0.65,zorder=2)
    ax.scatter([0]*len(pv),pv["same"],s=13,color=GREEN,zorder=3,linewidths=0)
    ax.scatter([1]*len(pv),pv["different"],s=13,color=MUTED,zorder=3,linewidths=0)
    for i,c_ in [(0,"same"),(1,"different")]:
        ax.plot([i-0.22,i+0.22],[pv[c_].mean()]*2,color=(GREEN if i==0 else INK2),lw=2.1,zorder=5)
    w=wilcoxon(pv["same"],pv["different"])
    ax.set_xticks([0,1]); ax.set_xticklabels(["same\nclade","different\nclade"],fontsize=5.6)
    ax.set_xlim(-0.4,1.4); ax.set_ylabel("Δ ROC-AUC vs target-only")
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_title(f"gap {+(pv['same']-pv['different']).mean():.3f}, p = {w.pvalue:.1e}",
                 fontsize=6.0,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (e) the asymmetry of M. tuberculosis
    ax=axes[1,1]
    as_t=p[p.target=="Mycobacterium tuberculosis"]["delta"]
    as_d=p[p["pool"]=="Mycobacterium tuberculosis"]["delta"]
    oth=p[(p.target!="Mycobacterium tuberculosis")&(p["pool"]!="Mycobacterium tuberculosis")]["delta"]
    groups=[("M. tb as\ntarget",as_t,GREEN),("all other\npairs",oth,MUTED),("M. tb as\ndonor",as_d,VERM)]
    rng=np.random.default_rng(3)
    for i,(lab_,v,col) in enumerate(groups):
        ax.scatter(i+rng.uniform(-0.1,0.1,len(v)),v,s=10,color=col,alpha=0.45,linewidths=0,zorder=3)
        ax.plot([i-0.26,i+0.26],[v.mean()]*2,color=col,lw=2.1,zorder=5,solid_capstyle="round")
        ax.text(i,v.mean()+0.055,f"{v.mean():+.3f}",ha="center",fontsize=5.8,
                color=INK,fontweight="bold")
    ax.axhline(0,ls=(0,(3,2)),lw=0.8,color=MUTED)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups],fontsize=5.4)
    ax.set_xlim(-0.5,2.5); ax.set_ylabel("Δ ROC-AUC")
    grid_axis(ax,"y"); despine(ax)

    # (f) fungi vs bacteria: the same experiment, two kingdoms
    ax=axes[1,2]
    fb=[]
    sm=os.path.join(ROOT,"results","size_matched.csv")
    if os.path.exists(sm):
        f=pd.read_csv(sm); b=f[f["pool"]=="(auris only)"]["roc"].mean()
        for k,lbl,same in [("C. albicans","C. albicans",True),("Candida spp.","Candida spp.",True),
                           ("Cr. neoformans","Cr. neoformans",True),("A. fumigatus","A. fumigatus",False)]:
            if k in set(f["pool"]):
                fb.append(dict(sys="fungi",donor=lbl,same=same,delta=f[f["pool"]==k]["roc"].mean()-b))
    fd=pd.DataFrame(fb)
    if len(fd):
        x=np.arange(len(fd))
        ax.bar(x,fd["delta"],0.62,color=[GREEN if s else MUTED for s in fd["same"]])
        ax.set_xticks(x); ax.set_xticklabels(fd["donor"],fontsize=4.9,rotation=30,ha="right")
    bs=p[p.same_clade==True]["delta"].mean(); bd=p[p.same_clade==False]["delta"].mean()
    ax.axhline(bs,ls=(0,(4,2)),lw=1.0,color=GREEN)
    ax.axhline(bd,ls=(0,(1,2)),lw=1.0,color=INK2)
    ax.set_ylabel("Δ ROC-AUC vs target-only")
    ax.set_title("fungi (bars) vs bacteria (lines)",fontsize=6.0,pad=3)
    ax.axhline(0,lw=0.7,color=MUTED)
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure6_bacteria"))])

if __name__=="__main__":
    main()
