#!/usr/bin/env python3
"""Figure 3 (Module 2, selectivity): 2x3 multi-panel, editable SVG."""
import os, sys, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      SERIES, BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
RES=os.path.join(ROOT,"m2_selectivity","results")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)
AU="Candidozyma auris"

def main():
    m=pd.read_parquet(os.path.join(RES,"selectivity.parquet"))
    perf=pd.read_csv(os.path.join(RES,"model_perf.csv"))
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.4))
    fig.subplots_adjust(left=0.095,right=0.985,top=0.93,bottom=0.11,wspace=0.42,hspace=0.48)

    # (a) how many compounds carry both kinds of measurement
    ax=axes[0,0]
    labs=["antifungal\n+ human","antifungal-\nactive","selective\n(SI≥10)","with\nC. auris"]
    act=m[m.fungal_active==1]
    vals=[len(m),int(m.fungal_active.sum()),int(act.selective.sum()),
          int(m[AU].notna().sum()) if AU in m.columns else 0]
    cols=[BLUE,BLUE,GREEN,ORANGE]
    ax.bar(range(4),vals,0.6,color=cols)
    for i,v in enumerate(vals):
        ax.text(i,v+max(vals)*0.025,f"{v:,}",ha="center",fontsize=6,color=INK,fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(labs,fontsize=5.2)
    ax.set_ylabel("compounds"); ax.set_ylim(0,max(vals)*1.2)
    grid_axis(ax,"y"); despine(ax)

    # (b) potency vs human cytotoxicity  - the medicinal-chemistry plane
    ax=axes[0,1]
    x=np.log10(m["best_fungal_um"].clip(1e-4,1e5))
    y=np.log10(m["human_um"].clip(1e-4,1e5))
    sel=m["SI"]>=10
    ax.scatter(x[~sel],y[~sel],s=3.4,color=MUTED,alpha=0.45,linewidths=0,label="SI < 10")
    ax.scatter(x[sel],y[sel],s=3.6,color=GREEN,alpha=0.85,linewidths=0,label="SI ≥ 10")
    lim=[min(x.min(),y.min())-0.3,max(x.max(),y.max())+0.3]
    ax.plot(lim,lim,ls=(0,(3,2)),lw=0.7,color=INK2,zorder=1)
    ax.plot(lim,[v+1 for v in lim],ls=(0,(1,2)),lw=0.7,color=GREEN,zorder=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("log$_{10}$ fungal MIC (µM)"); ax.set_ylabel("log$_{10}$ human CC (µM)")
    ax.legend(fontsize=5.0,loc="upper left")
    ax.grid(True); despine(ax)

    # (c) selectivity index distribution
    ax=axes[0,2]
    v=m.loc[m.fungal_active==1,"log_SI"].dropna()
    ax.hist(v,bins=34,color=BLUE,alpha=0.9)
    ax.axvline(1.0,ls=(0,(3,2)),lw=0.9,color=VERM)
    ax.text(1.06,ax.get_ylim()[1]*0.92,"SI = 10",fontsize=5.4,color=VERM)
    ax.axvline(float(np.median(v)),ls=(0,(1,2)),lw=0.9,color=INK2)
    ax.set_xlabel("log$_{10}$ selectivity index"); ax.set_ylabel("antifungal actives")
    ax.set_title(f"median SI = {10**np.median(v):.1f}",fontsize=6.4,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (d) the two tasks
    ax=axes[1,0]
    s=perf.groupby("task")["roc_auc"].agg(["mean","std"])
    order=[t for t in ["T1 antifungal activity","T2 selectivity (SI>=10)"] if t in s.index]
    cols2=[BLUE,VERM]
    for i,t in enumerate(order):
        ax.bar(i,s.loc[t,"mean"],0.55,color=cols2[i])
        ax.errorbar(i,s.loc[t,"mean"],yerr=s.loc[t,"std"],fmt="none",
                    ecolor=INK2,elinewidth=0.8,capsize=2.2)
        ax.text(i,s.loc[t,"mean"]+s.loc[t,"std"]+0.02,f"{s.loc[t,'mean']:.3f}",
                ha="center",fontsize=6,color=INK,fontweight="bold")
    ax.axhline(0.5,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["activity\n(T1)","selectivity\n(T2)"][:len(order)],fontsize=5.8)
    ax.set_ylabel("ROC-AUC"); ax.set_ylim(0.4,0.9)
    grid_axis(ax,"y"); despine(ax)

    # (e) per-split paired view
    ax=axes[1,1]
    p=perf.pivot_table(index="rep",columns="task",values="roc_auc")
    if p.shape[1]==2:
        a,b=p.columns[0],p.columns[1]
        for _,r in p.iterrows():
            ax.plot([0,1],[r[a],r[b]],color=MUTED,lw=0.6,alpha=0.7,zorder=2)
        ax.scatter([0]*len(p),p[a],s=11,color=BLUE,zorder=3,linewidths=0)
        ax.scatter([1]*len(p),p[b],s=11,color=VERM,zorder=3,linewidths=0)
        ax.set_xticks([0,1]); ax.set_xticklabels(["activity","selectivity"],fontsize=5.8)
        ax.set_xlim(-0.35,1.35)
    ax.axhline(0.5,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_ylabel("ROC-AUC per split")
    grid_axis(ax,"y"); despine(ax)

    # (f) SI by potency bin - is selectivity just a potency artefact?
    ax=axes[1,2]
    d=m.dropna(subset=["best_fungal_um","SI"]).copy()
    d["bin"]=pd.cut(np.log10(d["best_fungal_um"]),bins=[-4,0,1,2,3,6],
                    labels=["<1","1–10","10–10²","10²–10³",">10³"])
    g=d.groupby("bin",observed=True)["SI"].median()
    n=d.groupby("bin",observed=True)["SI"].size()
    ax.bar(range(len(g)),g.values,0.6,color=PURPLE)
    for i,(v,k) in enumerate(zip(g.values,n.values)):
        ax.text(i,v*1.06,f"n={k}",ha="center",fontsize=5.0,color=INK2)
    ax.axhline(10,ls=(0,(3,2)),lw=0.8,color=VERM)
    ax.set_yscale("log")
    ax.set_xticks(range(len(g))); ax.set_xticklabels(list(g.index),fontsize=5.2)
    ax.set_xlabel("fungal MIC (µM)"); ax.set_ylabel("median selectivity index")
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    paths=save(fig,os.path.join(FIG,"figure4_selectivity"))
    print("wrote:",*[os.path.basename(p) for p in paths])

if __name__=="__main__":
    main()
