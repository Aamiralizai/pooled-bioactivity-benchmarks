#!/usr/bin/env python3
"""Figure 1 (Module 1, compounds): 2x3 multi-panel, editable SVG."""
import os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, seaborn as sns
import matplotlib.pyplot as plt
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED, FAINT)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
RES=os.path.join(ROOT,"results"); PROC=os.path.join(ROOT,"data","proc")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)

def short(s):
    return (s.replace("Candidozyma","C.").replace("Candida","C.")
             .replace("Cryptococcus","Cr.").replace("Aspergillus","A."))

def strip_summary(ax, groups, values, colors, jitter=0.085, ms=13, seed=0):
    """Raw per-split points + a mean bar. Shows the spread instead of hiding it."""
    rng=np.random.default_rng(seed)
    for i,(g,v,c) in enumerate(zip(groups,values,colors)):
        v=np.asarray(v,float)
        ax.scatter(i+rng.uniform(-jitter,jitter,len(v)), v, s=ms, color=c,
                   alpha=0.45, linewidths=0, zorder=3)
        m=v.mean()
        ax.plot([i-0.27,i+0.27],[m,m], color=c, lw=2.1, zorder=5, solid_capstyle="round")
        ax.text(i, ax.get_ylim()[1], "", fontsize=1)   # keep autoscale sane
    return

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    ps=pd.read_csv(os.path.join(RES,"per_split.csv"))
    cc=pd.read_csv(os.path.join(RES,"concordance.csv"))
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.6))
    fig.subplots_adjust(left=0.135,right=0.985,top=0.935,bottom=0.115,
                        wspace=0.66,hspace=0.55)

    # (a) compounds per species -------------------------------------------
    ax=axes[0,0]
    c=act.groupby("target_organism").size().sort_values()
    cols=[VERM if "auris" in s else BLUE for s in c.index]
    ax.barh(range(len(c)),c.values,0.66,color=cols)
    for i,v in enumerate(c.values):
        ax.text(v+420,i,f"{v:,}",va="center",fontsize=5.7,color=INK2)
    ax.set_yticks(range(len(c))); ax.set_yticklabels([short(s) for s in c.index],fontsize=6.0)
    ax.set_xlabel("compounds tested"); ax.set_xlim(0,c.max()*1.36)
    ax.set_xticks([0,10000,20000]); ax.set_xticklabels(["0","10k","20k"])
    grid_axis(ax,"x"); despine(ax)

    # (b) C. auris attrition ----------------------------------------------
    ax=axes[0,1]
    steps=["in\nChEMBL","potency\nendpoint","SMILES\n+ value","final\nQC"]
    vals=[291,232,223,int((act.target_organism=="Candidozyma auris").sum())]
    ax.plot(range(4),vals,"-",color=VERM,lw=1.6,zorder=3)
    ax.scatter(range(4),vals,s=26,color=VERM,zorder=4,linewidths=0)
    ax.fill_between(range(4),vals,150,color=VERM,alpha=0.09,lw=0)
    for i,v in enumerate(vals):
        ax.annotate(str(v),(i,v),textcoords="offset points",xytext=(0,7),
                    ha="center",fontsize=6.2,color=INK,fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(steps,fontsize=5.5)
    ax.set_ylabel("C. auris compounds"); ax.set_ylim(150,330)
    ax.set_xlim(-0.35,3.35)
    grid_axis(ax,"y"); despine(ax)

    # (c) three arms, raw splits ------------------------------------------
    ax=axes[0,2]
    arms=[("A","auris\nonly",BLUE),("B","zero-shot\ntransfer",VERM),("C","combined\nw=5",GREEN)]
    ax.set_ylim(0.35,0.98)
    strip_summary(ax,[a[1] for a in arms],
                  [ps[f"{k}_roc_auc"].values for k,_,_ in arms],
                  [a[2] for a in arms])
    for i,(k,_,c) in enumerate(arms):
        m=ps[f"{k}_roc_auc"].mean()
        ax.text(i+0.33,m,f"{m:.2f}",ha="left",va="center",
                fontsize=6.2,color=INK,fontweight="bold")
    ax.axhline(0.5,ls=(0,(3,2)),lw=0.8,color=MUTED,zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels([a[1] for a in arms],fontsize=5.7)
    ax.set_xlim(-0.5,2.85); ax.set_ylabel("ROC-AUC (C. auris)")
    grid_axis(ax,"y"); despine(ax)

    # (d) weight sweep ------------------------------------------------------
    ax=axes[1,0]
    w=pd.concat([pd.read_csv(os.path.join(RES,"weight_sweep_5w.csv")),
                 pd.read_csv(os.path.join(RES,"weight_sweep.csv"))],ignore_index=True)
    pool=w[w.method=="pooled+weight"].groupby("w")["roc"].agg(["mean","std"]).reset_index()
    base=w[w.method=="auris-only"]["roc"].mean(); ft=w[w.method=="finetune"]["roc"].mean()
    x=np.arange(len(pool))
    ax.fill_between(x,pool["mean"]-pool["std"],pool["mean"]+pool["std"],
                    color=BLUE,alpha=0.14,lw=0)
    ax.plot(x,pool["mean"],color=BLUE,lw=1.7,zorder=4)
    ax.scatter(x,pool["mean"],s=24,color=BLUE,zorder=5,linewidths=0)
    ax.axhline(base,ls=(0,(4,2)),lw=1.1,color=VERM,zorder=3,label="auris-only")
    ax.axhline(ft,ls=(0,(1,2)),lw=1.1,color=PURPLE,zorder=3,label="fine-tune")
    ax.plot([],[],color=BLUE,lw=1.7,label="pooled + upweight")
    ax.set_xlim(-0.35,len(x)-1+0.35)
    ax.legend(loc="lower right",fontsize=5.1,borderpad=0.2)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)}×" for v in pool["w"]])
    ax.set_xlabel("weight on C. auris rows"); ax.set_ylabel("ROC-AUC (C. auris)")
    grid_axis(ax,"y"); despine(ax)

    # (e) concordance -------------------------------------------------------
    ax=axes[1,1]
    cc=cc.sort_values("spearman")
    cols=[VERM if r<0.3 else BLUE for r in cc["spearman"]]
    ax.barh(range(len(cc)),cc["spearman"],0.66,color=cols)
    for i,(r,n) in enumerate(zip(cc["spearman"],cc["n_shared"])):
        ax.text(max(r,0)+0.035,i,f"{r:.2f}  n={int(n)}",va="center",fontsize=5.4,color=INK2)
    ax.set_yticks(range(len(cc))); ax.set_yticklabels([short(s) for s in cc["species"]],fontsize=6.0)
    ax.set_xlabel("Spearman ρ of pMIC vs C. auris"); ax.set_xlim(-0.02,1.32)
    ax.set_xticks([0,0.5,1.0])
    grid_axis(ax,"x"); despine(ax)

    # (f) size-matched pools, raw splits -----------------------------------
    ax=axes[1,2]
    p=os.path.join(RES,"size_matched.csv")
    if os.path.exists(p):
        sm=pd.read_csv(p)
        order=sm.groupby("pool")["roc"].mean().sort_values().index.tolist()
        rng=np.random.default_rng(1)
        for i,k in enumerate(order):
            v=sm.loc[sm["pool"]==k,"roc"].values
            c=VERM if "auris only" in k else BLUE
            ax.scatter(v,i+rng.uniform(-0.1,0.1,len(v)),s=11,color=c,alpha=0.45,
                       linewidths=0,zorder=3)
            ax.plot([v.mean()]*2,[i-0.27,i+0.27],color=c,lw=2.1,zorder=5,
                    solid_capstyle="round")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([k.replace("(auris only)","auris only") for k in order],fontsize=5.7)
        ax.set_xlabel("ROC-AUC (size-matched pools)"); ax.set_xlim(0.5,1.0)
    grid_axis(ax,"x"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure3_compounds"))])

if __name__=="__main__":
    main()
