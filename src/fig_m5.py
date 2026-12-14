#!/usr/bin/env python3
"""Figure 5 (Module 5, cross-kingdom): 2x3 multi-panel, editable SVG."""
import os, sys, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
M5=os.path.join(ROOT,"m5_crosskingdom"); RES=os.path.join(M5,"results")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)
KCOL={"Bacteria":BLUE,"Fungi":VERM,"Protozoa":GREEN}
DCOL={0:GREEN,1:BLUE,2:MUTED}
DNAME={0:"same\nclade",1:"same kingdom\nother clade",2:"cross-\nkingdom"}
def ab(s):
    p=s.split(); return p[0][0]+". "+p[1]

def main():
    act=pd.read_parquet(os.path.join(M5,"data","activity.parquet"))
    df=pd.read_csv(os.path.join(RES,"transfer.csv"))
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.8))
    fig.subplots_adjust(left=0.115,right=0.985,top=0.925,bottom=0.13,
                        wspace=0.55,hspace=0.72)

    # (a) study design
    ax=axes[0,0]
    c=(act.groupby(["kingdom","clade"])["target_organism"].nunique()
         .reset_index(name="n").sort_values("n"))
    ax.barh(range(len(c)),c["n"],0.66,color=[KCOL[k] for k in c["kingdom"]])
    for i,(n,k) in enumerate(zip(c["n"],c["clade"])):
        ax.text(n+0.12,i,str(n),va="center",fontsize=5.5,color=INK2)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c["clade"],fontsize=5.3)
    ax.axvline(3,ls=(0,(3,2)),lw=0.8,color=INK2)
    ax.text(3.1,-0.55,"≥3 needed\nto be a target",fontsize=4.6,color=INK2,va="bottom")
    ax.set_xlabel("species in clade"); ax.set_xlim(0,7.2)
    ax.legend(handles=[plt.Line2D([],[],marker="s",ls="",ms=3.4,color=v,label=k)
                       for k,v in KCOL.items()],loc="lower right",fontsize=4.6,borderpad=0.15)
    grid_axis(ax,"x"); despine(ax)

    # (b) target-only baselines
    ax=axes[0,1]
    b=df.groupby(["target","target_kingdom"])["base"].mean().reset_index().sort_values("base")
    ax.barh(range(len(b)),b["base"],0.66,color=[KCOL[k] for k in b["target_kingdom"]])
    ax.set_yticks(range(len(b))); ax.set_yticklabels([ab(t) for t in b["target"]],fontsize=5.0)
    ax.set_xlabel("ROC-AUC, target only"); ax.set_xlim(0.5,1.0)
    grid_axis(ax,"x"); despine(ax)

    # (c) KEY: benefit vs phylogenetic distance
    ax=axes[0,2]
    rng=np.random.default_rng(0)
    for d_ in sorted(df["distance"].unique()):
        v=df[df["distance"]==d_]["delta"].values
        ax.scatter(d_+rng.uniform(-0.16,0.16,len(v)),v,s=4,color=DCOL[d_],
                   alpha=0.22,linewidths=0,zorder=3)
        ax.plot([d_-0.3,d_+0.3],[v.mean()]*2,color=DCOL[d_],lw=2.3,zorder=5,
                solid_capstyle="round")
        ax.text(d_,v.mean()+0.075,f"{v.mean():+.3f}",ha="center",fontsize=6.0,
                color=INK,fontweight="bold")
    r=spearmanr(df["distance"],df["delta"])
    ax.axhline(0,ls=(0,(3,2)),lw=0.8,color=MUTED)
    ax.set_xticks(sorted(DCOL)); ax.set_xticklabels([DNAME[k] for k in sorted(DCOL)],fontsize=5.0)
    ax.set_xlim(-0.5,2.5); ax.set_ylabel("Δ ROC-AUC vs target-only")
    ax.set_title(f"Spearman ρ = {r.statistic:+.3f}, p = {r.pvalue:.1e}",fontsize=6.0,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (d) paired within target-split
    ax=axes[1,0]
    pv=df.groupby(["target","rep","distance"])["delta"].mean().unstack().dropna()
    if set([0,1,2]).issubset(pv.columns):
        for _,row in pv.iterrows():
            ax.plot([0,1,2],[row[0],row[1],row[2]],color=MUTED,lw=0.5,alpha=0.55,zorder=2)
        for d_ in [0,1,2]:
            ax.scatter([d_]*len(pv),pv[d_],s=10,color=DCOL[d_],zorder=3,linewidths=0)
            ax.plot([d_-0.24,d_+0.24],[pv[d_].mean()]*2,color=DCOL[d_],lw=2.2,zorder=5)
        w=wilcoxon(pv[0],pv[2])
        ax.set_title(f"same vs cross-kingdom: p = {w.pvalue:.1e}",fontsize=6.0,pad=3)
    ax.axhline(0,ls=(0,(3,2)),lw=0.8,color=MUTED)
    ax.set_xticks([0,1,2]); ax.set_xticklabels(["same\nclade","same\nkingdom","cross-\nkingdom"],fontsize=5.2)
    ax.set_xlim(-0.45,2.45); ax.set_ylabel("Δ ROC-AUC (target mean)")
    grid_axis(ax,"y"); despine(ax)

    # (e) donor x target heatmap
    ax=axes[1,1]
    h=df.pivot_table(index="donor",columns="target",values="delta",aggfunc="mean")
    order_t=sorted(h.columns); h=h[order_t]
    dk=df.drop_duplicates("donor").set_index("donor")["donor_kingdom"]
    h=h.loc[sorted(h.index,key=lambda d:(dk.get(d,""),d))]
    v=np.nanmax(np.abs(h.values))
    im=ax.imshow(h.values,aspect="auto",cmap="RdBu_r",vmin=-v,vmax=v)
    ax.set_xticks(range(len(order_t))); ax.set_xticklabels([ab(t) for t in order_t],
                  fontsize=4.2,rotation=45,ha="right")
    ax.set_yticks(range(len(h.index))); ax.set_yticklabels([ab(d) for d in h.index],fontsize=3.7)
    ax.grid(False)
    cb=plt.colorbar(im,ax=ax,fraction=0.045,pad=0.03)
    cb.ax.tick_params(labelsize=4.3); cb.outline.set_linewidth(0.4)
    ax.set_title("donor × target  (Δ ROC-AUC)",fontsize=6.0,pad=3)

    # (f) by target kingdom
    ax=axes[1,2]
    g=df.groupby(["target_kingdom","distance"])["delta"].agg(["mean","std","size"]).reset_index()
    kk=sorted(g["target_kingdom"].unique()); wdt=0.26
    for i,d_ in enumerate([0,1,2]):
        sub=g[g["distance"]==d_].set_index("target_kingdom").reindex(kk)
        ax.bar(np.arange(len(kk))+(i-1)*wdt,sub["mean"],wdt,color=DCOL[d_],
               label=["same clade","same kingdom","cross-kingdom"][i])
    ax.axhline(0,lw=0.7,color=MUTED)
    ax.set_xticks(range(len(kk))); ax.set_xticklabels(kk,fontsize=5.4)
    ax.set_ylabel("Δ ROC-AUC"); ax.legend(fontsize=4.7,loc="upper right",borderpad=0.15)
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure7_crosskingdom"))])

if __name__=="__main__":
    main()
