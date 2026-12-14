#!/usr/bin/env python3
"""Figure 9 - provenance vs phylogeny, and threshold sensitivity. 2x3, editable SVG."""
import os, sys, warnings
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
RES=os.path.join(ROOT,"m5_crosskingdom","results")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)
DCOL={0:GREEN,1:BLUE,2:MUTED}
NM={0:"same\nclade",1:"same\nkingdom",2:"cross-\nkingdom"}

def main():
    d=pd.read_csv(os.path.join(RES,"campaign.csv"))
    se=pd.read_csv(os.path.join(RES,"sensitivity.csv"))
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.6))
    fig.subplots_adjust(left=0.105,right=0.985,top=0.925,bottom=0.125,
                        wspace=0.46,hspace=0.62)

    # (a) shared provenance by distance
    ax=axes[0,0]
    rng=np.random.default_rng(0)
    for k in [0,1,2]:
        v=d[d.distance==k]["doc_jaccard"].values
        ax.scatter(k+rng.uniform(-0.16,0.16,len(v)),v,s=6,color=DCOL[k],alpha=0.4,
                   linewidths=0,zorder=3)
        ax.plot([k-0.28,k+0.28],[v.mean()]*2,color=DCOL[k],lw=2.2,zorder=5)
        ax.text(k,v.mean()+0.035,f"{v.mean():.3f}",ha="center",fontsize=5.8,
                color=INK,fontweight="bold")
    ax.set_xticks([0,1,2]); ax.set_xticklabels([NM[k] for k in [0,1,2]],fontsize=5.3)
    ax.set_xlim(-0.5,2.5); ax.set_ylabel("document Jaccard with target")
    ax.set_title("congeners share provenance",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (b) provenance predicts benefit
    ax=axes[0,1]
    for k in [0,1,2]:
        g=d[d.distance==k]
        ax.scatter(g["doc_jaccard"],g["delta"],s=8,color=DCOL[k],alpha=0.55,linewidths=0,zorder=3)
    b=np.polyfit(d["doc_jaccard"],d["delta"],1)
    xs=np.linspace(0,d["doc_jaccard"].max(),40)
    ax.plot(xs,np.polyval(b,xs),color=INK,lw=1.3,zorder=5)
    r=spearmanr(d["doc_jaccard"],d["delta"])
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xlabel("document Jaccard"); ax.set_ylabel("Δ ROC-AUC")
    ax.set_title(f"ρ = {r.statistic:+.2f}, p = {r.pvalue:.3f}",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (c) model comparison
    ax=axes[0,2]
    specs=[("clade\nonly",["same_clade"]),("provenance\nonly",["doc_jaccard"]),
           ("both",["same_clade","doc_jaccard"]),
           ("both +\nheadroom",["same_clade","doc_jaccard","base"])]
    xs=np.arange(len(specs)); cl=[]; cle=[]; pr=[]; pre=[]
    for _,cols in specs:
        X=sm.add_constant(d[cols].astype(float))
        m=sm.OLS(d["delta"].astype(float),X).fit()
        cl.append(m.params.get("same_clade",np.nan)); cle.append(1.96*m.bse.get("same_clade",np.nan))
        pr.append(m.params.get("doc_jaccard",np.nan)); pre.append(1.96*m.bse.get("doc_jaccard",np.nan))
    ax.errorbar(xs-0.11,cl,yerr=cle,fmt="o",ms=4.2,color=GREEN,capsize=2.4,lw=1.2,label="same clade")
    ax.errorbar(xs+0.11,pr,yerr=pre,fmt="s",ms=4.0,color=PURPLE,capsize=2.4,lw=1.2,label="provenance")
    ax.axhline(0,ls=(0,(3,2)),lw=0.8,color=MUTED)
    ax.set_xticks(xs); ax.set_xticklabels([s[0] for s in specs],fontsize=5.0)
    ax.set_ylabel("coefficient (95% CI)"); ax.legend(fontsize=4.9,loc="upper left")
    ax.set_xlim(-0.45,len(specs)-0.55)
    grid_axis(ax,"y"); despine(ax)

    # (d) THE LIMIT: no same-clade pair with zero shared papers
    ax=axes[1,0]
    for k in [2,1,0]:
        g=d[d.distance==k]
        ax.scatter(g["n_shared_docs"]+0.5,g["delta"],s=9,color=DCOL[k],alpha=0.6,
                   linewidths=0,zorder=3,label={0:"same clade",1:"same kingdom",2:"cross-kingdom"}[k])
    ax.set_xscale("log")
    zmin=d[d.same_clade==1]["n_shared_docs"].min()
    ax.axvline(zmin+0.5,ls=(0,(3,2)),lw=1.0,color=GREEN)
    ax.text(zmin+0.8,ax.get_ylim()[1]*0.92,f"fewest shared papers\nfor any same-clade pair: {int(zmin)}",
            fontsize=4.7,color=GREEN,va="top")
    ax.axhline(0,ls=(0,(1,2)),lw=0.7,color=MUTED)
    ax.set_xlabel("shared ChEMBL documents (+0.5, log)"); ax.set_ylabel("Δ ROC-AUC")
    ax.legend(fontsize=4.7,loc="lower right")
    grid_axis(ax,"y"); despine(ax)

    # (e) threshold sensitivity
    ax=axes[1,1]
    ths=[0.20,0.30,0.35,0.45,0.55,0.70]
    cov_c=[]; cov_p=[]; cla_c=[]
    for t in ths:
        c=f"cov_{t}"
        X=sm.add_constant(se[[c,"same_clade","base"]].astype(float))
        m=sm.OLS(se["delta"].astype(float),X).fit()
        cov_c.append(m.params[c]); cov_p.append(m.pvalues[c]); cla_c.append(m.params["same_clade"])
    ax.plot(ths,cov_c,"-o",color=PURPLE,ms=3.4,label="coverage coef")
    ax.plot(ths,cla_c,"-s",color=GREEN,ms=3.2,label="same-clade coef")
    for t,c_,p_ in zip(ths,cov_c,cov_p):
        if p_>0.05:
            ax.scatter([t],[c_],s=46,facecolors="none",edgecolors=VERM,lw=1.1,zorder=6)
    ax.text(0.30,cov_c[1]+0.022,"n.s.",fontsize=5.0,color=VERM,ha="center")
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xlabel("Tanimoto threshold for 'covered'"); ax.set_ylabel("coefficient")
    ax.legend(fontsize=4.9,loc="upper left")
    ax.set_title("coverage swings; clade does not",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (f) what survived, across successive controls
    ax=axes[1,2]
    steps=["raw\n8 targets","compound-\ndisjoint","independent\nreproduction",
           "+ provenance\n8 targets","+ provenance\n+ headroom\n15 targets"]
    vals=[0.0274,0.0206,0.0145,0.0136,0.0098]
    cols=[MUTED,MUTED,BLUE,GREEN,VERM]
    ax.scatter(range(len(vals)),vals,s=34,color=cols,zorder=5,linewidths=0)
    for i,v in enumerate(vals):
        ax.text(i,v+0.0016,f"{v:.4f}",ha="center",fontsize=5.4,color=INK,fontweight="bold")
    ax.text(len(vals)-1,vals[-1]-0.0035,"n.s.\n(p=0.11)",ha="center",va="top",
            fontsize=5.2,color=VERM,fontweight="bold")
    ax.plot(range(len(vals)),vals,color=INK2,lw=1.2,zorder=3)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(steps,fontsize=4.4)
    ax.set_ylabel("same-clade effect (Δ ROC-AUC)")
    ax.set_ylim(0,0.034); ax.set_xlim(-0.45,len(vals)-0.55)
    ax.set_title("the effect dissolves as controls tighten",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure9_provenance"))])

if __name__=="__main__":
    main()
