#!/usr/bin/env python3
"""Figures. Palette validated with the dataviz validator (light mode, all-pairs)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results"); FIG=os.path.join(HERE,"..","figures")
os.makedirs(FIG,exist_ok=True)

BLUE,ORANGE,AQUA="#2a78d6","#eb6834","#1baf7a"
INK,INK2,MUTED="#0b0b0b","#52514e","#8a8983"
SURF="#fcfcfb"
plt.rcParams.update({
    "figure.facecolor":SURF,"axes.facecolor":SURF,"savefig.facecolor":SURF,
    "axes.edgecolor":MUTED,"axes.linewidth":0.8,"axes.labelcolor":INK2,
    "xtick.color":INK2,"ytick.color":INK2,"text.color":INK,
    "font.size":10,"axes.titlesize":12,"axes.grid":True,
    "grid.color":"#e6e5e0","grid.linewidth":0.7,"axes.axisbelow":True,
    "xtick.bottom":False,"ytick.left":False,
})
def clean(ax):
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)

def fig_transfer():
    f=os.path.join(RES,"per_split.csv")
    if not os.path.exists(f): return
    df=pd.read_csv(f)
    arms=[("A","auris-only\n(~145 cpds)",BLUE),("B","zero-shot transfer\n(28,141 cpds)",ORANGE),
          ("C","combined\n(w=5)",AQUA)]
    fig,ax=plt.subplots(figsize=(7,4.4))
    for i,(k,lab,c) in enumerate(arms):
        v=df[f"{k}_roc_auc"]; m,s=v.mean(),v.std()
        ax.bar(i,m,0.58,color=c,zorder=3)
        ax.errorbar(i,m,yerr=s,fmt="none",ecolor=INK2,elinewidth=1.4,capsize=5,zorder=4)
        ax.text(i,m+s+0.022,f"{m:.3f}",ha="center",va="bottom",fontsize=11,
                color=INK,fontweight="bold")
    ax.axhline(0.5,ls="--",lw=1.2,color=MUTED,zorder=2)
    ax.text(2.45,0.507,"chance",ha="right",va="bottom",fontsize=9,color=MUTED)
    ax.set_xticks(range(3)); ax.set_xticklabels([a[1] for a in arms])
    ax.set_ylabel("ROC-AUC on held-out C. auris"); ax.set_ylim(0.35,0.95)
    ax.set_title(f"Cross-species transfer, {len(df)} scaffold-disjoint splits",loc="left",pad=12)
    clean(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG,"fig1_transfer.png"),dpi=200)
    print("wrote fig1_transfer.png")

def fig_weights():
    f=os.path.join(RES,"weight_sweep_5w.csv")
    if not os.path.exists(f): return
    df=pd.read_csv(f)
    pool=df[df.method=="pooled+weight"].groupby("w")["roc"].agg(["mean","std"]).reset_index()
    base=df[df.method=="auris-only"]["roc"]
    ft=df[df.method=="finetune"]["roc"]
    fig,ax=plt.subplots(figsize=(7,4.4))
    x=np.arange(len(pool))
    ax.plot(x,pool["mean"],"-o",color=BLUE,lw=2,ms=8,zorder=4,label="pooled + auris upweighting")
    ax.fill_between(x,pool["mean"]-pool["std"],pool["mean"]+pool["std"],
                    color=BLUE,alpha=0.14,zorder=2,lw=0)
    ax.axhline(base.mean(),ls="--",lw=2,color=ORANGE,zorder=3,label="auris-only baseline")
    ax.axhline(ft.mean(),ls=":",lw=2,color=AQUA,zorder=3,label="two-stage fine-tune")
    for xi,(m) in zip(x,pool["mean"]):
        ax.text(xi,m+0.016,f"{m:.3f}",ha="center",va="bottom",fontsize=9.5,color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(w)}x" for w in pool["w"]])
    ax.set_xlabel("sample weight on C. auris rows (pool rows = 1x)")
    ax.set_ylabel("ROC-AUC on held-out C. auris")
    ax.set_title("Transfer only helps when auris data is upweighted",loc="left",pad=12)
    ax.legend(frameon=False,loc="lower right",fontsize=9)
    clean(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG,"fig2_weight_sweep.png"),dpi=200)
    print("wrote fig2_weight_sweep.png")

def fig_concordance():
    f=os.path.join(RES,"concordance.csv")
    if not os.path.exists(f): return
    df=pd.read_csv(f).sort_values("spearman")
    fig,ax=plt.subplots(figsize=(7.4,4.2))
    y=np.arange(len(df))
    cols=[BLUE if s>0.4 else ORANGE for s in df["spearman"]]
    ax.barh(y,df["spearman"],0.55,color=cols,zorder=3)
    for yi,(r,n,a) in enumerate(zip(df["spearman"],df["n_shared"],df["agreement"])):
        ax.text(r+0.018 if r>=0 else 0.018,yi,f"ρ={r:.2f}   {a:.0%} agree   n={int(n)}",
                va="center",ha="left",fontsize=9.5,color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([s.replace("Candida","C.").replace("Cryptococcus","Cr.")
                                          .replace("Aspergillus","A.") for s in df["species"]])
    ax.set_xlim(-0.05,1.32); ax.set_xlabel("Spearman ρ of pMIC vs C. auris (shared compounds)")
    ax.set_title("Cross-species concordance tracks phylogeny",loc="left",pad=12)
    ax.grid(axis="y",visible=False)
    clean(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG,"fig3_concordance.png"),dpi=200)
    print("wrote fig3_concordance.png")


def fig_size_matched():
    f=os.path.join(RES,"size_matched.csv")
    if not os.path.exists(f): return
    df=pd.read_csv(f)
    s=df.groupby("pool")["roc"].agg(["mean","std"]).sort_values("mean")
    fig,ax=plt.subplots(figsize=(7.6,4.4))
    y=np.arange(len(s))
    cols=[ORANGE if k=="(auris only)" else BLUE for k in s.index]
    ax.barh(y,s["mean"],0.55,xerr=s["std"],color=cols,zorder=3,
            error_kw=dict(ecolor=INK2,elinewidth=1.2,capsize=4))
    for yi,(m,sd) in enumerate(zip(s["mean"],s["std"])):
        ax.text(m+sd+0.012,yi,f"{m:.3f}",va="center",ha="left",fontsize=10,
                color=INK,fontweight="bold")
    ax.axvline(s.loc["(auris only)","mean"],ls="--",lw=1.2,color=ORANGE,zorder=2)
    ax.set_yticks(y); ax.set_yticklabels(s.index)
    ax.set_xlim(0.5,1.02); ax.set_xlabel("ROC-AUC on held-out C. auris")
    ax.set_title("Size-matched pools (7,000 cpds each): species identity barely matters",
                 loc="left",pad=12,fontsize=11.5)
    ax.grid(axis="y",visible=False)
    clean(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG,"fig4_size_matched.png"),dpi=200)
    print("wrote fig4_size_matched.png")

if __name__=="__main__":
    fig_transfer(); fig_weights(); fig_concordance(); fig_size_matched()
