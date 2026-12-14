#!/usr/bin/env python3
"""Figure 13 - fair model selection, and what the max-pool destroys.

 a  per-fold paired: nested target-only vs nested pooled, with the Module 11
    reference arms on the identical folds
 b  how much of the apparent transfer gain survives fair selection
 c  which family wins each arm once hyperparameters are nested
 d  the selected target share rho, per fold
 e  headroom inside the nested run
 f  organism-conditioned arms: does knowing the organism buy anything?
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import figstyle as F

HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,"..","results")
OUT=os.path.join(HERE,"..","figures_pub"); F.apply_style()
D=pd.read_csv(os.path.join(RES,"fully_nested.csv"))
OC=(pd.read_csv(os.path.join(RES,"organism_conditioned.csv"))
    if os.path.exists(os.path.join(RES,"organism_conditioned.csv")) else None)
fam=lambda s: str(s).split("[")[0]

fig,axes=plt.subplots(2,3,figsize=(11.6,7.0)); ax=axes.ravel()

# ------------------------------------------------------------------ (a)
ARMS=[("ref_lgb_target","LightGBM\nauris only",F.VERM),
      ("ref_logit_target","L2 logistic\nauris only",F.SKY),
      ("ref_lgb_pooled_w400","LightGBM\n+ pool, w=400",F.ORANGE),
      ("nested_target","best target-only\n(nested)",F.BLUE),
      ("nested_pooled","best pooled\n(nested)",F.GREEN)]
ARMS=[a for a in ARMS if a[0] in D.columns]
xs=np.arange(len(ARMS))
for _,r in D.iterrows():
    ax[0].plot(xs,[r[a[0]] for a in ARMS],color="#d5d5d5",lw=.6,zorder=1)
for i,(c,lab,col) in enumerate(ARMS):
    jit=np.random.default_rng(i).normal(0,.045,len(D))
    ax[0].scatter(np.full(len(D),i)+jit,D[c],s=13,color=col,alpha=.75,lw=0,zorder=3)
    ax[0].plot([i-.3,i+.3],[D[c].mean()]*2,color=col,lw=2.6,zorder=4)
    ax[0].text(i,D[c].max()+.022,f"{D[c].mean():.3f}",ha="center",fontsize=7.0,
               fontweight="bold",color=col)
ax[0].set_xticks(xs); ax[0].set_xticklabels([a[1] for a in ARMS],fontsize=6.0)
ax[0].set_ylabel("ROC-AUC, held-out $\\it{C.\\ auris}$ scaffolds")
ax[0].set_title("Everything nested inside the training folds",
                loc="left",fontweight="bold")
F.grid_axis(ax[0]); F.despine(ax[0])

# ------------------------------------------------------------------ (b)
pairs=[]
if {"ref_lgb_pooled_w400","ref_lgb_target"} <= set(D.columns):
    pairs.append(("Module 11 procedure\nLightGBM target vs\nLightGBM + pool w=400",
                  D["ref_lgb_pooled_w400"]-D["ref_lgb_target"],F.ORANGE))
pairs.append(("fully nested\nbest target vs\nbest pooled",
              D["nested_pooled"]-D["nested_target"],F.GREEN))
for i,(lab,d,c) in enumerate(pairs):
    jit=np.random.default_rng(20+i).normal(0,.05,len(d))
    ax[1].scatter(np.full(len(d),i)+jit,d,s=17,color=c,alpha=.8,lw=0,zorder=3)
    ax[1].plot([i-.28,i+.28],[d.mean()]*2,color=c,lw=2.8,zorder=4)
    bs=[np.mean(np.random.default_rng(1000+k).choice(d.values,len(d))) for k in range(8000)]
    lo,hi=np.percentile(bs,[2.5,97.5])
    ax[1].plot([i,i],[lo,hi],color=c,lw=1.3,zorder=2)
    p=stats.wilcoxon(d,np.zeros(len(d))).pvalue
    ax[1].text(i+.34,d.mean(),f"{d.mean():+.3f}\n[{lo:+.3f}, {hi:+.3f}]\np={p:.2f}",
               va="center",fontsize=6.2,fontweight="bold",color=c)
ax[1].axhline(0,color="#444",lw=1.0,ls="--",zorder=2)
ax[1].set_xticks(range(len(pairs))); ax[1].set_xticklabels([p[0] for p in pairs],fontsize=6.0)
ax[1].set_xlim(-.5,len(pairs)-.05)
ax[1].set_ylabel("Δ ROC-AUC from adding the pool")
ax[1].set_title("What survives fair model selection",loc="left",fontweight="bold")
F.grid_axis(ax[1]); F.despine(ax[1])

# ------------------------------------------------------------------ (c)
ct=D["best_target_cfg"].map(fam).value_counts()
cp=D["best_pooled_cfg"].map(fam).value_counts()
fams=sorted(set(ct.index)|set(cp.index))
x=np.arange(len(fams)); w=.36
ax[2].bar(x-w/2,[ct.get(f,0) for f in fams],w,color=F.BLUE,zorder=3,label="target-only")
ax[2].bar(x+w/2,[cp.get(f,0) for f in fams],w,color=F.GREEN,zorder=3,label="pooled")
ax[2].set_xticks(x); ax[2].set_xticklabels(fams,fontsize=6.2,rotation=20,ha="right")
ax[2].set_ylabel(f"folds won (of {len(D)})")
ax[2].set_title("Which family the inner folds pick",loc="left",fontweight="bold")
ax[2].legend(fontsize=6.2,frameon=False)
F.grid_axis(ax[2]); F.despine(ax[2])

# ------------------------------------------------------------------ (d)
rc=D["best_pooled_rho"].value_counts().sort_index()
ax[3].bar([str(v) for v in rc.index],rc.values,.6,color=F.PURPLE,zorder=3)
for i,v in enumerate(rc.values):
    ax[3].text(i,v+.08,str(int(v)),ha="center",fontsize=7,fontweight="bold",color="#333")
ax[3].set_xlabel("selected target weight share ρ")
ax[3].set_ylabel(f"folds (of {len(D)})")
ax[3].set_title("A weight chosen per fold, not per project",loc="left",fontweight="bold")
F.grid_axis(ax[3]); F.despine(ax[3])

# ------------------------------------------------------------------ (e)
b=D["nested_target"].values; d=(D["nested_pooled"]-D["nested_target"]).values
r,p=stats.pearsonr(b,d); sl,ic=np.polyfit(b,d,1)
xx=np.linspace(b.min()-.02,b.max()+.02,50)
ax[4].plot(xx,sl*xx+ic,color=F.GREEN,lw=1.6,zorder=2)
ax[4].axhline(0,color="#444",lw=.9,ls="--",zorder=1)
ax[4].scatter(b,d,s=40,color=F.GREEN,zorder=4,lw=0)
ax[4].text(.03,.07,f"r = {r:+.3f}\np = {p:.3f}",transform=ax[4].transAxes,
           fontsize=7.4,fontweight="bold",color=F.GREEN)
ax[4].set_xlabel("nested target-only ROC-AUC (per fold)")
ax[4].set_ylabel("Δ from the pool")
ax[4].set_title("Headroom persists under fair selection",loc="left",fontweight="bold")
F.grid_axis(ax[4]); F.despine(ax[4])

# ------------------------------------------------------------------ (f)
if OC is not None:
    OA=[("target_only","target only",F.VERM),("maxpool","max-pool\n(what was used)",F.ORANGE),
        ("pairs_blind","pairs,\norganism hidden","#9e9e9e"),
        ("pairs_onehot","pairs +\norganism one-hot",F.BLUE),
        ("pairs_onehot_w","pairs + one-hot,\nauris upweighted",F.GREEN)]
    OA=[a for a in OA if a[0] in OC.columns]
    xs=np.arange(len(OA))
    for _,r_ in OC.iterrows():
        ax[5].plot(xs,[r_[a[0]] for a in OA],color="#d5d5d5",lw=.6,zorder=1)
    for i,(c,lab,col) in enumerate(OA):
        ax[5].scatter(np.full(len(OC),i)+np.random.default_rng(40+i).normal(0,.045,len(OC)),
                      OC[c],s=13,color=col,alpha=.75,lw=0,zorder=3)
        ax[5].plot([i-.3,i+.3],[OC[c].mean()]*2,color=col,lw=2.6,zorder=4)
        ax[5].text(i,OC[c].max()+.018,f"{OC[c].mean():.3f}",ha="center",fontsize=6.6,
                   fontweight="bold",color=col)
    if {"pairs_onehot","pairs_blind"} <= set(OC.columns):
        dd=OC["pairs_onehot"]-OC["pairs_blind"]
        pp=stats.wilcoxon(OC["pairs_onehot"],OC["pairs_blind"]).pvalue
        ax[5].text(.5,.04,f"knowing the organism: {dd.mean():+.3f}  (p = {pp:.3f})",
                   transform=ax[5].transAxes,ha="center",fontsize=6.6,
                   fontweight="bold",color="#333")
    ax[5].set_xticks(xs); ax[5].set_xticklabels([a[1] for a in OA],fontsize=5.8)
    ax[5].set_ylabel("ROC-AUC")
    ax[5].set_title("Does organism identity carry signal?",loc="left",fontweight="bold")
    F.grid_axis(ax[5]); F.despine(ax[5])
else:
    ax[5].axis("off")
    ax[5].text(.5,.5,"organism-conditioned run\nnot yet complete",ha="center",
               va="center",transform=ax[5].transAxes,fontsize=8,color="#999")

fig.tight_layout(w_pad=2.0,h_pad=2.6)
F.panel_letters(fig,ax); F.tag_axes(fig)
F.save(fig,os.path.join(OUT,"figure13_fair_selection"))
print("wrote figures_pub/figure13_fair_selection.{svg,png,pdf}")
print(f"\nnested target {D['nested_target'].mean():.3f} | "
      f"nested pooled {D['nested_pooled'].mean():.3f} | "
      f"delta {(D['nested_pooled']-D['nested_target']).mean():+.4f} "
      f"({len(D)} folds)")
