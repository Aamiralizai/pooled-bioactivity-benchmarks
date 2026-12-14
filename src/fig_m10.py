#!/usr/bin/env python3
"""Figure 10 - model comparison and SHAP. 2x3, editable SVG."""
import os, sys, json, warnings
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
RES=os.path.join(ROOT,"m6_models","results"); FIG=os.path.join(ROOT,"figures_pub")
os.makedirs(FIG,exist_ok=True)
apply_style(7.2); NB=2048

def main():
    d=pd.read_csv(os.path.join(RES,"model_comparison_v2.csv"))
    d=d[d.rep_set=="filtered (target-derived)"].drop(columns=["rep_set"])
    z=np.load(os.path.join(RES,"shap_values.npz"),allow_pickle=True)
    top=pd.read_csv(os.path.join(RES,"shap_top_features.csv"))
    piv=d.pivot_table(index="rep",columns=["model","arm"],values="roc")

    fig,axes=plt.subplots(2,3,figsize=(7.2,4.8))
    fig.subplots_adjust(left=0.135,right=0.985,top=0.925,bottom=0.115,
                        wspace=0.50,hspace=0.58)

    # (a) target-only vs pooled, per model
    ax=axes[0,0]
    m=d.pivot_table(index="model",columns="arm",values="roc")
    m=m.sort_values("target only")
    y=np.arange(len(m))
    for i,(k,r) in enumerate(m.iterrows()):
        ax.plot([r["target only"],r["pooled (w=400)"]],[i,i],color=MUTED,lw=1.0,zorder=2)
    ax.scatter(m["target only"],y,s=17,color=BLUE,zorder=4,label="target only")
    ax.scatter(m["pooled (w=400)"],y,s=17,color=VERM,zorder=4,label="pooled (w=400)")
    ax.set_yticks(y); ax.set_yticklabels(m.index,fontsize=5.3)
    ax.set_xlabel("ROC-AUC (C. auris)"); ax.set_xlim(0.6,0.9)
    ax.legend(fontsize=4.9,loc="lower right")
    grid_axis(ax,"x"); despine(ax)

    # (b) transfer gain per family, with significance
    ax=axes[0,1]
    rows=[]
    for mod in sorted(d.model.unique()):
        a=piv[(mod,"target only")]; b=piv[(mod,"pooled (w=400)")]
        w=wilcoxon(b,a); rows.append(dict(model=mod,gain=(b-a).mean(),p=w.pvalue))
    g=pd.DataFrame(rows).sort_values("gain")
    cols=[GREEN if (r.gain>0 and r.p<0.05) else (VERM if (r.gain<0 and r.p<0.05) else MUTED)
          for r in g.itertuples()]
    ax.barh(range(len(g)),g["gain"],0.68,color=cols)
    for i,r in enumerate(g.itertuples()):
        if r.p<0.05:
            ax.text(r.gain+(0.004 if r.gain>0 else -0.004),i,"*",ha="left" if r.gain>0 else "right",
                    va="center",fontsize=8,color=INK)
    ax.axvline(0,lw=0.9,color=INK2)
    lo,hi=ax.get_xlim(); ax.set_xlim(lo-0.012,hi+0.012)
    ax.set_yticks(range(len(g))); ax.set_yticklabels(g["model"],fontsize=5.3)
    ax.set_xlabel("Δ ROC-AUC from pooling")
    _h=int(((g["gain"]>0)&(g["p"]<0.05)).sum()); _u=int(((g["gain"]<0)&(g["p"]<0.05)).sum())
    ax.set_title(f"pooling helps {_h}/{len(g)}, hurts {_u}/{len(g)}",fontsize=6.2,pad=3)
    grid_axis(ax,"x"); despine(ax)

    # (c) the simple model wins
    ax=axes[0,2]
    lr=piv[("Logistic (L2)","target only")]; lg=piv[("LightGBM","target only")]
    lgp=piv[("LightGBM","pooled (w=400)")]
    series=[("LogReg\ntarget only",lr,BLUE),("LightGBM\ntarget only",lg,MUTED),
            ("LightGBM\npooled",lgp,VERM)]
    rng=np.random.default_rng(0)
    for i,(lab,v,c) in enumerate(series):
        ax.scatter(i+rng.uniform(-0.1,0.1,len(v)),v,s=14,color=c,alpha=0.55,linewidths=0,zorder=3)
        ax.plot([i-0.26,i+0.26],[v.mean()]*2,color=c,lw=2.2,zorder=5)
        ax.text(i,v.mean()+0.021,f"{v.mean():.3f}",ha="center",fontsize=5.8,
                color=INK,fontweight="bold")
    w=wilcoxon(lr,lg)
    ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in series],fontsize=5.2)
    ax.set_xlim(-0.5,2.5); ax.set_ylabel("ROC-AUC (C. auris)")
    ax.set_title(f"LogReg > LightGBM target-only: p = {w.pvalue:.4f}",fontsize=5.9,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (d) SHAP: what the model leans on
    ax=axes[1,0]
    it,ip=z["imp_target"],z["imp_pooled"]
    shares=[(it[NB:].sum()/it.sum(),it[:NB].sum()/it.sum()),
            (ip[NB:].sum()/ip.sum(),ip[:NB].sum()/ip.sum())]
    labs=["target only","pooled (w=400)"]
    x=np.arange(2)
    ax.bar(x,[s[0] for s in shares],0.55,color=ORANGE,label="physchem descriptors")
    ax.bar(x,[s[1] for s in shares],0.55,bottom=[s[0] for s in shares],
           color=BLUE,label="ECFP bits")
    for i,s in enumerate(shares):
        ax.text(i,s[0]/2,f"{s[0]:.0%}",ha="center",va="center",fontsize=6.0,
                color="white",fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=5.5)
    ax.set_ylabel("share of total |SHAP|"); ax.set_ylim(0,1)
    ax.legend(fontsize=4.9,loc="upper right")
    ax.set_title("the pool shifts reliance to substructure",fontsize=6.0,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (e) importance correlation between arms
    ax=axes[1,1]
    ax.scatter(it,ip,s=3.5,color=MUTED,alpha=0.45,linewidths=0,zorder=3)
    desc=np.zeros(len(it),bool); desc[NB:]=True
    ax.scatter(it[desc],ip[desc],s=14,color=ORANGE,zorder=4,linewidths=0,label="descriptors")
    r=spearmanr(it,ip)
    lim=max(it.max(),ip.max())*1.05
    ax.plot([0,lim],[0,lim],ls=(0,(3,2)),lw=0.7,color=INK2)
    ax.set_xlim(0,lim); ax.set_ylim(0,lim)
    ax.set_xlabel("|SHAP|, target only"); ax.set_ylabel("|SHAP|, pooled")
    ax.set_title(f"ρ = {r.statistic:+.2f}; top-50 overlap 16/50",fontsize=6.0,pad=3)
    ax.legend(fontsize=4.9,loc="upper left")
    grid_axis(ax,"y"); despine(ax)

    # (f) top features with substructures
    ax=axes[1,2]
    t=top[top.arm=="pooled (w=400)"].head(10).iloc[::-1]
    cols=[ORANGE if k=="descriptor" else BLUE for k in t["kind"]]
    ax.barh(range(len(t)),t["mean_abs_shap"],0.68,color=cols)
    labs=[]
    for _,r in t.iterrows():
        labs.append(r["feature"] if r["kind"]=="descriptor"
                    else f"{r['feature']}  {r['substructure'][:16]}")
    ax.set_yticks(range(len(t))); ax.set_yticklabels(labs,fontsize=4.4)
    ax.set_xlabel("mean |SHAP|")
    ax.set_title("top features, pooled model",fontsize=6.0,pad=3)
    grid_axis(ax,"x"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure10_models_shap"))])

if __name__=="__main__":
    main()
