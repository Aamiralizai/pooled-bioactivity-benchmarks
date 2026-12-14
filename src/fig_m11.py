#!/usr/bin/env python3
"""Figure 11 - the transfer effect is a property of the baseline, not the data.

Six panels:
 a  four arms on identical folds, paired per-split lines
 b  pooling flips sign: per-split delta for LightGBM vs L2 logistic
 c  headroom within C. auris: transfer delta vs baseline AUC across cutoffs
 d  per-model forest of pooled-minus-target (corrected Module 10)
 e  weight selection: nested vs naive vs fixed grid
 f  endpoint definition is not the driver
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import figstyle as F

HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
M6=os.path.join(HERE,"..","m6_models","results")
OUT=os.path.join(HERE,"..","figures_pub"); os.makedirs(OUT,exist_ok=True)
F.apply_style()

dec=pd.read_csv(os.path.join(RES,"decisive.csv"))
nw =pd.read_csv(os.path.join(RES,"nested_weight.csv"))
es =pd.read_json(os.path.join(RES,"endpoint_sensitivity.json")).T
m6 =pd.read_csv(os.path.join(M6,"model_comparison_v2.csv"))

fig,axes=plt.subplots(2,3,figsize=(11.6,7.0))
ax=axes.ravel()

# ---------------------------------------------------------------- (a)
A=["lgb_target","lgb_pooled","logit_pooled","logit_target"]
LB=["LightGBM\nauris only","LightGBM\n+ pool","L2 logistic\n+ pool","L2 logistic\nauris only"]
CL=[F.VERM,F.ORANGE,F.SKY,F.BLUE]
xs=np.arange(len(A))
for _,r in dec.iterrows():
    ax[0].plot(xs,[r[a] for a in A],color="#cccccc",lw=0.6,zorder=1)
for i,a in enumerate(A):
    ax[0].scatter(np.full(len(dec),i)+np.random.default_rng(i).normal(0,.045,len(dec)),
                  dec[a],s=13,color=CL[i],alpha=.75,zorder=3,linewidths=0)
    ax[0].plot([i-.3,i+.3],[dec[a].mean()]*2,color=CL[i],lw=2.4,zorder=4)
    ax[0].text(i,dec[a].max()+.022,f"{dec[a].mean():.3f}",ha="center",
               fontsize=7.2,fontweight="bold",color=CL[i])
ax[0].set_xticks(xs); ax[0].set_xticklabels(LB,fontsize=6.6)
ax[0].set_ylabel("ROC-AUC, held-out $\\it{C.\\ auris}$ scaffolds")
ax[0].set_title("Four arms, identical folds and pool",loc="left",fontweight="bold")
ax[0].set_ylim(.50,1.0); F.grid_axis(ax[0]); F.despine(ax[0])

# ---------------------------------------------------------------- (b)
dl=dec["lgb_pooled"]-dec["lgb_target"]; dg=dec["logit_pooled"]-dec["logit_target"]
for i,(d,c,lab) in enumerate([(dl,F.VERM,"LightGBM"),(dg,F.BLUE,"L2 logistic")]):
    ax[1].scatter(np.full(len(d),i)+np.random.default_rng(9+i).normal(0,.05,len(d)),
                  d,s=16,color=c,alpha=.8,linewidths=0,zorder=3)
    ax[1].plot([i-.28,i+.28],[d.mean()]*2,color=c,lw=2.6,zorder=4)
    p=stats.wilcoxon(d,np.zeros(len(d))).pvalue
    ax[1].text(i+.36,d.mean(),f"{d.mean():+.3f}\np={p:.3f}",ha="left",
               va="center",fontsize=6.8,fontweight="bold",color=c)
ax[1].axhline(0,color="#444",lw=.9,ls="--",zorder=2)
ax[1].set_xticks([0,1]); ax[1].set_xticklabels(["LightGBM","L2 logistic"])
ax[1].set_xlim(-.45,1.95)
ax[1].set_ylabel("Δ ROC-AUC from adding the pool")
ax[1].set_title("The same pool helps one model, harms the other",
                loc="left",fontweight="bold")
F.grid_axis(ax[1]); F.despine(ax[1])

# ---------------------------------------------------------------- (c)
cut=es[es.index.str.startswith("cutoff")].copy()
cut["um"]=[float(i.split(":")[1].replace("uM","").strip()) for i in cut.index]
cut=cut.sort_values("um")
x=cut["target_only"].astype(float).values; y=cut["delta"].astype(float).values
r,pv=stats.pearsonr(x,y); sl,ic=np.polyfit(x,y,1)
xx=np.linspace(x.min()-.02,x.max()+.02,50)
ax[2].plot(xx,sl*xx+ic,color=F.GREEN,lw=1.6,zorder=2)
ax[2].axhline(0,color="#444",lw=.9,ls="--",zorder=1)
ax[2].scatter(x,y,s=46,color=F.GREEN,zorder=4,linewidths=0)
for xi,yi,u in zip(x,y,cut["um"]):
    ax[2].annotate(f"{u:g} µM",(xi,yi),textcoords="offset points",
                   xytext=(6,5),fontsize=6.6,color="#333")
zc=-ic/sl
ax[2].axvline(zc,color="#888",lw=.8,ls=":",zorder=1)
ax[2].text(zc,y.max()*.92,f" no benefit\n beyond {zc:.2f}",fontsize=6.4,color="#555")
ax[2].text(.03,.06,f"r = {r:+.3f}\np = {pv:.4f}",transform=ax[2].transAxes,
           fontsize=7.4,fontweight="bold",color=F.GREEN)
ax[2].set_xlabel("target-only baseline ROC-AUC")
ax[2].set_ylabel("Δ ROC-AUC from the pool")
ax[2].set_title("Transfer gain is baseline headroom",loc="left",fontweight="bold")
F.grid_axis(ax[2]); F.despine(ax[2])

# ---------------------------------------------------------------- (d)
g=m6[m6.rep_set=="filtered (target-derived)"]
p=g.pivot_table(index=["model","rep"],columns="arm",values="roc").reset_index()
st=[]
for m,gg in p.groupby("model"):
    d=(gg["pooled (w=400)"]-gg["target only"]).values
    st.append((m,d.mean(),d.std()/np.sqrt(len(d)),
               stats.wilcoxon(gg["pooled (w=400)"],gg["target only"]).pvalue))
st=sorted(st,key=lambda t:t[1])
yy=np.arange(len(st))
for i,(m,mu,se,pp) in enumerate(st):
    c=F.GREEN if (pp<.05 and mu>0) else (F.VERM if pp<.05 else "#9e9e9e")
    ax[3].errorbar(mu,i,xerr=1.96*se,fmt="o",ms=5,color=c,lw=1.4,capsize=2.4,zorder=3)
    if pp<.05: ax[3].text(mu+(.012 if mu>0 else -.012),i+.26,f"p={pp:.3f}",
                          fontsize=6.0,color=c,ha="left" if mu>0 else "right")
ax[3].axvline(0,color="#444",lw=.9,ls="--",zorder=1)
ax[3].set_yticks(yy); ax[3].set_yticklabels([s[0] for s in st],fontsize=7)
ax[3].set_xlabel("Δ ROC-AUC, pooled (w=400) − target only")
ax[3].set_title("Pooling is not robust across model families",
                loc="left",fontweight="bold")
F.grid_axis(ax[3],"x"); F.despine(ax[3])

# ---------------------------------------------------------------- (e)
ws=[1,5,25,100,400]
mu=[nw[f"fixed_w{w}"].mean() for w in ws]
sd=[nw[f"fixed_w{w}"].std()/np.sqrt(len(nw)) for w in ws]
ax[4].errorbar(range(len(ws)),mu,yerr=sd,fmt="o-",color=F.PURPLE,ms=5,lw=1.5,
               capsize=2.6,zorder=3,label="fixed weight")
ax[4].axhline(nw["target_only"].mean(),color=F.VERM,lw=1.4,ls="--",zorder=2,
              label=f"LightGBM target-only ({nw['target_only'].mean():.3f})")
ax[4].axhline(dec["logit_target"].mean(),color=F.BLUE,lw=1.6,zorder=2,
              label=f"L2 logistic target-only ({dec['logit_target'].mean():.3f})")
ax[4].scatter([len(ws)-.5],[nw["nested"].mean()],marker="D",s=42,color=F.GREEN,
              zorder=5,label=f"nested ({nw['nested'].mean():.3f})")
ax[4].scatter([len(ws)-.5],[nw["naive_best"].mean()],marker="X",s=48,
              color="#9e9e9e",zorder=5,
              label=f"selected on test ({nw['naive_best'].mean():.3f})")
ax[4].set_xticks(list(range(len(ws)))+[len(ws)-.5])
ax[4].set_xticklabels([str(w) for w in ws]+["sel."],fontsize=6.8)
ax[4].set_xlabel("$\\it{C.\\ auris}$ sample weight")
ax[4].set_ylabel("ROC-AUC")
ax[4].set_title("Honest weight selection costs +0.013",loc="left",fontweight="bold")
ax[4].legend(fontsize=5.6,frameon=False,loc="lower right")
F.grid_axis(ax[4]); F.despine(ax[4])

# ---------------------------------------------------------------- (f)
ep=es[es.index.str.startswith("endpoint")]
lbls=[i.split(":")[1].strip() for i in ep.index]
t=ep["target_only"].astype(float).values; q=ep["pooled"].astype(float).values
xx=np.arange(len(lbls)); w=.34
ax[5].bar(xx-w/2,t,w,color=F.VERM,label="target only",zorder=3)
ax[5].bar(xx+w/2,q,w,color=F.ORANGE,label="pooled (w=400)",zorder=3)
for i,(a,b) in enumerate(zip(t,q)):
    ax[5].text(i,max(a,b)+.012,f"{b-a:+.3f}",ha="center",fontsize=6.6,
               fontweight="bold",color="#333")
ax[5].axhline(dec["logit_target"].mean(),color=F.BLUE,lw=1.5,ls="-",zorder=4)
ax[5].text(len(lbls)-.45,dec["logit_target"].mean()+.012,"L2 logistic, target only",
           fontsize=6.0,color=F.BLUE,ha="right")
ax[5].set_xticks(xx); ax[5].set_xticklabels(lbls,fontsize=6.4)
ax[5].set_ylim(.5,.92); ax[5].set_ylabel("ROC-AUC")
ax[5].set_title("Endpoint definition is not the driver",loc="left",fontweight="bold")
ax[5].legend(fontsize=6.0,frameon=False,loc="upper left")
F.grid_axis(ax[5]); F.despine(ax[5])

fig.tight_layout(w_pad=1.9,h_pad=2.3)
F.panel_letters(fig,ax)
F.tag_axes(fig)
F.save(fig,os.path.join(OUT,"figure11_baseline_artefact"))
print("wrote figures_pub/figure11_baseline_artefact.{svg,png,pdf}")
