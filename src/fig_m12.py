#!/usr/bin/env python3
"""Figure 12 - baseline headroom established through three independent levers,
each with a split-half independent baseline estimate.

The risk in plotting delta = AUC(pooled) - AUC(base) against AUC(base) is that
the baseline appears on both axes, so noise alone produces a negative slope.
Every panel therefore shows the naive estimate (open) next to the split-half
estimate (filled), where the baseline is measured on half A of the test fold
and the delta on half B.
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as F

HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
OUT=os.path.join(HERE,"..","figures_pub"); os.makedirs(OUT,exist_ok=True)
F.apply_style()
L=json.load(open(os.path.join(RES,"headroom_levers.json")))
KEYS=["lever1","lever2","lever3"]; COL={"lever1":F.GREEN,"lever2":F.BLUE,"lever3":F.PURPLE}
TITLE={"lever1":"Lever 1 · activity cutoff","lever2":"Lever 2 · training-set size",
       "lever3":"Lever 3 · estimator family"}

fig,axes=plt.subplots(2,3,figsize=(11.6,7.0)); ax=axes.ravel()

def fit(b,d):
    b=np.asarray(b,float); d=np.asarray(d,float)
    r,p=stats.pearsonr(b,d); sl,ic=np.polyfit(b,d,1)
    return r,p,sl,-ic/sl

# ------------------------------------------------- (a)(b)(c) per lever
for i,k in enumerate(KEYS):
    a=ax[i]; L_=L[k]; c=COL[k]
    dg=np.array(L_["degenerate"])
    bn=np.array(L_["base_naive"]); dn=np.array(L_["delta_naive"])
    bs=np.array(L_["base_sh"]);    ds=np.array(L_["delta_sh"])
    keep=~dg
    a.scatter(bn[keep],dn[keep],s=40,facecolors="none",edgecolors=c,lw=1.3,zorder=3)
    a.scatter(bs[keep],ds[keep],s=44,color=c,zorder=4,linewidths=0)
    r,p,sl,zc=fit(bs[keep],ds[keep])
    xx=np.linspace(min(bs[keep])-.02,max(bs[keep])+.03,50)
    a.plot(xx,sl*xx+(np.mean(ds[keep])-sl*np.mean(bs[keep])),color=c,lw=1.6,zorder=2)
    a.axhline(0,color="#444",lw=.9,ls="--",zorder=1)
    a.axvline(zc,color="#999",lw=.8,ls=":",zorder=1)
    for x,y,g,dd in zip(bs,ds,L_["groups"],dg):
        if dd: continue
        a.annotate(g,(x,y),textcoords="offset points",xytext=(6,5),
                   fontsize=6.0,color="#444")
    a.text(.03,.06,f"r = {r:+.3f}\np = {p:.4f}",transform=a.transAxes,
           fontsize=7.2,fontweight="bold",color=c)
    a.set_title(TITLE[k]+"\n"+L[k]["sub"],loc="left",fontweight="bold",fontsize=7.6)
    a.set_xlabel("target-only baseline ROC-AUC (half A)")
    if i==0: a.set_ylabel("Δ ROC-AUC from the pool (half B)")
    F.grid_axis(a); F.despine(a)
ax[0].text(.97,.95,"1 µM excluded:\nonly 9.9% positives,\nhalf-fold AUC undefined",
           transform=ax[0].transAxes,fontsize=5.8,color="#999",ha="right",va="top")

# ------------------------------------------------- (d) all three together
a=ax[3]
allb=[]; alld=[]
for k in KEYS:
    L_=L[k]; keep=~np.array(L_["degenerate"])
    b=np.array(L_["base_sh"])[keep]; d=np.array(L_["delta_sh"])[keep]
    a.scatter(b,d,s=40,color=COL[k],zorder=4,linewidths=0,label=TITLE[k].split("·")[1].strip())
    allb+= list(b); alld+= list(d)
allb=np.array(allb); alld=np.array(alld)
r,p,sl,zc=fit(allb,alld)
xx=np.linspace(allb.min()-.02,allb.max()+.02,50)
a.plot(xx,sl*xx+(alld.mean()-sl*allb.mean()),color="#333",lw=1.8,zorder=3)
a.axhline(0,color="#444",lw=.9,ls="--",zorder=1)
a.axvline(zc,color="#999",lw=1.0,ls=":",zorder=1)
a.text(zc+.004,alld.max()*.86,f"pooling stops\npaying at {zc:.2f}",fontsize=6.4,color="#555")
a.text(.03,.06,f"pooled across levers\nr = {r:+.3f}, p = {p:.1e}\nn = {len(allb)} configurations",
       transform=a.transAxes,fontsize=7.0,fontweight="bold",color="#333")
a.set_xlabel("target-only baseline ROC-AUC (independent estimate)")
a.set_ylabel("Δ ROC-AUC from the pool")
a.set_title("One relationship, three unrelated levers",loc="left",fontweight="bold")
a.legend(fontsize=6.0,frameon=False,loc="upper right")
F.grid_axis(a); F.despine(a)

# ------------------------------------------------- (e) RTM check
a=ax[4]
xs=np.arange(len(KEYS)); w=.34
sn=[fit(np.array(L[k]["base_naive"])[~np.array(L[k]["degenerate"])],
        np.array(L[k]["delta_naive"])[~np.array(L[k]["degenerate"])])[2] for k in KEYS]
ss=[fit(np.array(L[k]["base_sh"])[~np.array(L[k]["degenerate"])],
        np.array(L[k]["delta_sh"])[~np.array(L[k]["degenerate"])])[2] for k in KEYS]
a.bar(xs-w/2,sn,w,color="#c9c9c9",label="naive (baseline from the same fold)",zorder=3)
a.bar(xs+w/2,ss,w,color=[COL[k] for k in KEYS],label="split-half (independent baseline)",zorder=3)
_lo=min(min(sn),min(ss))
for i,(u,v) in enumerate(zip(sn,ss)):
    a.text(i,_lo*1.13,f"Δslope {(v-u):+.3f}",ha="center",fontsize=6.0,color="#555")
a.set_ylim(_lo*1.30,0.04)
a.axhline(0,color="#444",lw=.9)
a.set_xticks(xs); a.set_xticklabels([TITLE[k].split("·")[1].strip() for k in KEYS],fontsize=6.6)
a.set_ylabel("regression slope, Δ per unit baseline AUC")
a.set_title("Regression to the mean explains none of it",loc="left",fontweight="bold")
a.legend(fontsize=5.8,frameon=False,loc="lower right")
F.grid_axis(a); F.despine(a)

# ------------------------------------------------- (f) zero-crossings
a=ax[5]
zs=[fit(np.array(L[k]["base_sh"])[~np.array(L[k]["degenerate"])],
        np.array(L[k]["delta_sh"])[~np.array(L[k]["degenerate"])])[3] for k in KEYS]
yy=np.arange(len(KEYS))
a.scatter(zs,yy,s=58,color=[COL[k] for k in KEYS],zorder=4)
m=float(np.mean(zs))
a.axvline(m,color="#333",lw=1.5,zorder=2)
a.axvspan(min(zs),max(zs),color="#e8e8e8",alpha=.7,zorder=1)
a.set_xlim(min(zs)-.018,max(zs)+.018)
for z,y in zip(zs,yy):
    a.annotate(f"{z:.3f}",(z,y),textcoords="offset points",xytext=(0,9),
               ha="center",fontsize=6.6,fontweight="bold",color="#333")
a.set_yticks(yy); a.set_yticklabels([TITLE[k].split("·")[1].strip() for k in KEYS],fontsize=7)
a.set_ylim(-.7,len(KEYS)-.2)
a.set_xlabel("baseline ROC-AUC at which the pool stops helping")
a.text(m,-.55,f"mean {m:.3f}",ha="center",fontsize=7.0,fontweight="bold",color="#333")
a.set_title("Three levers, one threshold",loc="left",fontweight="bold")
F.grid_axis(a,"x"); F.despine(a)

fig.tight_layout(w_pad=1.9,h_pad=2.6)
F.panel_letters(fig,ax); F.tag_axes(fig)
F.save(fig,os.path.join(OUT,"figure12_three_levers"))
print("wrote figures_pub/figure12_three_levers.{svg,png,pdf}")
print(f"pooled across levers: r={r:+.3f} p={p:.2e} n={len(allb)}; "
      f"zero-crossings {[round(x,3) for x in zs]} mean {m:.3f}")
