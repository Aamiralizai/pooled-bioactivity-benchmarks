#!/usr/bin/env python3
"""Figure 6 - what explains transfer: headroom, chemistry, or taxonomy?  2x3, editable SVG."""
import os, sys, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import spearmanr
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
RES=os.path.join(ROOT,"m5_crosskingdom","results")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)
DCOL={0:GREEN,1:BLUE,2:MUTED}
MTB="Mycobacterium tuberculosis"
def ab(s):
    p=s.split(); return p[0][0]+". "+p[1]

def trend(ax,x,y,color):
    b=np.polyfit(x,y,1); xs=np.linspace(np.min(x),np.max(x),50)
    ax.plot(xs,np.polyval(b,xs),color=color,lw=1.4,zorder=5)

def main():
    df=pd.read_csv(os.path.join(RES,"applicability.csv"))
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.6))
    fig.subplots_adjust(left=0.105,right=0.985,top=0.925,bottom=0.12,
                        wspace=0.44,hspace=0.60)

    # (a) headroom - the dominant effect
    ax=axes[0,0]
    ax.scatter(df["base"],df["delta"],s=7,color=VERM,alpha=0.5,linewidths=0,zorder=3)
    trend(ax,df["base"].values,df["delta"].values,INK)
    r=spearmanr(df["base"],df["delta"])
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xlabel("target-only baseline ROC-AUC"); ax.set_ylabel("Δ ROC-AUC from transfer")
    ax.set_title(f"headroom:  ρ = {r.statistic:+.2f}, p = {r.pvalue:.0e}",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (b) chemical coverage
    ax=axes[0,1]
    ax.scatter(df["coverage"],df["delta"],s=7,color=BLUE,alpha=0.5,linewidths=0,zorder=3)
    trend(ax,df["coverage"].values,df["delta"].values,INK)
    r=spearmanr(df["coverage"],df["delta"])
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xlabel("donor coverage of target chemistry"); ax.set_ylabel("Δ ROC-AUC")
    ax.set_title(f"chemistry:  ρ = {r.statistic:+.2f}, p = {r.pvalue:.2f}",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (c) taxonomy
    ax=axes[0,2]
    rng=np.random.default_rng(0)
    for d_ in sorted(df["distance"].unique()):
        v=df[df["distance"]==d_]["delta"].values
        ax.scatter(d_+rng.uniform(-0.15,0.15,len(v)),v,s=7,color=DCOL[d_],alpha=0.5,
                   linewidths=0,zorder=3)
        ax.plot([d_-0.28,d_+0.28],[v.mean()]*2,color=DCOL[d_],lw=2.2,zorder=5)
    r=spearmanr(df["distance"],df["delta"])
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_xticks([0,1,2]); ax.set_xticklabels(["same\nclade","same\nkingdom","cross-\nkingdom"],fontsize=5.3)
    ax.set_xlim(-0.45,2.45); ax.set_ylabel("Δ ROC-AUC")
    ax.set_title(f"taxonomy:  ρ = {r.statistic:+.2f}, p = {r.pvalue:.2f}",fontsize=6.2,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (d) partial effects, all three fitted together
    ax=axes[1,0]
    d=df.copy(); d["same clade"]=(d["distance"]==0).astype(float)
    d=d.rename(columns={"coverage":"chem. coverage","base":"baseline (headroom)"})
    cols=["same clade","chem. coverage","baseline (headroom)"]
    Xm=sm.add_constant(d[cols].astype(float))
    m=sm.OLS(d["delta"].astype(float),Xm).fit()
    y=np.arange(len(cols)); co=[m.params[c] for c in cols]; er=[1.96*m.bse[c] for c in cols]
    colr=[GREEN,BLUE,VERM]
    ax.errorbar(co,y,xerr=er,fmt="o",ms=4.4,lw=1.3,capsize=2.6,
                ecolor=INK2,mfc="none",mec="none",zorder=3)
    for i,(c_,e_,cl) in enumerate(zip(co,er,colr)):
        ax.scatter([c_],[i],s=30,color=cl,zorder=5,linewidths=0)
        pv=m.pvalues[cols[i]]
        txt="p < 0.001" if pv<0.001 else f"p = {pv:.3f}"
        ax.text(c_,i-0.30,txt,ha="center",va="bottom",fontsize=5.0,color=INK2)
    ax.axvline(0,ls=(0,(3,2)),lw=0.8,color=MUTED)
    ax.set_yticks(y); ax.set_yticklabels(cols,fontsize=5.6)
    ax.set_ylim(len(cols)-0.45,-0.65); 
    ax.set_xlabel("partial effect on Δ ROC-AUC (95% CI)")
    ax.set_title(f"fitted together: R² = {m.rsquared:.2f}",fontsize=6.2,pad=3)
    grid_axis(ax,"x"); despine(ax)

    # (e) donor breadth
    ax=axes[1,1]
    cv=df.groupby("donor")["coverage"].mean().sort_values()
    cols_=[VERM if k==MTB else MUTED for k in cv.index]
    ax.barh(range(len(cv)),cv.values,0.68,color=cols_)
    ax.set_yticks(range(len(cv))); ax.set_yticklabels([ab(k) for k in cv.index],fontsize=3.9)
    ax.set_xlabel("mean coverage of target chemistry")
    ax.set_title("donor breadth (M. tb in red)",fontsize=6.2,pad=3)
    grid_axis(ax,"x"); despine(ax)

    # (f) the asymmetry hypothesis, falsified
    ax=axes[1,2]
    o=df[df["donor"]!=MTB]; mt=df[df["donor"]==MTB]
    ax.scatter(o["coverage"],o["delta"],s=7,color=MUTED,alpha=0.45,linewidths=0,
               zorder=3,label="other donors")
    ax.scatter(mt["coverage"],mt["delta"],s=18,color=VERM,zorder=4,linewidths=0,
               label="M. tuberculosis")
    ax.axhline(0,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.axvline(o["coverage"].mean(),ls=(0,(1,2)),lw=0.8,color=INK2)
    ax.set_xlabel("donor coverage of target chemistry"); ax.set_ylabel("Δ ROC-AUC")
    ax.set_title(f"M. tb coverage {mt['coverage'].mean():.2f} vs others {o['coverage'].mean():.2f}",
                 fontsize=6.0,pad=3)
    ax.legend(fontsize=4.9,loc="upper left")
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure8_mechanism"))])

if __name__=="__main__":
    main()
