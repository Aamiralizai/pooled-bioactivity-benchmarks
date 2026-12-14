#!/usr/bin/env python3
"""Figure 2 (Module 3, transcriptome compendium): 2x3 multi-panel, editable SVG."""
import os, sys, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      SERIES, STUDY5, OTHER, BLUE, VERM, GREEN, PURPLE, ORANGE, SKY,
                      INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.join(HERE,".."); M3=os.path.join(ROOT,"m3_transcriptome")
RES=os.path.join(M3,"results"); COMP=os.path.join(M3,"data","compendium")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)

def main():
    sm=pd.read_csv(os.path.join(COMP,"samples.csv"))
    pca=np.load(os.path.join(RES,"pca.npz"),allow_pickle=True)
    pcs,pcs2,study=pca["pcs"],pca["pcs2"],pca["study"]
    var,var2=pca["var"],pca["var2"]
    pcdf=pd.read_csv(os.path.join(RES,"pca_study_structure.csv"))
    link=pd.read_csv(os.path.join(RES,"metadata_linkage.csv"))
    power=pd.read_csv(os.path.join(RES,"power_curve.csv"))

    fig,axes=plt.subplots(2,3,figsize=(7.2,4.4))
    fig.subplots_adjust(left=0.105,right=0.985,top=0.94,bottom=0.105,wspace=0.44,hspace=0.46)
    # name the five largest studies; the tail folds into one muted class, because
    # nine simultaneously CVD-distinguishable hues do not exist
    order=sm.groupby("gse").size().sort_values(ascending=False).index.tolist()
    named=order[:5]
    studies=sorted(pd.unique(study))
    cmap={s:(STUDY5[named.index(s)] if s in named else OTHER) for s in studies}

    # (a) samples per study
    ax=axes[0,0]
    c=sm.groupby("gse").size().sort_values()
    ax.barh(range(len(c)),c.values,0.62,color=[cmap[s] for s in c.index])
    for i,v in enumerate(c.values):
        ax.text(v+2.5,i,str(v),va="center",fontsize=5.4,color=INK2)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index,fontsize=5.2)
    ax.set_xlabel("samples"); ax.set_xlim(0,c.max()*1.22)
    grid_axis(ax,"x"); despine(ax)

    # (b) PCA raw -> study structure
    ax=axes[0,1]
    for s in studies:
        m=study==s
        ax.scatter(pcs[m,0],pcs[m,1],s=7,color=cmap[s],alpha=0.85,linewidths=0,label=s)
    ax.set_xlabel(f"PC1 ({var[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({var[1]*100:.0f}%)")
    ax.set_title("raw: clusters = studies",fontsize=6.4,pad=3)
    ax.text(0.97,0.97,f"PC1–3 study $R^2$ = {pcdf.head(3)['study_R2'].mean():.2f}",
            transform=ax.transAxes,ha="right",va="top",fontsize=5.2,color=INK2)
    ax.grid(True); despine(ax)

    # (c) PCA after study-centering
    ax=axes[0,2]
    for s in studies:
        m=study==s
        ax.scatter(pcs2[m,0],pcs2[m,1],s=7,color=cmap[s],alpha=0.85,linewidths=0)
    ax.set_xlabel(f"PC1 ({var2[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({var2[1]*100:.0f}%)")
    lo,hi=np.percentile(pcs2[:,1],[1,99]); pad=0.22*(hi-lo)
    ax.set_ylim(lo-pad,hi+pad)
    xl,xh=np.percentile(pcs2[:,0],[1,99]); xp=0.18*(xh-xl)
    ax.set_xlim(xl-xp,xh+xp)
    ax.set_title("study-centred",fontsize=6.4,pad=3)
    ax.grid(True); despine(ax)
    ax.text(0.97,0.03,"colours as in a; grey = smaller studies",transform=ax.transAxes,
            ha="right",va="bottom",fontsize=4.8,color=MUTED)

    # (d) variance explained by study, per PC
    ax=axes[1,0]
    x=pcdf["PC"].values[:8]
    ax.bar(x-0.19,pcdf["var_explained"].values[:8],0.38,color=BLUE,label="variance explained")
    ax.bar(x+0.19,pcdf["study_R2"].values[:8],0.38,color=VERM,label="study $R^2$")
    ax.set_xlabel("principal component"); ax.set_ylabel("fraction")
    ax.set_xticks(x); ax.set_ylim(0,1.0)
    ax.legend(fontsize=5.0,loc="upper right")
    grid_axis(ax,"y"); despine(ax)

    # (e) metadata linkability
    ax=axes[1,1]
    link=link.sort_values("matrix_cols")
    y=np.arange(len(link))
    ax.barh(y,link["matrix_cols"],0.62,color="#d8d7d1",label="matrix columns")
    ax.barh(y,link["linked"],0.62,color=GREEN,label="linked to GEO metadata")
    ax.set_yticks(y); ax.set_yticklabels(link["gse"],fontsize=5.2)
    ax.set_xlabel("samples")
    tot=link["matrix_cols"].sum(); lk=link["linked"].sum()
    ax.set_title(f"only {lk}/{tot} ({lk/tot:.0%}) auto-linkable",fontsize=6.2,pad=3)
    ax.legend(fontsize=5.0,loc="lower right")
    grid_axis(ax,"x"); despine(ax)

    # (f) power curve
    ax=axes[1,2]
    cols={0.25:PURPLE,0.5:BLUE,1.0:VERM}
    for d in sorted(power.effect_sd.unique()):
        s=power[power.effect_sd==d]
        ax.plot(s["n_train"],s["auc_mean"],"-o",color=cols.get(d,BLUE),
                label=f"{d} SD",ms=2.8)
        ax.fill_between(s["n_train"],s["auc_mean"]-s["auc_sd"],s["auc_mean"]+s["auc_sd"],
                        color=cols.get(d,BLUE),alpha=0.12,lw=0)
    ax.axhline(0.8,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.text(ax.get_xlim()[1],0.807,"AUC 0.8",ha="right",va="bottom",fontsize=5.0,color=MUTED)
    ax.set_xlabel("independent samples in training"); ax.set_ylabel("out-of-sample ROC-AUC")
    ax.set_ylim(0.45,1.03); ax.legend(title="effect size",fontsize=5.0,title_fontsize=5.2,loc="lower right")
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    paths=save(fig,os.path.join(FIG,"figure5_transcriptome"))
    print("wrote:",*[os.path.basename(p) for p in paths])

if __name__=="__main__":
    main()
