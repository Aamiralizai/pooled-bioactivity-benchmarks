#!/usr/bin/env python3
"""Figure 2 - exploratory data analysis of the unified corpus. 3x3, editable SVG."""
import os, sys, warnings
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from figstyle import (apply_style, despine, panel_letters, save, grid_axis,
                      BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
M5=os.path.join(ROOT,"m5_crosskingdom"); FIG=os.path.join(ROOT,"figures_pub")
os.makedirs(FIG,exist_ok=True)
apply_style(7.0)
KCOL={"Bacteria":BLUE,"Fungi":VERM,"Protozoa":GREEN}
DESC=["MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
      "RingCount","NumAromaticRings","FractionCSP3","HeavyAtomCount","qed"]
def ab(s):
    p=s.split(); return p[0][0]+". "+p[1]

def main():
    act=pd.read_parquet(os.path.join(M5,"data","activity.parquet"))
    z=np.load(os.path.join(M5,"data","features.npz"),allow_pickle=True)
    F=z["F"]; smiles=z["smiles"]; scaf=z["scaffold"]
    idx={s:i for i,s in enumerate(smiles)}
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx)
    d=F[:,2048:]                                  # physchem block
    dd=pd.DataFrame(d,columns=DESC[:d.shape[1]])

    fig,axes=plt.subplots(3,3,figsize=(7.2,7.0))
    fig.subplots_adjust(left=0.105,right=0.985,top=0.955,bottom=0.065,
                        wspace=0.52,hspace=0.48)

    # (a) records per organism, by kingdom
    ax=axes[0,0]
    c=act.groupby(["target_organism","kingdom"]).size().reset_index(name="n").sort_values("n")
    ax.barh(range(len(c)),c["n"],0.72,color=[KCOL[k] for k in c["kingdom"]])
    ax.set_yticks(range(len(c))); ax.set_yticklabels([ab(s) for s in c["target_organism"]],fontsize=3.7)
    ax.set_xlabel("compounds measured"); ax.set_xscale("log"); ax.set_xlim(100,None)
    ax.legend(handles=[plt.Line2D([],[],marker="s",ls="",ms=3.2,color=v,label=k)
                       for k,v in KCOL.items()],loc="lower right",fontsize=4.2,borderpad=0.1)
    grid_axis(ax,"x"); despine(ax)

    # (b) class balance varies hugely
    ax=axes[0,1]
    r=act.groupby(["target_organism","kingdom"])["active"].mean().reset_index().sort_values("active")
    ax.barh(range(len(r)),r["active"],0.72,color=[KCOL[k] for k in r["kingdom"]])
    ax.axvline(0.5,ls=(0,(3,2)),lw=0.7,color=MUTED)
    ax.set_yticks(range(len(r))); ax.set_yticklabels([ab(s) for s in r["target_organism"]],fontsize=3.7)
    ax.set_xlabel("fraction active (≤10 µM)"); ax.set_xlim(0,0.85)
    grid_axis(ax,"x"); despine(ax)

    # (c) measurement depth - most labels are single reads
    ax=axes[0,2]
    n=act["n"].clip(upper=6)
    v=n.value_counts().sort_index()
    ax.bar(v.index,v.values/v.sum(),0.68,color=BLUE)
    for x_,y_ in zip(v.index,v.values/v.sum()):
        ax.text(x_,y_+0.012,f"{y_:.0%}",ha="center",fontsize=5.0,color=INK2)
    ax.set_xticks(range(1,7)); ax.set_xticklabels(["1","2","3","4","5","6+"])
    ax.set_xlabel("measurements per compound–organism"); ax.set_ylabel("fraction")
    ax.set_ylim(0,0.9)
    grid_axis(ax,"y"); despine(ax)

    # (d) physicochemical space - MW vs logP density
    ax=axes[1,0]
    mw=dd["MolWt"].values; lp=dd["MolLogP"].values
    m=(mw<900)&(lp>-6)&(lp<12)
    ax.hexbin(mw[m],lp[m],gridsize=38,cmap="Blues",mincnt=1,linewidths=0)
    ax.axvline(500,ls=(0,(3,2)),lw=0.7,color=VERM); ax.axhline(5,ls=(0,(3,2)),lw=0.7,color=VERM)
    ax.text(505,11.2,"Lipinski",fontsize=4.8,color=VERM)
    ax.set_xlabel("molecular weight (Da)"); ax.set_ylabel("cLogP")
    ax.grid(False); despine(ax)

    # (e) property distributions by kingdom
    ax=axes[1,1]
    first=act.drop_duplicates(["std_smiles","kingdom"])
    parts=[]; labs=[]
    for k in ["Bacteria","Fungi","Protozoa"]:
        ii=first[first["kingdom"]==k]["fi"].values
        parts.append(dd["MolLogP"].values[ii]); labs.append(k)
    bp=ax.violinplot(parts,showextrema=False,widths=0.8)
    for b,k in zip(bp["bodies"],labs):
        b.set_facecolor(KCOL[k]); b.set_alpha(0.55); b.set_edgecolor("none")
    for i,p_ in enumerate(parts):
        ax.plot([i+1-0.16,i+1+0.16],[np.median(p_)]*2,color=INK,lw=1.3,zorder=5)
    ax.set_xticks([1,2,3]); ax.set_xticklabels(labs,fontsize=5.6)
    ax.set_ylabel("cLogP"); ax.set_ylim(-4,10)
    grid_axis(ax,"y"); despine(ax)

    # (f) scaffold diversity / redundancy
    ax=axes[1,2]
    sc=pd.Series(scaf)
    vc=sc.value_counts()
    cum=np.cumsum(vc.values)/vc.values.sum()
    ax.plot(np.arange(1,len(cum)+1)/len(cum),cum,color=BLUE,lw=1.6)
    ax.plot([0,1],[0,1],ls=(0,(3,2)),lw=0.8,color=MUTED)
    f10=cum[max(0,int(0.10*len(cum))-1)]
    ax.scatter([0.10],[f10],s=18,color=VERM,zorder=5)
    ax.annotate(f"top 10% of scaffolds\ncover {f10:.0%} of compounds",(0.10,f10),
                textcoords="offset points",xytext=(12,-16),fontsize=4.8,color=VERM)
    ax.set_xlabel("fraction of scaffolds (ranked)"); ax.set_ylabel("cumulative compounds")
    ax.set_xlim(0,1); ax.set_ylim(0,1.02)
    grid_axis(ax,"y"); despine(ax)

    # (g) chemical space PCA by kingdom
    ax=axes[2,0]
    rng=np.random.default_rng(0)
    sub=rng.choice(len(F),min(9000,len(F)),replace=False)
    p=PCA(n_components=2,random_state=0).fit(F[sub][:,:2048])
    P=p.transform(F[sub][:,:2048])
    kof={}
    for k,g in first.groupby("kingdom"): kof.update({i:k for i in g["fi"].values})
    ks=np.array([kof.get(i,"?") for i in sub])
    for k in ["Bacteria","Fungi","Protozoa"]:
        m=ks==k
        ax.scatter(P[m,0],P[m,1],s=1.4,color=KCOL[k],alpha=0.28,linewidths=0)
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}%)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}%)")
    ax.set_title("fingerprint space overlaps across kingdoms",fontsize=5.8,pad=3)
    ax.grid(False); despine(ax)

    # (h) how many organisms is each compound tested against?
    ax=axes[2,1]
    per=act.groupby("std_smiles")["target_organism"].nunique().clip(upper=6)
    v=per.value_counts().sort_index()
    ax.bar(v.index,v.values,0.68,color=GREEN)
    ax.set_yscale("log")
    ax.set_xticks(range(1,7)); ax.set_xticklabels(["1","2","3","4","5","6+"])
    ax.set_xlabel("organisms a compound is tested against"); ax.set_ylabel("compounds")
    ax.set_title(f"{(per==1).mean():.0%} tested against a single organism",fontsize=5.8,pad=3)
    grid_axis(ax,"y"); despine(ax)

    # (i) compound sharing between organisms - the confound
    ax=axes[2,2]
    info=act.drop_duplicates("target_organism").set_index("target_organism")[["clade","kingdom"]]
    cp={o:set(g["std_smiles"]) for o,g in act.groupby("target_organism")}
    rows=[]
    for a in cp:
        for b in cp:
            if a==b: continue
            dist=0 if info.loc[a,"clade"]==info.loc[b,"clade"] else (
                  1 if info.loc[a,"kingdom"]==info.loc[b,"kingdom"] else 2)
            rows.append(dict(distance=dist,frac=len(cp[a]&cp[b])/max(1,len(cp[b]))))
    ov=pd.DataFrame(rows)
    rng2=np.random.default_rng(1); cols={0:GREEN,1:BLUE,2:MUTED}
    for d_ in [0,1,2]:
        vv=ov[ov.distance==d_]["frac"].values
        ax.scatter(d_+rng2.uniform(-0.17,0.17,len(vv)),vv,s=5,color=cols[d_],
                   alpha=0.4,linewidths=0,zorder=3)
        ax.plot([d_-0.28,d_+0.28],[vv.mean()]*2,color=cols[d_],lw=2.1,zorder=5)
        ax.text(d_,vv.mean()+0.045,f"{vv.mean():.0%}",ha="center",fontsize=5.6,
                color=INK,fontweight="bold")
    ax.set_xticks([0,1,2]); ax.set_xticklabels(["same\nclade","same\nkingdom","cross-\nkingdom"],fontsize=5.2)
    ax.set_xlim(-0.5,2.5); ax.set_ylabel("shared compounds")
    ax.set_title("library overlap — the confound",fontsize=5.8,pad=3)
    grid_axis(ax,"y"); despine(ax)

    panel_letters(fig,axes)
    print("wrote:",*[os.path.basename(x) for x in save(fig,os.path.join(FIG,"figure2_eda"))])

if __name__=="__main__":
    main()
