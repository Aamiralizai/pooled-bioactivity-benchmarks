#!/usr/bin/env python3
"""Figure 14 - what scaffold-disjoint validation hides, and why C. auris breaks.

 a  scaffold-disjoint vs document-disjoint, 25 organisms
 b  the penalty, ranked
 c  cross-organism pooling under both protocols
 d  size ladder: three data-rich hosts cut down to C. auris dimensions
 e  the mechanism - cross-publication SAR agreement
 f  C. auris under document-disjoint: every arm
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import figstyle as F

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
R7=os.path.join(ROOT,"m7_external","results"); OUT=os.path.join(ROOT,"figures_pub")
F.apply_style()
G=pd.read_csv(os.path.join(R7,"replicate_summary.csv"))
L=pd.read_csv(os.path.join(R7,"scale_summary.csv"))
D=pd.read_csv(os.path.join(R7,"diversity.csv"))
EV=json.load(open(os.path.join(R7,"external_validation.json")))
AU_S,AU_D,AU_POOL=0.851,0.341,0.244

fig,axes=plt.subplots(2,3,figsize=(11.6,7.0)); ax=axes.ravel()

# ---------------------------------------------------------------- (a)
s=G["target_only_scaffold"].values; d=G["target_only_document"].values
ax[0].plot([.3,1.0],[.3,1.0],color="#bbb",lw=1.0,ls="--",zorder=1)
for a_,b_ in zip(s,d): ax[0].plot([a_,a_],[a_,b_],color="#ddd",lw=.7,zorder=2)
ax[0].scatter(s,d,s=34,color=F.BLUE,zorder=4,lw=0,label="25 organisms (≥400 cpds)")
ax[0].scatter([AU_S],[AU_D],s=95,marker="*",color=F.VERM,zorder=6,
              label="$\\it{C.\\ auris}$ (213 cpds)")
ax[0].axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
ax[0].text(.33,.508,"chance",fontsize=6.0,color="#444")
ax[0].set_xlim(.30,1.0); ax[0].set_ylim(.30,1.0)
ax[0].set_xlabel("scaffold-disjoint ROC-AUC (field standard)")
ax[0].set_ylabel("document-disjoint ROC-AUC")
ax[0].set_title("Separating publications costs accuracy\neverywhere",
                loc="left",fontweight="bold",fontsize=8)
ax[0].legend(fontsize=6.0,frameon=False,loc="upper left")
F.grid_axis(ax[0]); F.despine(ax[0])

# ---------------------------------------------------------------- (b)
g=G.sort_values("drop_target")
y=np.arange(len(g))
ax[1].barh(y,g["drop_target"],.72,color=F.BLUE,zorder=3)
ax[1].barh([len(g)+.8],[AU_S-AU_D],.72,color=F.VERM,zorder=3)
ax[1].axvline(g["drop_target"].mean(),color="#333",lw=1.2,ls="--",zorder=4)
ax[1].text(g["drop_target"].mean()+.008,len(g)*.35,
           f"mean\n{g['drop_target'].mean():+.3f}",fontsize=6.2,color="#333")
labs=[o.replace("Candida","C.").replace("Escherichia","E.").replace("Mycobacterium","M.")
       .replace("Streptococcus","S.").replace("Staphylococcus","S.")
       .replace("Enterococcus","E.").replace("Pseudomonas","P.")
       .replace("Acinetobacter","A.").replace("Klebsiella","K.")
       .replace("Enterobacter","E.").replace("Haemophilus","H.")
       .replace("Cryptococcus","Cr.").replace("Aspergillus","A.")
       .replace("Trypanosoma","T.").replace("Leishmania","L.")
       .replace("Plasmodium","P.").replace("Toxoplasma","Tx.")
       .replace("Bacillus","B.") for o in g["organism"]]
ax[1].set_yticks(list(y)+[len(g)+.8])
ax[1].set_yticklabels(labs+["$\\it{C.\\ auris}$"],fontsize=4.9)
ax[1].set_xlabel("ROC-AUC lost, scaffold → document")
ax[1].set_title("25/25 organisms, p < 0.0001",loc="left",fontweight="bold")
F.grid_axis(ax[1],"x"); F.despine(ax[1])

# ---------------------------------------------------------------- (c)
for i,(c,lab,col) in enumerate([("pool_gain_scaffold","scaffold-\ndisjoint",F.SKY),
                                ("pool_gain_document","document-\ndisjoint",F.BLUE)]):
    v=G[c].values
    ax[2].scatter(np.full(len(v),i)+np.random.default_rng(i).normal(0,.055,len(v)),
                  v,s=22,color=col,alpha=.8,lw=0,zorder=3)
    ax[2].plot([i-.28,i+.28],[v.mean()]*2,color=col,lw=2.6,zorder=4)
    p=stats.wilcoxon(v).pvalue
    ax[2].text(i+.33,v.mean(),f"{v.mean():+.3f}\np={p:.2f}",va="center",
               fontsize=6.4,fontweight="bold",color=col)
ax[2].scatter([1.0],[AU_POOL],s=95,marker="*",color=F.VERM,zorder=6)
ax[2].annotate("$\\it{C.\\ auris}$\n+0.244",(1.0,AU_POOL),textcoords="offset points",
               xytext=(-40,-2),fontsize=6.4,color=F.VERM,fontweight="bold")
ax[2].axhline(0,color="#444",lw=1.0,ls="--",zorder=2)
ax[2].set_xticks([0,1]); ax[2].set_xticklabels(["scaffold-\ndisjoint","document-\ndisjoint"],fontsize=6.6)
ax[2].set_xlim(-.55,1.75)
ax[2].set_ylabel("Δ ROC-AUC from the 28k pool")
ax[2].set_title("Pooling buys nothing at scale,\nunder either protocol",
                loc="left",fontweight="bold",fontsize=8)
F.grid_axis(ax[2]); F.despine(ax[2])

# ---------------------------------------------------------------- (d)
COL={"Candida albicans":F.BLUE,"Escherichia coli":F.GREEN,
     "Mycobacterium tuberculosis":F.PURPLE}
for h,gg in L.groupby("host"):
    gg=gg.sort_values("ndoc_target")
    ax[3].plot(gg.ndoc_target,gg["drop"],"o-",color=COL.get(h,"#999"),ms=4.5,lw=1.4,
               label=h.replace("Candida","C.").replace("Escherichia","E.")
                      .replace("Mycobacterium","M."),zorder=3)
ax[3].scatter([33],[AU_S-AU_D],s=110,marker="*",color=F.VERM,zorder=6)
ax[3].annotate("$\\it{C.\\ auris}$\n(real, not subsampled)",(33,AU_S-AU_D),
               textcoords="offset points",xytext=(14,-6),fontsize=6.2,
               color=F.VERM,fontweight="bold")
ax[3].set_xscale("log"); ax[3].set_xticks([33,80,150,300])
ax[3].set_xticklabels(["33","80","150","300"])
ax[3].set_xlabel("source documents in the training corpus")
ax[3].set_ylabel("ROC-AUC lost, scaffold → document")
ax[3].set_ylim(0,.58)
ax[3].set_title("Cutting a rich corpus to $\\it{C.\\ auris}$ size\ndoes not reproduce it",
                loc="left",fontweight="bold",fontsize=8)
ax[3].legend(fontsize=5.8,frameon=False,loc="upper right")
F.grid_axis(ax[3]); F.despine(ax[3])

# ---------------------------------------------------------------- (e)
lab=[s.split(" (")[0].replace("Candida","C.").replace("Escherichia","E.")
      .replace("Mycobacterium","M.") for s in D["set"]]
x=np.arange(len(D)); w=.36
cols=[F.VERM]+[F.BLUE]*(len(D)-1)
ax[4].bar(x-w/2,D["frac_nn_same_label_if_same_doc"],w,color=cols,zorder=3,
          label="neighbour in the SAME paper")
ax[4].bar(x+w/2,D["frac_nn_same_label_if_diff_doc"],w,color=cols,alpha=.45,zorder=3,
          label="neighbour in a DIFFERENT paper")
for i,v in enumerate(D["frac_nn_same_label_if_diff_doc"]):
    ax[4].text(i+w/2,v+.015,f"{v:.2f}",ha="center",fontsize=6.2,fontweight="bold",
               color=F.VERM if i==0 else "#555")
ax[4].axhline(.5,color="#444",lw=1.0,ls="--",zorder=4)
ax[4].text(len(D)-.45,.515,"chance",fontsize=6.0,color="#444",ha="right")
ax[4].set_xticks(x); ax[4].set_xticklabels(lab,fontsize=5.8,rotation=18,ha="right")
ax[4].set_ylim(0,1.02); ax[4].set_ylabel("nearest neighbour shares the label")
ax[4].set_title("The mechanism: $\\it{C.\\ auris}$ has no\ncross-publication SAR",
                loc="left",fontweight="bold",fontsize=8)
ax[4].legend(fontsize=5.6,frameon=False,loc="lower left")
F.grid_axis(ax[4]); F.despine(ax[4])

# ---------------------------------------------------------------- (f)
dd=EV["doc_disjoint"]
order=sorted(dd,key=lambda k:dd[k]["mean"])
y=np.arange(len(order))
cols=[F.GREEN if "pool" in k else F.VERM for k in order]
ax[5].barh(y,[dd[k]["mean"] for k in order],.66,color=cols,zorder=3,
           xerr=[dd[k]["sd"]/np.sqrt(12) for k in order],
           error_kw=dict(lw=1.0,ecolor="#666"))
ax[5].axvline(.5,color="#444",lw=1.1,ls="--",zorder=4)
ax[5].text(.505,-.85,"chance",fontsize=6.0,color="#444")
ax[5].set_yticks(y); ax[5].set_yticklabels([k.replace(", ","\n") for k in order],fontsize=5.8)
ax[5].set_xlim(.25,.72)
ax[5].set_xlabel("ROC-AUC, document-disjoint (12 splits)")
ax[5].set_title("$\\it{C.\\ auris}$: target-only models\ninvert across publications",
                loc="left",fontweight="bold",fontsize=8)
F.grid_axis(ax[5],"x"); F.despine(ax[5])

fig.tight_layout(w_pad=2.0,h_pad=2.7)
F.panel_letters(fig,ax); F.tag_axes(fig)
F.save(fig,os.path.join(OUT,"figure14_document_disjoint"))
print("wrote figures_pub/figure14_document_disjoint.{svg,png,pdf}")
