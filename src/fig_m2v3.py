#!/usr/bin/env python3
"""Figure 4 (replaces the v1 selectivity figure, which showed withdrawn numbers).

Six panels on the rebuilt Module 2:
 a  what the v1 "cytotoxicity" median actually contained
 b  blind validation of the filter: v2 vs v3, dev vs held-out
 c  per-species selectivity - the 30-fold spread the best-of-six hid
 d  censoring: selective / not selective / indeterminate, by species
 e  C. auris on the primary endpoint - every compound, with its SI interval
 f  the answer depends on which human endpoint is required
"""
import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import figstyle as F

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
M2=os.path.join(ROOT,"m2_selectivity","results")
OUT=os.path.join(ROOT,"figures_pub"); F.apply_style()

S=json.load(open(os.path.join(M2,"summary_v3.json")))
A=json.load(open(os.path.join(M2,"filter_audit.json")))
AU=pd.read_parquet(os.path.join(M2,"selectivity_v3_auris.parquet"))
PRI=S["PRIMARY: direct cytotox, non-cancer"]; SEN=S["SENSITIVITY: all retained cytotox"]
CAS=S["c_auris_sensitivity"]
SHORT={"Candida albicans":"C. albicans","Cryptococcus neoformans":"Cr. neoformans",
       "Candida parapsilosis":"C. parapsilosis","Candida tropicalis":"C. tropicalis",
       "Aspergillus fumigatus":"A. fumigatus","Candidozyma auris":"C. auris"}

fig,axes=plt.subplots(2,3,figsize=(11.6,7.0)); ax=axes.ravel()

# ---------------------------------------------------------------- (a)
comp=[("protein-target IC50\n(HDAC1, hERG, COX-2 …)",25851,F.VERM),
      ("EC50, direction undefined",3916,"#e0a080"),
      ("GI50, NCI-60 tumour panel",43891,"#bdbdbd"),
      ("IC50 on a cell line,\ncytotoxicity readout",40438,F.SKY),
      ("CC50 / LC50 / TD50",6680,F.BLUE)]
y=np.arange(len(comp))[::-1]
for i,(lab,n,c) in enumerate(comp):
    ax[0].barh(y[i],n,0.7,color=c,zorder=3)
    ax[0].text(n+900,y[i],f"{n:,}",va="center",fontsize=6.4,color="#333")
ax[0].set_yticks(y); ax[0].set_yticklabels([c[0] for c in comp],fontsize=6.0)
ax[0].set_xlabel("human ChEMBL records")
ax[0].set_xlim(0,52000)
ax[0].set_title("v1 pooled all of this into one\n“cytotoxicity” median",
                loc="left",fontweight="bold",fontsize=8)
ax[0].text(.98,.06,"red + orange are not\ncytotoxicity at all",transform=ax[0].transAxes,
           ha="right",fontsize=6.0,color=F.VERM,fontweight="bold")
F.grid_axis(ax[0],"x"); F.despine(ax[0])

# ---------------------------------------------------------------- (b)
grp=["dev","held-out"]; x=np.arange(2); w=.36
for k,(ver,c) in enumerate([("v2",F.ORANGE),("v3",F.GREEN)]):
    rec=[A[f"{ver}_{g}"]["recall"] for g in grp]
    pre=[A[f"{ver}_{g}"]["precision"] for g in grp]
    ax[1].bar(x+(k-.5)*w,rec,w,color=c,zorder=3,label=f"{ver} recall")
    ax[1].plot(x+(k-.5)*w,pre,"o",ms=5,color="#333",zorder=5,
               label="precision" if k==0 else None)
    for xi,r in zip(x+(k-.5)*w,rec):
        ax[1].text(xi,r+.012,f"{r:.2f}",ha="center",fontsize=6.2,fontweight="bold",color=c)
ax[1].set_xticks(x); ax[1].set_xticklabels(["development","held-out"])
ax[1].set_ylim(.5,1.06); ax[1].axhline(1.0,color="#ccc",lw=.8,zorder=1)
ax[1].set_ylabel("recall (bars) · precision (points)")
ax[1].set_title("Blind audit of the filter, 289 assays",loc="left",fontweight="bold")
ax[1].legend(fontsize=5.8,frameon=False,loc="lower left",ncol=1)
F.grid_axis(ax[1]); F.despine(ax[1])

# ---------------------------------------------------------------- (c)
sp=[k for k in SEN if k in SHORT]
sp=sorted(sp,key=lambda k:-SEN[k]["med_SI"])
y=np.arange(len(sp))[::-1]
for i,k in enumerate(sp):
    c=F.VERM if k=="Candidozyma auris" else F.BLUE
    ax[2].barh(y[i],SEN[k]["med_SI"],.42,color=c,zorder=3,label="median SI" if i==0 else None)
    ax[2].barh(y[i]-.42,SEN[k]["med_SI_worst"],.42,color=c,alpha=.45,zorder=3,
               label="worst-case SI" if i==0 else None)
    ax[2].text(SEN[k]["med_SI"]+.6,y[i],f"n={SEN[k]['n_active']}",va="center",
               fontsize=6.0,color="#555")
ax[2].axvline(10,color="#444",lw=1.0,ls="--",zorder=4)
ax[2].text(10.4,y.min()-.8,"SI = 10",fontsize=6.2,color="#444")
ax[2].set_yticks(y-.21); ax[2].set_yticklabels([SHORT[k] for k in sp],fontsize=6.8,style="italic")
ax[2].set_xlabel("median selectivity index among actives")
ax[2].set_title("30-fold spread across species",loc="left",fontweight="bold")
ax[2].legend(fontsize=5.8,frameon=False,loc="lower right")
F.grid_axis(ax[2],"x"); F.despine(ax[2])

# ---------------------------------------------------------------- (d)
sp2=sorted([k for k in PRI if k in SHORT],key=lambda k:-PRI[k]["indet"])
y=np.arange(len(sp2))[::-1]
for i,k in enumerate(sp2):
    d=PRI[k]; sel=d["sel_median"]; ind=d["indet"]; nots=max(0.,1-sel-ind)
    ax[3].barh(y[i],sel,.68,color=F.GREEN,zorder=3)
    ax[3].barh(y[i],ind,.68,left=sel,color="#cccccc",zorder=3)
    ax[3].barh(y[i],nots,.68,left=sel+ind,color=F.VERM,zorder=3)
    ax[3].text(1.02,y[i],f"n={d['n_active']}",va="center",fontsize=6.0,color="#555")
ax[3].set_yticks(y); ax[3].set_yticklabels([SHORT[k] for k in sp2],fontsize=6.8,style="italic")
ax[3].set_xlim(0,1.14); ax[3].set_xticks([0,.25,.5,.75,1.0])
ax[3].set_xticklabels(["0","25%","50%","75%","100%"])
ax[3].set_xlabel("share of antifungal actives")
ax[3].set_title("Once censoring is respected, most\ncompounds cannot be classified",
                loc="left",fontweight="bold",fontsize=8)
ax[3].legend(handles=[Patch(color=F.GREEN,label="selective (SI ≥ 10)"),
                      Patch(color="#cccccc",label="indeterminate"),
                      Patch(color=F.VERM,label="not selective")],
             fontsize=5.8,frameon=False,loc="lower left",bbox_to_anchor=(0,-.04))
F.grid_axis(ax[3],"x"); F.despine(ax[3])

# ---------------------------------------------------------------- (e)
a=AU[AU["active"]==1].copy().sort_values("SI_median")
y=np.arange(len(a))
lo=np.clip(a["SI_lo"].values,1e-3,None)
hi=np.where(np.isfinite(a["SI_hi"].values),a["SI_hi"].values,1e4)
for i,(l,h,m) in enumerate(zip(lo,hi,a["SI_median"].values)):
    ax[4].plot([l,h],[i,i],color="#bbb",lw=2.2,solid_capstyle="round",zorder=2)
    ax[4].plot(m,i,"o",ms=5.5,color=F.VERM,zorder=4)
ax[4].axvline(10,color="#444",lw=1.1,ls="--",zorder=3)
ax[4].set_xscale("log"); ax[4].set_xlim(5e-2,2e4)
ax[4].set_yticks(y); ax[4].set_yticklabels([f"cpd {i+1}" for i in y],fontsize=6.0)
ax[4].set_xlabel("selectivity index (log scale), interval = censoring bounds")
_sel=int((a["SI_lo"]>=10).sum())
ax[4].set_title(f"Every active $\\it{{C.\\ auris}}$ compound,\n"
                f"widest endpoint (n = {len(a)})",
                loc="left",fontweight="bold",fontsize=8)
ax[4].text(.97,.055,f"{_sel} of {len(a)} clear SI = 10 here.\n"
                    f"On the strict primary endpoint\n(n = 6) none do.",
           transform=ax[4].transAxes,ha="right",fontsize=6.0,
           color=F.VERM,fontweight="bold")
F.grid_axis(ax[4],"x"); F.despine(ax[4])

# ---------------------------------------------------------------- (f)
ks=[k for k in CAS]
lbl=[k.replace("endpoint: ","").replace("cell_class: ","").replace("_"," ") for k in ks]
o=np.argsort([-CAS[k]["med_SI"] for k in ks])
ks=[ks[i] for i in o]; lbl=[lbl[i] for i in o]
y=np.arange(len(ks))[::-1]
for i,k in enumerate(ks):
    ax[5].barh(y[i],CAS[k]["med_SI"],.62,color=F.PURPLE,zorder=3)
    ax[5].text(CAS[k]["med_SI"]+.12,y[i],
               f"{CAS[k]['sel_median']*100:.0f}% sel · n={CAS[k]['n_active']}",
               va="center",fontsize=5.8,color="#555")
ax[5].axvline(10,color="#444",lw=1.0,ls="--",zorder=4)
ax[5].set_yticks(y); ax[5].set_yticklabels(lbl,fontsize=6.2)
ax[5].set_xlabel("median SI, $\\it{C.\\ auris}$ actives")
ax[5].set_title("The answer depends on which\nhuman endpoint you require",
                loc="left",fontweight="bold",fontsize=8)
F.grid_axis(ax[5],"x"); F.despine(ax[5])

fig.tight_layout(w_pad=2.0,h_pad=2.6)
F.panel_letters(fig,ax); F.tag_axes(fig)
F.save(fig,os.path.join(OUT,"figure4_selectivity"))
print("wrote figures_pub/figure4_selectivity.{svg,png,pdf}")
