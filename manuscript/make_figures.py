#!/usr/bin/env python3
"""Main-text figures for the manuscript. Editable SVG + PDF + PNG."""
import os,sys,json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","src"))
import figstyle as F
HERE=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(HERE,"..")
OUT=os.path.join(HERE,"figures"); os.makedirs(OUT,exist_ok=True)
F.apply_style()
REP=pd.read_csv(os.path.join(R,"m7_external","results","replicate_summary.csv"))
DEC=pd.read_csv(os.path.join(R,"m9_crypto","results","decomposition_summary.csv"))
CN =pd.read_csv(os.path.join(R,"m9_crypto","results","cn_model.csv"))
APP=pd.read_parquet(os.path.join(R,"m9_crypto","results","cn_applicability.parquet"))
PP =pd.read_csv(os.path.join(R,"m9_crypto","results","cn_per_paper_ci.csv"))
AU =pd.read_parquet(os.path.join(R,"m7_external","results","auris_predictions.parquet"))
PAIR=pd.read_csv(os.path.join(R,"m9_crypto","results","pairwise_panel_per_organism.csv"))
PAIR=PAIR.rename(columns={"dataset":"organism"})
PSUM=pd.read_csv(os.path.join(R,"m9_crypto","results","pairwise_panel_summary.csv"),index_col=0)
CSUM=pd.read_csv(os.path.join(R,"m9_crypto","results","pairwise_cn_summary.csv"),index_col=0)
ASY=pd.read_csv(os.path.join(R,"m9_crypto","results","assay_vs_publication_summary.csv"),index_col=0)
MRK=pd.read_csv(os.path.join(R,"m9_crypto","results","model_ranking_summary.csv"))
PPCI=pd.read_csv(os.path.join(R,"m9_crypto","results","cn_per_paper_ci.csv"))
NUM=json.load(open(os.path.join(HERE,"numbers.json")))
RT=os.path.join(HERE,"sensitivity","tables")
T20=pd.read_csv(os.path.join(RT,"table_S20_within_by_protocol.csv"))
T21=pd.read_csv(os.path.join(RT,"table_S21_feature_ablation.csv"))
T22=pd.read_csv(os.path.join(RT,"table_S22_matched_training_size.csv"))
T23=pd.read_csv(os.path.join(RT,"table_S23_multi_study_control.csv"))
T24=pd.read_csv(os.path.join(RT,"table_S24_threshold_sensitivity.csv"))
T25=pd.read_csv(os.path.join(RT,"table_S25_holdout_stability.csv"))
T26=pd.read_csv(os.path.join(RT,"table_S26_panel_protocol_invariance.csv"))
T27=pd.read_csv(os.path.join(RT,"table_S27_prevalence_matched.csv"))
T28=pd.read_csv(os.path.join(RT,"table_S28_bindingdb_independence.csv"))
T29=pd.read_csv(os.path.join(RT,"table_S29_cluster_uncertainty.csv"))
OV=pd.read_csv(os.path.join(HERE,"supplementary","tables",
                            "table_S14_bindingdb_overlap.csv"))
BD=pd.read_csv(os.path.join(HERE,"supplementary","tables",
                            "table_S13_bindingdb.csv"))
GP="publication (pair-level sharing)"; GS="publication x Murcko scaffold (series proxy)"
M=REP.merge(DEC,on="organism").merge(PAIR,on="organism",suffixes=("","_x"))
sys.path.insert(0,os.path.join(R,"src"))
from pairauc import decompose_pairwise, decompose_fast
def short(o):
    p=o.split(); return (p[0][0]+". "+" ".join(p[1:])) if len(p)>1 else o

# ══════════════════ FIGURE 2 ══════════════════
fig,ax=plt.subplots(3,3,figsize=(11.0,9.6))
a=ax[0,0]; a.axis("off")
# Both protocols decomposed, so the overstatement can be compared between them.
# All four values come from the same controlled refit (Table S26), which holds
# the splits, seeds and model fixed across the two arms. Taking the pooled
# values from the main pipeline instead would mix two fits and give annotated
# gaps that disagree with the text.
PI=json.load(open(os.path.join(HERE,"sensitivity","panel_protocol_invariance.json")))
a.text(0,1.00,"A pooled score overstates within-study ranking under\n"
              "both protocols, and more under the field standard",
       fontsize=8.0,fontweight="bold",va="top",transform=a.transAxes)
X0,X1=.34,.80
_x=lambda v: X0+(X1-X0)*(v-.5)/.5
for nm,desc,c,po_,aw_,ytop in [
        ("scaffold-disjoint","compounds from one paper fall on both sides",
         F.VERM,PI["pooled_scaffold"],PI["auc_w_scaffold"],.855),
        ("study-disjoint","whole studies, or assays, held out",
         F.ORANGE,PI["pooled_study"],PI["auc_w_study"],.445)]:
    a.text(0,ytop,nm,fontsize=7.4,fontweight="bold",color=c,va="top",
           transform=a.transAxes)
    a.text(0,ytop-.047,desc,fontsize=5.9,color="#555",va="top",transform=a.transAxes)
    for j,(lab,v,al) in enumerate([("pooled",po_,1.0),("within-study",aw_,.42)]):
        yy=ytop-.155-j*.085
        a.add_patch(Rectangle((X0,yy),_x(v)-X0,.058,facecolor=c,alpha=al,
                              edgecolor="none",transform=a.transAxes,clip_on=False))
        a.text(X0-.018,yy+.029,lab,fontsize=6.3,color="#333",ha="right",va="center",
               transform=a.transAxes)
        a.text(_x(v)+.015,yy+.029,f"{v:.3f}",fontsize=7.4,fontweight="bold",color=c,
               ha="left",va="center",transform=a.transAxes)
    # the overstated span, outlined on the pooled bar itself
    a.add_patch(Rectangle((_x(aw_),yy+.085),_x(po_)-_x(aw_),.058,facecolor="none",
                          edgecolor="white",lw=.9,ls=(0,(1.6,1.2)),
                          transform=a.transAxes,clip_on=False,zorder=5))
    a.text(0,ytop-.300,f"overstated by {po_-aw_:.3f}",fontsize=6.9,fontweight="bold",
           color=c,va="top",transform=a.transAxes)
a.plot([X0,X0],[.205,.760],color="#999",lw=.8,ls=":",transform=a.transAxes,
       clip_on=False)
a.text(X0,.180,"chance",fontsize=5.6,color="#999",ha="center",va="top",
       transform=a.transAxes)
a.text(0,.085,f"{PI['organisms']} organisms · identical splits and one fixed model "
       f"in\nboth arms · Supplementary Table S26",
       fontsize=5.8,color="#777",va="top",transform=a.transAxes)

a=ax[0,1]
s,d=M.target_only_scaffold.values,M.target_only_document.values
a.plot([.55,1.0],[.55,1.0],color="#c8c8c8",lw=1.0,ls="--",zorder=1)
for x,y in zip(s,d): a.plot([x,x],[x,y],color="#e2e2e2",lw=.8,zorder=2)
a.scatter(s,d,s=30,color=F.BLUE,zorder=4,lw=0)
a.set_xlim(.55,.98); a.set_ylim(.55,.98)
a.set_xlabel("scaffold-disjoint ROC-AUC"); a.set_ylabel("study-disjoint ROC-AUC")
a.set_title("Holding out studies costs\n0.085 AUC in 25/25 organisms",
            loc="left",fontweight="bold",fontsize=8)
a.text(.04,.90,"25/25 organisms",transform=a.transAxes,fontsize=7,color=F.BLUE,fontweight="bold")
F.grid_axis(a); F.despine(a)

a=ax[1,0]
xs=np.arange(3); lab=["pooled","$\\mathrm{AUC}_B$\ncross-study","$\\mathrm{AUC}_W$\nwithin-study"]
_c=["pooled","auc_between","auc_within"]
vals=[float(PAIR[c].mean()) for c in _c]
cols=[F.ORANGE,"#9e9e9e",F.BLUE]
for i,(v,c) in enumerate(zip(vals,cols)):
    a.bar(i,v,.62,color=c,zorder=3)
for i,col in enumerate(_c):
    a.scatter(np.full(len(PAIR),i)+np.random.default_rng(i).normal(0,.06,len(PAIR)),
              PAIR[col],s=8,color="#333",alpha=.45,zorder=5,lw=0)
    a.text(i,PAIR[col].max()+.018,f"{vals[i]:.3f}",ha="center",fontsize=8,
           fontweight="bold",color=cols[i],zorder=6)
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=2)
a.text(2.42,.507,"chance",fontsize=6,color="#444",ha="right")
a.set_xticks(xs); a.set_xticklabels(lab,fontsize=6.8)
a.set_ylim(.45,1.0); a.set_ylabel("ROC-AUC, study-disjoint")
a.set_title(f"Exact decomposition: cross-study\npairs carry $f_B$ = {PAIR.f_between.mean():.3f} of the weight",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

a=ax[1,1]
g=PAIR.sort_values("auc_within")
y=np.arange(len(g))
a.hlines(y,g.auc_within,g.pooled,color="#dcdcdc",lw=2.0,zorder=1)
a.scatter(g.pooled,y,s=17,color=F.ORANGE,zorder=3,label="pooled")
a.scatter(g.auc_within,y,s=17,color=F.BLUE,zorder=3,label="$\\mathrm{AUC}_W$")
a.axvline(.5,color="#444",lw=.9,ls=":",zorder=2)
a.set_yticks(y); a.set_yticklabels([short(o) for o in g.organism],fontsize=4.6)
a.set_xlabel("ROC-AUC"); a.set_xlim(.45,.95)
a.set_title(f"$\\mathrm{{AUC}}_W$ is below 0.70 in "
            f"{int((PAIR.auc_within<0.70).sum())} of {len(PAIR)} organisms",loc="left",
            fontweight="bold",fontsize=8)
a.legend(fontsize=5.8,frameon=False,loc="lower right")
F.grid_axis(a,"x"); F.despine(a)
fig.tight_layout(w_pad=2.0,h_pad=2.4); F.panel_letters(fig,ax.ravel()); F.tag_axes(fig)
# (e) within-study ranking per organism, under both protocols
a=ax[0,2]
a.plot([.54,.86],[.54,.86],color="#c8c8c8",lw=1.0,ls="--",zorder=1)
for x_,y_ in zip(T26.AUC_W_study,T26.AUC_W_scaffold):
    a.plot([x_,x_],[x_,y_],color="#e2e2e2",lw=.8,zorder=2)
a.scatter(T26.AUC_W_study,T26.AUC_W_scaffold,s=30,color=F.GREEN,zorder=4,lw=0)
_up=int((T26.AUC_W_scaffold>T26.AUC_W_study).sum())
a.text(.04,.93,f"higher under scaffold\nsplitting in {_up} of {len(T26)}",
       transform=a.transAxes,fontsize=6.4,color=F.GREEN,fontweight="bold")
a.set_xlabel("$\\mathrm{AUC}_W$, study-disjoint")
a.set_ylabel("$\\mathrm{AUC}_W$, scaffold-disjoint")
a.set_xlim(.54,.86); a.set_ylim(.54,.86)
a.set_title("The within-study term moves too,\nby about half as much",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (f) how the protocol change splits between the two components
a=ax[1,2]
a.scatter(T26.d_pooled,T26.d_AUC_W,s=30,color=F.PURPLE,zorder=4,lw=0)
a.axhline(0,color="#444",lw=.9,ls=":",zorder=1)
a.plot([0,.18],[0,.18],color="#c8c8c8",lw=1.0,ls="--",zorder=1)
a.text(.168,.166,"equal",fontsize=5.8,color="#999",ha="right",rotation=38)
for nm,dx,dy,va in (("Trypanosoma brucei",0,.010,"bottom"),
                    ("Toxoplasma gondii",.013,.006,"bottom")):
    r=T26[T26.organism==nm]
    if len(r):
        a.text(float(r.d_pooled.iloc[0])+dx,float(r.d_AUC_W.iloc[0])+dy,short(nm),
               fontsize=5.6,color="#555",ha="center",va=va)
a.margins(y=.12)
a.set_xlabel("change in pooled AUC"); a.set_ylabel("change in $\\mathrm{AUC}_W$")
a.set_title("Per organism, the pooled value moves\nfurther than its within-study part",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (g) both headline quantities under stricter eligibility rules
a=ax[2,0]
_t=T24.drop_duplicates(subset=["organisms"]).sort_values("organisms",ascending=False)
x=np.arange(len(_t)); wd=.37
a.bar(x-wd/2,_t.mean_gap,wd,color=F.ORANGE,zorder=3,label="$\\mathrm{AUC}_B-\\mathrm{AUC}_W$")
a.bar(x+wd/2,_t.mean_drop,wd,color=F.VERM,zorder=3,label="scaffold-to-study drop")
for i,(g_,d_) in enumerate(zip(_t.mean_gap,_t.mean_drop)):
    a.text(i-wd/2,g_+.004,f"{g_:.3f}",ha="center",fontsize=5.8,fontweight="bold",color=F.ORANGE)
    a.text(i+wd/2,d_+.004,f"{d_:.3f}",ha="center",fontsize=5.8,fontweight="bold",color=F.VERM)
a.set_xticks(x); a.set_xticklabels([f"{int(o_)}\norganisms" for o_ in _t.organisms],fontsize=6.2)
a.set_ylabel("mean across the panel"); a.set_ylim(0,.20)
a.legend(fontsize=5.8,frameon=False,loc="upper right")
a.set_title("Both survive every eligibility rule\nwe tried",loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (h) resampling intervals for the panel quantities
a=ax[2,1]
_f=T29[T29.resampling_unit=="organism"].reset_index(drop=True)
lab=["scaffold-to-study\ndrop","$\\mathrm{AUC}_B-\\mathrm{AUC}_W$"]
for i,r in _f.iterrows():
    a.plot([r.ci_low,r.ci_high],[i,i],color=F.BLUE,lw=2.2,zorder=3,
           solid_capstyle="butt")
    a.scatter([r.estimate],[i],s=46,color=F.BLUE,zorder=4,lw=0)
    a.text(r.ci_high+.004,i,f"{r.estimate:.3f} ({r.ci_low:.3f}–{r.ci_high:.3f})",
           fontsize=6.0,va="center",color=F.BLUE,fontweight="bold")
a.axvline(0,color="#444",lw=1.0,ls="--",zorder=1)
a.set_yticks(range(len(_f))); a.set_yticklabels(lab,fontsize=6.6)
a.set_ylim(-.6,len(_f)-.1); a.set_xlim(-.01,.30)
a.set_xlabel("ROC-AUC difference")
a.set_title("Resampling organisms, both intervals\nstay clear of zero",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a,which="x"); F.despine(a)

# (i) training-set size as an explanation of the drop
a=ax[2,2]
_s=T22.copy()
arms=list(dict.fromkeys(_s.arm))
x=np.arange(len(arms)); wd=.37
for off,prot,c in ((-wd/2,"scaffold-disjoint",F.VERM),(wd/2,"study-disjoint",F.ORANGE)):
    rows=[_s[(_s.arm==k)&(_s.protocol==prot)] for k in arms]
    sel=[float(r.pooled_AUC.iloc[0]) for r in rows]
    a.bar(x+off,sel,wd,color=c,zorder=3,label=prot)
    for i,(v,r) in enumerate(zip(sel,rows)):
        a.text(i+off,v+.006,f"{v:.3f}",ha="center",fontsize=6.0,fontweight="bold",color=c)
        a.text(i+off,.555,f"{int(r.mean_training_compounds.iloc[0]):,}",ha="center",
               fontsize=5.6,color="white",fontweight="bold",rotation=90)
a.text(0,-.165,"figures inside the bars are training compounds",
       transform=a.transAxes,fontsize=5.6,color="#777",ha="left")
for i,k in enumerate(arms):
    d_=(float(_s[(_s.arm==k)&(_s.protocol=="scaffold-disjoint")].pooled_AUC.iloc[0])
        -float(_s[(_s.arm==k)&(_s.protocol=="study-disjoint")].pooled_AUC.iloc[0]))
    a.text(i,.52,f"drop {d_:.4f}",ha="center",fontsize=6.2,color="#333",
           fontweight="bold")
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(x); a.set_xticklabels([k.replace(" ","\n") for k in arms],fontsize=6.2)
a.set_ylabel("pooled ROC-AUC"); a.set_ylim(.48,.99)
a.legend(fontsize=5.8,frameon=False,loc="upper center",ncol=2,
         bbox_to_anchor=(.5,1.02),columnspacing=1.0,handlelength=1.1)
a.set_title("Equalising the training sets leaves\nthe drop where it was",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

F.save(fig,os.path.join(OUT,"figure2")); print("figure2 done")

# ══════════════════ FIGURE 3 : the exact pairwise decomposition ══════════════
fig,ax=plt.subplots(2,3,figsize=(11.0,6.4))

# (a) what the identity says, and the weights it carries
a=ax[0,0]; a.axis("off")
a.text(0,1.00,"Every positive-negative pair is inside one\nstudy or across two",
       fontsize=8.4,fontweight="bold",va="top",transform=a.transAxes)
a.text(0,.795,r"$\mathrm{AUC}_{\mathrm{pooled}}=f_W\,\mathrm{AUC}_W+f_B\,\mathrm{AUC}_B$",
       fontsize=10.5,va="top",transform=a.transAxes)
a.text(0,.700,"exact, no modelling assumption. $\\mathrm{AUC}_B$ re-enumerated\ndirectly on 61 folds to confirm it",
       fontsize=5.9,color="#777",va="top",transform=a.transAxes)
fW=float(PAIR.f_within.mean()); fB=float(PAIR.f_between.mean())
aw=float(PAIR.auc_within.mean()); ab=float(PAIR.auc_between.mean())
po=float(PAIR.pooled.mean())
# weight bar
y0=.50
a.add_patch(Rectangle((0,y0),fW,.085,facecolor=F.BLUE,edgecolor="none",
                      transform=a.transAxes,clip_on=False))
a.add_patch(Rectangle((fW,y0),1-fW,.085,facecolor=F.ORANGE,edgecolor="none",
                      transform=a.transAxes,clip_on=False))
a.text(0,y0+.125,"share of all positive-negative pairs",fontsize=6.2,color="#555",
       transform=a.transAxes)
a.annotate(f"within-study\n$f_W$ = {fW:.3f}",xy=(fW/2,y0),
           xytext=(.02,y0-.16),fontsize=6.4,color=F.BLUE,fontweight="bold",
           transform=a.transAxes,ha="left",
           arrowprops=dict(arrowstyle="-",color=F.BLUE,lw=.8))
a.text(.55,y0+.025,f"cross-study   $f_B$ = {fB:.3f}",fontsize=6.6,
       color="white",fontweight="bold",transform=a.transAxes,ha="center")
for i,(lab,v,c) in enumerate([("$\\mathrm{AUC}_{\\mathrm{pooled}}$",po,"#555"),
                              ("$\\mathrm{AUC}_B$  cross-study",ab,F.ORANGE),
                              ("$\\mathrm{AUC}_W$  within-study",aw,F.BLUE)]):
    yy=.23-i*.095
    a.text(.02,yy,lab,fontsize=7.0,color=c,transform=a.transAxes,va="center")
    a.text(.78,yy,f"{v:.3f}",fontsize=9.0,fontweight="bold",color=c,
           transform=a.transAxes,va="center")
a.text(0,-.10,"25 organisms, study-disjoint",fontsize=5.9,color="#777",
       transform=a.transAxes,va="top")

# (b) the weight is near 1 in every organism
a=ax[0,1]
d=PAIR.sort_values("f_between")
a.barh(np.arange(len(d)),d.f_between.values,.74,color=F.ORANGE,zorder=3)
a.axvline(1.0,color="#333",lw=.9,ls="--",zorder=4)
a.set_yticks(np.arange(len(d)))
a.set_yticklabels([short(o) for o in d.organism],fontsize=4.6)
a.set_xlim(.80,1.005); a.set_xlabel("$f_B$, share of pairs that are cross-study")
a.set_title("Cross-study pairs carry almost\nall of the weight, in every organism",
            loc="left",fontweight="bold",fontsize=8)
a.text(.803,len(d)*0.62,f"median {d.f_between.median():.3f}\nminimum {d.f_between.min():.3f}",
       fontsize=6.0,color="#555",va="center",ha="left",
       bbox=dict(boxstyle="round,pad=0.25",fc="white",ec="none",alpha=.85))
F.grid_axis(a,"x"); F.despine(a)

# (c) the two components, paired, per organism
a=ax[1,0]
d=PAIR.sort_values("auc_within")
yy=np.arange(len(d))
a.hlines(yy,d.auc_within,d.auc_between,color="#cfcfcf",lw=1.5,zorder=2)
a.scatter(d.auc_within,yy,s=20,color=F.BLUE,zorder=4,lw=0,label="$\\mathrm{AUC}_W$")
a.scatter(d.auc_between,yy,s=20,color=F.ORANGE,zorder=4,lw=0,label="$\\mathrm{AUC}_B$")
a.axvline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_yticks(yy); a.set_yticklabels([short(o) for o in d.organism],fontsize=4.6)
a.set_xlabel("ROC-AUC"); a.set_xlim(.45,.95)
gap=float((PAIR.auc_between-PAIR.auc_within).mean())
a.set_title(f"Same predictions, two components:\ngap {gap:+.3f}, positive in 25/25",
            loc="left",fontweight="bold",fontsize=8)
a.legend(fontsize=6.0,loc="lower right")
F.grid_axis(a,"x"); F.despine(a)

# (d) pooled tracks AUC_B, not AUC_W
a=ax[1,1]
a.plot([.55,.95],[.55,.95],color="#c8c8c8",lw=1.0,ls="--",zorder=1)
a.scatter(PAIR.pooled,PAIR.auc_between,s=30,color=F.ORANGE,zorder=3,lw=0,
          label="$\\mathrm{AUC}_B$")
a.scatter(PAIR.pooled,PAIR.auc_within,s=30,color=F.BLUE,zorder=3,lw=0,
          label="$\\mathrm{AUC}_W$")
rb=stats.pearsonr(PAIR.pooled,PAIR.auc_between); rw=stats.pearsonr(PAIR.pooled,PAIR.auc_within)
a.text(.03,.96,f"$\\mathrm{{AUC}}_B$:  $r$ = {rb[0]:.4f}",transform=a.transAxes,
       fontsize=6.6,fontweight="bold",color=F.ORANGE,va="top")
a.text(.03,.90,f"$\\mathrm{{AUC}}_W$:  $r$ = {rw[0]:.3f}, $p$ = {rw[1]:.3f}",
       transform=a.transAxes,fontsize=6.6,fontweight="bold",color=F.BLUE,va="top")
a.set_xlabel("pooled ROC-AUC"); a.set_ylabel("component ROC-AUC")
a.set_ylim(.50,.95)
a.set_title("A higher pooled score tracks the cross-\nstudy term, not the within one",
            loc="left",fontweight="bold",fontsize=8)
a.legend(fontsize=6.0,loc="lower right")
F.grid_axis(a); F.despine(a)
fig.tight_layout(w_pad=2.2,h_pad=2.6); F.panel_letters(fig,ax.ravel()); F.tag_axes(fig)
# (e) does the gap track how much studies differ in hit rate?
a=ax[0,2]
_d=DEC.merge(PAIR,left_on="organism",right_on="organism")
_g=_d.auc_between-_d.auc_within
a.scatter(_d.hit_rate_sd,_g,s=30,color=F.ORANGE,zorder=4,lw=0)
if len(_d)>2:
    r_=np.corrcoef(_d.hit_rate_sd,_g)[0,1]
    b_,c_=np.polyfit(_d.hit_rate_sd,_g,1)
    xx=np.linspace(_d.hit_rate_sd.min(),_d.hit_rate_sd.max(),20)
    a.plot(xx,b_*xx+c_,color="#999",lw=1.1,ls="--",zorder=3)
    a.text(.04,.93,f"$r$ = {r_:.2f} over {len(_d)} organisms",transform=a.transAxes,
           fontsize=6.4,color=F.ORANGE,fontweight="bold")
a.axhline(0,color="#444",lw=.9,ls=":",zorder=1)
a.set_xlabel("spread of hit rate across a study's papers")
a.set_ylabel("$\\mathrm{AUC}_B-\\mathrm{AUC}_W$")
a.set_title("The gap is wider where studies disagree\nmore about how often a compound hits",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (f) within-study AUC against the median per-study AUC
a=ax[1,2]
_m=DEC.merge(PAIR,on="organism")
a.plot([.45,.85],[.45,.85],color="#c8c8c8",lw=1.0,ls="--",zorder=1)
a.scatter(_m.median_paper,_m.auc_within,s=30,color=F.BLUE,zorder=4,lw=0)
if len(_m)>2:
    r2=np.corrcoef(_m.median_paper,_m.auc_within)[0,1]
    a.text(.04,.93,f"$r$ = {r2:.2f}",transform=a.transAxes,fontsize=6.4,
           color=F.BLUE,fontweight="bold")
a.set_xlabel("median per-study ROC-AUC")
a.set_ylabel("$\\mathrm{AUC}_W$")
a.set_xlim(.45,.85); a.set_ylim(.45,.85)
a.set_title("$\\mathrm{AUC}_W$ tracks what a model scores\ninside one paper",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

F.save(fig,os.path.join(OUT,"figure3")); print("figure3 done")

# ══════════════════ FIGURE 4 : C. neoformans case study ══════════════════
fig,ax=plt.subplots(3,3,figsize=(11.0,9.6)); ax=ax.ravel()
a=ax[0]
for i,(m,c,lab) in enumerate([("scaffold",F.VERM,"scaffold-\ndisjoint"),
                              ("document",F.ORANGE,"study-\ndisjoint")]):
    v=CN[CN["mode"]==m].auc
    a.scatter(np.full(len(v),i)+np.random.default_rng(i).normal(0,.05,len(v)),
              v,s=22,color=c,alpha=.85,lw=0,zorder=3)
    a.plot([i-.28,i+.28],[v.mean()]*2,color=c,lw=2.6,zorder=4)
    a.text(i,v.max()+.009,f"{v.mean():.3f}",ha="center",fontsize=8,
           fontweight="bold",color=c)
wp=float(CSUM.loc[GP,"within"])
a.scatter([2],[wp],s=70,marker="D",color=F.BLUE,zorder=5)
a.text(2,wp+.012,f"{wp:.3f}",ha="center",fontsize=8,fontweight="bold",color=F.BLUE)
a.set_xticks([0,1,2]); a.set_xticklabels(["scaffold-\ndisjoint","study-\ndisjoint",
    "within-\nstudy"],fontsize=6.6)
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_ylabel("ROC-AUC"); a.set_ylim(.48,.93)
a.set_title(f"$\\it{{C.\\ neoformans}}$: two protocols, and the\n"
            f"within-study component of the second",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

a=ax[1]
D=APP[APP["mode"]=="document"]
from sklearn.metrics import roc_auc_score
BANDS=[(0,.4),(.4,.6),(.6,.8),(.8,1.01)]
xs=[];ys=[];ns=[]
for lo,hi in BANDS:
    s_=D[(D.max_sim>=lo)&(D.max_sim<hi)]
    if len(s_)>40 and s_.y.nunique()>1:
        xs.append(f"{lo:.1f}–{min(hi,1.0):.1f}"); ys.append(roc_auc_score(s_.y,s_.p))
        ns.append(len(s_)/len(D))
b=a.bar(range(len(xs)),ys,.62,color=F.BLUE,zorder=3)
for i,(v,f_) in enumerate(zip(ys,ns)):
    a.text(i,v+.008,f"{v:.3f}",ha="center",fontsize=7,fontweight="bold",color=F.BLUE)
    a.text(i,.492,f"{f_:.0%} of\ntest set",ha="center",fontsize=5.6,color="white",
           fontweight="bold")
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(range(len(xs))); a.set_xticklabels(xs,fontsize=6.8)
a.set_xlabel("max Tanimoto to training set"); a.set_ylabel("ROC-AUC")
a.set_ylim(.48,.88)
a.set_title("Applicability domain: near chance below 0.4",loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

a=ax[2]
a.hist(PP.roc_auc,bins=24,color=F.PURPLE,alpha=.85,edgecolor="white",lw=.5,zorder=3)
a.axvline(.5,color="#444",lw=1.2,ls="--",zorder=4)
a.axvline(PP.roc_auc.median(),color=F.VERM,lw=1.5,zorder=5)
a.text(PP.roc_auc.median()+.015,a.get_ylim()[1]*.86,f"median\n{PP.roc_auc.median():.3f}",
       fontsize=6.6,color=F.VERM,fontweight="bold")
_pp=NUM["per_pub_ci"]
a.text(.03,.70,f"{_pp['frac_below_chance']:.0%} below 0.5, but only\n"
               f"{_pp['frac_below_chance_significant']:.0%} significantly so\n"
               f"(median interval {_pp['median_ci_width']:.2f} wide)",
       transform=a.transAxes,fontsize=6.2,color="#444",fontweight="bold")
a.set_xlabel("per-study ROC-AUC"); a.set_ylabel("held-out studies")
a.set_title(f"Spread over {len(PP)} evaluable held-out\nstudy-folds",loc="left",
            fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

a=ax[3]
for m,c,lab in [("document",F.ORANGE,"study-disjoint"),("scaffold",F.VERM,"scaffold-disjoint")]:
    d=APP[APP["mode"]==m]
    q=pd.qcut(d.p,10,duplicates="drop")
    dec=d.groupby(q,observed=True).agg(p=("p","mean"),y=("y","mean"))
    a.plot(dec.p,dec.y,"o-",color=c,ms=4,lw=1.3,label=lab,zorder=3)
a.plot([0,1],[0,1],color="#bbb",lw=1.0,ls="--",zorder=1)
a.set_xlabel("predicted probability"); a.set_ylabel("observed active fraction")
a.set_title("Calibration",loc="left",fontweight="bold",fontsize=8)
a.legend(fontsize=6,frameon=False,loc="upper left")
F.grid_axis(a); F.despine(a)

a=ax[4]
sub=[("exact values",D[~D.censored]),("censored only",D[D.censored])]
for i,(lab,s_) in enumerate(sub):
    au_=roc_auc_score(s_.y,s_.p)
    a.bar(i,au_,.5,color=[F.BLUE,"#bdbdbd"][i],zorder=3)
    a.text(i,au_+.008,f"{au_:.3f}",ha="center",fontsize=7.6,fontweight="bold",
           color=[F.BLUE,"#888"][i])
    a.text(i,.505,f"n={len(s_):,}\n{s_.y.mean():.0%} active",ha="center",
           fontsize=6,color="white",fontweight="bold")
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks([0,1]); a.set_xticklabels([s[0] for s in sub],fontsize=7)
a.set_ylim(.48,.90); a.set_ylabel("ROC-AUC")
a.set_title("Censoring splits the set into two\nvery different populations",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

a=ax[5]
g=CN.groupby("mode").pooled_auc.mean()-CN.groupby("mode").auc.mean()
_v=[g["scaffold"],g["document"]]
a.bar(range(2),_v,.55,color=[F.VERM,F.ORANGE],zorder=3)
a.set_ylim(min(_v)*1.45,0.004)
for i,v in enumerate(_v):
    a.text(i,v*1.10,f"{v:+.3f}",ha="center",va="top",
           fontsize=7.6,fontweight="bold",color=[F.VERM,F.ORANGE][i])
a.axhline(0,color="#444",lw=1.0,zorder=4)
a.set_xticks([0,1]); a.set_xticklabels(["scaffold-\ndisjoint","study-\ndisjoint"],fontsize=6.8)
a.set_ylabel("Δ ROC-AUC from a 103k-compound\ncross-organism pool")
a.set_title("Cross-organism pooling does not\nmeasurably help",loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)
fig.tight_layout(w_pad=2.0,h_pad=2.5); F.panel_letters(fig,ax); F.tag_axes(fig)
# (g) within-study AUC under both protocols, from the stored case-study folds
a=ax[6]
_w=T20.set_index("protocol")
for i,(k,c) in enumerate((("scaffold-disjoint",F.VERM),("study-disjoint",F.ORANGE))):
    m_=float(_w.loc[k,"AUC_W"]); sd=float(_w.loc[k,"AUC_W_sd"])
    a.bar(i,m_,.52,color=c,zorder=3)
    a.errorbar(i,m_,yerr=sd,color="#333",lw=1.1,capsize=3,zorder=4)
    a.text(i,m_+sd+.012,f"{m_:.3f}",ha="center",fontsize=7.4,fontweight="bold",color=c)
    a.text(i,.515,f"{int(_w.loc[k,'within_pairs_per_fold']):,}\npairs/fold",
           ha="center",fontsize=5.6,color="white",fontweight="bold")
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks([0,1]); a.set_xticklabels(["scaffold-\ndisjoint","study-\ndisjoint"],fontsize=6.8)
a.set_ylabel("$\\mathrm{AUC}_W$"); a.set_ylim(.48,.78)
a.set_title("Within-study ranking barely moves\nbetween protocols here",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (h) cross-study AUC by how far apart the two studies sit in active fraction
a=ax[7]
_p=T27.set_index(T27.columns[0])
bins=[i for i in _p.index if i!="within-study"]
vals=[float(_p.loc[b,"AUC"]) for b in bins]
errs=[float(_p.loc[b,"AUC_sd"]) for b in bins]
a.bar(range(len(bins)),vals,.62,yerr=errs,color=F.ORANGE,zorder=3,
      error_kw=dict(lw=1.0,capsize=2.5,ecolor="#333"))
for i,v in enumerate(vals):
    a.text(i,v+errs[i]+.013,f"{v:.3f}",ha="center",fontsize=6.6,fontweight="bold",color=F.ORANGE)
_wv=float(_p.loc["within-study","AUC"])
a.axhline(_wv,color=F.BLUE,lw=1.5,zorder=4)
a.text(len(bins)-.45,_wv+.012,f"within-study {_wv:.3f}",fontsize=6.0,color=F.BLUE,
       fontweight="bold",ha="right")
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(range(len(bins))); a.set_xticklabels(bins,fontsize=6.2)
a.set_xlabel("prevalence gap between the two studies")
a.set_ylabel("cross-study ROC-AUC"); a.set_ylim(.48,.97)
a.set_title("Cross-study pairs are easy when the two\nstudies differ in hit rate",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (i) the gap on compounds carrying one study against several
a=ax[8]
_m=T23.set_index("subset")
subs=[i for i in _m.index]
x=np.arange(len(subs)); wd=.37
for off,col,lab in ((-wd/2,F.ORANGE,"$\\mathrm{AUC}_B$"),(wd/2,F.BLUE,"$\\mathrm{AUC}_W$")):
    key="AUC_B" if "B" in lab else "AUC_W"
    v=[float(_m.loc[s_,key]) for s_ in subs]
    a.bar(x+off,v,wd,color=col,zorder=3,label=lab)
    for i,vv in enumerate(v):
        a.text(i+off,vv+.012,f"{vv:.3f}",ha="center",fontsize=5.9,fontweight="bold",color=col)
for i,s_ in enumerate(subs):
    g=float(_m.loc[s_,"gap"])
    a.text(i,.515,f"gap {g:+.3f}\n{int(_m.loc[s_,'compounds']):,} cpds/fold",ha="center",
           fontsize=5.5,color="#333",fontweight="bold")
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(x); a.set_xticklabels([s_.replace(" ","\n") for s_ in subs],fontsize=6.0)
a.set_ylabel("ROC-AUC"); a.set_ylim(.48,1.0)
a.legend(fontsize=6.0,frameon=False,loc="upper left")
a.set_title("The gap reverses on compounds that\nseveral studies report",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

F.save(fig,os.path.join(OUT,"figure4")); print("figure4 done")

# ══════════════════ FIGURE 5 : small corpora, and the practical rule ══════════
fig,ax=plt.subplots(2,3,figsize=(11.0,7.0)); ax=ax.ravel()
A=AU[AU.tag=="document-disjoint"].copy()
def dec3(df,col):
    """Exact pairwise decomposition, folds pooled by (rep, study).

    Every study a compound carries is used, not the alphabetically
    first. Using the first would be the superseded assignment this paper
    argues against, and it inflates AUC_W here by 0.057.
    """
    g=[{f"{r}|{d}" for d in str(D).split("|")} for r,D in zip(df.rep,df.docs)]
    r=decompose_pairwise(df.y.values,df[col].values,g)
    return r["pooled"],r["auc_between"],r["auc_within"]
p_,b_,w_=dec3(A,"p_target")
a=ax[0]
lab=["pooled","between-\nstudy","within-\nstudy"]
cau=[p_,b_,w_]; cne=[float(CSUM.loc[GP,"pooled"]),float(CSUM.loc[GP,"between"]),float(CSUM.loc[GP,"within"])]
x=np.arange(3); wd=.36
a.bar(x-wd/2,cne,wd,color=F.GREEN,zorder=3,label="$\\it{C.\\ neoformans}$  (557 papers)")
a.bar(x+wd/2,cau,wd,color=F.VERM,zorder=3,label="$\\it{C.\\ auris}$  (33 papers)")
for i,(v1,v2) in enumerate(zip(cne,cau)):
    a.text(i-wd/2,v1+.012,f"{v1:.3f}",ha="center",fontsize=6.6,fontweight="bold",color=F.GREEN)
    a.text(i+wd/2,v2+.012,f"{v2:.3f}",ha="center",fontsize=6.6,fontweight="bold",color=F.VERM)
a.axhline(.5,color="#444",lw=1.0,ls="--",zorder=4)
a.text(-0.42,.515,"chance",fontsize=6,color="#444",ha="left")
a.set_xticks(x); a.set_xticklabels(lab,fontsize=6.6); a.set_ylim(0,.95)
a.set_ylabel("ROC-AUC, study-disjoint")
a.set_title("The within-study term falls.\nThe cross-study term collapses",
            loc="left",fontweight="bold",fontsize=8)
a.legend(fontsize=5.8,frameon=False,loc="upper right")
F.grid_axis(a); F.despine(a)

a=ax[1]
per=[]
for rep,s_ in A.groupby("rep"):
    if s_.y.nunique()<2: continue
    gg=[set(str(D).split("|")) for D in s_.docs]
    rr=decompose_pairwise(s_.y.values,s_.p_target.values,gg)
    if rr: per.append((len({d for G in gg for d in G}),rr["auc_between"]))
per=pd.DataFrame(per,columns=["npapers","between"])
a.scatter(per.npapers,per["between"],s=42,color=F.VERM,zorder=4,lw=0,
          label="$\\it{C.\\ auris}$ splits")
a.axhline(.5,color="#444",lw=1.0,ls="--",zorder=2)
a.axhline(PAIR.auc_between.mean(),color=F.GREEN,lw=1.4,zorder=3)
a.text(per.npapers.max()*.99,PAIR.auc_between.mean()+.015,
       f"25-organism mean {PAIR.auc_between.mean():.2f}",fontsize=6,color=F.GREEN,ha="right")
a.set_xlabel("studies carried by the held-out compounds")
a.set_ylabel("cross-study ROC-AUC")
a.set_ylim(0,1.0)
a.set_xticks(sorted(per.npapers.unique()))
a.set_title("With ten papers held out, the\nbetween term is a coin flip",loc="left",
            fontweight="bold",fontsize=8)
a.legend(fontsize=6,frameon=False,loc="upper left")
F.grid_axis(a); F.despine(a)

a=ax[2]; a.axis("off")
a.text(0,1.0,"What to report",fontsize=9,fontweight="bold",va="top")
items=[("1","Split on a provenance unit, not only on scaffold.",
        "Study, not assay. Costs 0.085 AUC, 25/25 organisms."),
       ("2","Report $\\mathrm{AUC}_W$ and $f_B$ alongside the pooled value.",
        "Cross-study pairs carry 98.5% of the pooled value."),
       ("3","State the number of held-out groups.",
        "With few held out, the cross-group term can invert."),
       ("4","Report the applicability domain.",
        "Below Tanimoto 0.4, prediction was near chance here.")]
for i,(n,head,sub) in enumerate(items):
    y=.86-i*.225
    a.add_patch(Rectangle((0,y-.135),1.0,.185,facecolor="#f4f4f4",
        edgecolor="#dcdcdc",lw=.8,transform=a.transAxes,clip_on=False))
    a.text(.035,y+.005,n,fontsize=10,fontweight="bold",color=F.BLUE,transform=a.transAxes)
    a.text(.115,y+.012,head,fontsize=6.6,fontweight="bold",transform=a.transAxes)
    a.text(.115,y-.055,sub,fontsize=5.9,color="#555",transform=a.transAxes)
fig.tight_layout(w_pad=2.2,h_pad=3.0); F.panel_letters(fig,ax); F.tag_axes(fig)
# (d) how the spread of the cross-study term grows as fewer studies are held out
a=ax[3]
a.plot(T25.studies_held_out,T25.AUC_B_sd,marker="o",ms=5,lw=1.6,color=F.VERM,zorder=4)
for x_,y_ in zip(T25.studies_held_out,T25.AUC_B_sd):
    a.text(x_,y_+.010,f"{y_:.3f}",ha="center",fontsize=5.8,color=F.VERM,fontweight="bold")
a.set_xscale("log"); a.set_xticks(list(T25.studies_held_out))
a.set_xticklabels([str(int(v)) for v in T25.studies_held_out],fontsize=6.4)
a.set_xlabel("studies held out"); a.set_ylabel("sd of $\\mathrm{AUC}_B$ across draws")
a.set_ylim(0,.30)
a.set_title("Estimating the cross-study term from\nfew studies is unstable",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (e) how often such a draw lands below chance
a=ax[4]
a.bar(range(len(T25)),T25.below_chance*100,.62,color=F.PURPLE,zorder=3)
for i_,v in enumerate(T25.below_chance*100):
    a.text(i_,v+.25,f"{v:.1f}%",ha="center",fontsize=6.0,color=F.PURPLE,fontweight="bold")
a.set_xticks(range(len(T25)))
a.set_xticklabels([str(int(v)) for v in T25.studies_held_out],fontsize=6.4)
a.set_xlabel("studies held out"); a.set_ylabel("draws below chance (%)")
a.set_title("Below-chance draws appear only when\nfew studies are held out",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (f) what fraction of attempted draws can be scored at all
a=ax[5]
a.bar(range(len(T25)),T25.evaluable_fraction*100,.62,color=F.GREEN,zorder=3)
for i_,v in enumerate(T25.evaluable_fraction*100):
    a.text(i_,v+1.2,f"{v:.0f}%",ha="center",fontsize=6.0,color=F.GREEN,fontweight="bold")
a.set_xticks(range(len(T25)))
a.set_xticklabels([str(int(v)) for v in T25.studies_held_out],fontsize=6.4)
a.set_xlabel("studies held out"); a.set_ylabel("evaluable draws (%)")
a.set_ylim(0,112)
a.set_title("The rates above are conditional on a\ndraw being scorable at all",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

F.save(fig,os.path.join(OUT,"figure5")); print("figure5 done")

# ══════════ FIGURE 6 : does the metric change the answer you get? ════════════
fig,ax=plt.subplots(2,3,figsize=(11.0,7.2)); ax=ax.ravel()

# (a) split unit: scaffold vs assay vs study
a=ax[0]
order=["scaffold","assay","publication"]
cols=[F.VERM,F.GREEN,F.ORANGE]
v=[float(ASY.loc[u,"roc_auc"]) for u in order]
e=[float(ASY.loc[u,"sd"]) for u in order]
a.bar(np.arange(3),v,.6,yerr=e,color=cols,zorder=3,
      error_kw=dict(ecolor="#555",lw=1.0,capsize=3))
for i,(vv,u) in enumerate(zip(v,order)):
    a.text(i,vv+e[i]+.008,f"{vv:.3f}",ha="center",fontsize=7.4,fontweight="bold",color=cols[i])
    a.text(i,.045,f"{int(ASY.loc[u,'n_units'])} units",ha="center",fontsize=5.8,color="white")
a.set_xticks(np.arange(3))
a.set_xticklabels(["scaffold","assay","study"],fontsize=7)  # display; "publication" above is the stored value
a.set_ylabel("ROC-AUC, CN-MIC"); a.set_ylim(0,1.0)
a.set_title("Assay- and study-disjoint splitting give\nsimilar performance in CN-MIC",
            loc="left",fontweight="bold",fontsize=8)
a.annotate("",xy=(1,v[1]+.075),xytext=(0,v[0]+.075),
           arrowprops=dict(arrowstyle="<->",color="#555",lw=1.0))
a.text(.5,v[0]+.10,f"{v[0]-v[1]:+.3f}",ha="center",fontsize=6.4,color="#555",fontweight="bold")
a.text(2.0,v[2]+.16,f"assay → study\n{v[1]-v[2]:+.4f}",ha="center",fontsize=6.0,color="#555")
F.grid_axis(a); F.despine(a)

# (b) model ranking under the two metrics
a=ax[1]
m=MRK.sort_values("pooled",ascending=False).reset_index(drop=True)
y=np.arange(len(m))[::-1]
a.scatter(m.pooled,y,s=26,color=F.ORANGE,lw=0,zorder=4,label="pooled")
a.scatter(m.within_publication,y,s=26,color=F.BLUE,lw=0,zorder=4,label="within-study")
a.scatter(m.within_series,y,s=20,color=F.PURPLE,lw=0,zorder=4,marker="^",
          label="series proxy (study x scaffold)")
a.hlines(y,m.within_series,m.pooled,color="#dcdcdc",lw=1.3,zorder=2)
def mlab(t):
    fam=t.split("[")[0]; hp=t.split("[")[1][:-1]
    hp=(hp.replace("min_samples_leaf","leaf").replace("num_leaves","leaves")
          .replace("learning_rate","lr").replace("max_depth","depth")
          .replace("hidden_layer_sizes","h").replace("reg_lambda","L2")
          .replace("alpha","a").replace(" ",""))
    return f"{fam} {hp}"
a.set_yticks(y); a.set_yticklabels([mlab(t) for t in m.model],fontsize=5.0)
a.set_xlabel("ROC-AUC"); a.set_xlim(.52,.83)
mr=NUM["model_ranking"]
a.set_title(f"14 configurations, three metrics:\nSpearman {mr['spearman']:+.2f}, "
            f"largest shift {mr['max_rank_shift']} places",
            loc="left",fontweight="bold",fontsize=8)
a.legend(fontsize=5.6,loc="lower right")
F.grid_axis(a,"x"); F.despine(a)

# (c) per-study AUCs are individually uninformative
a=ax[2]
t=PPCI.sort_values("roc_auc").reset_index(drop=True)
xx=np.arange(len(t))
a.fill_between(xx,t.ci_low,t.ci_high,color="#d9d9d9",lw=0,zorder=2,
               label="95% bootstrap interval")
a.plot(xx,t.roc_auc,color=F.BLUE,lw=1.2,zorder=4,label="per-study AUC")
a.axhline(.5,color="#444",lw=1.0,ls="--",zorder=3)
pp=NUM["per_pub_ci"]
a.set_xlabel(f"held-out studies, ranked ({pp['n_evaluable']} evaluable)")
a.set_ylabel("ROC-AUC"); a.set_ylim(0,1.0)
a.set_title("Individual study AUCs are mostly\nindistinguishable from chance",
            loc="left",fontweight="bold",fontsize=8)
a.text(.03,.99,f"{pp['frac_below_chance']:.0%} below 0.5, but only "
                f"{pp['frac_below_chance_significant']:.0%} significantly so\n"
                f"median interval width {pp['median_ci_width']:.2f}",
       transform=a.transAxes,fontsize=6.0,color="#444",va="top")
a.legend(fontsize=5.8,loc="lower right")
F.grid_axis(a); F.despine(a)
fig.tight_layout(w_pad=2.2,h_pad=3.0); F.panel_letters(fig,ax); F.tag_axes(fig)
# (d) what a model keeps when the structural fingerprint is removed
a=ax[3]
_f=T21[T21.features.str.contains("nested")==False] if T21.features.dtype==object else T21
_f=_f.head(3)
x=np.arange(len(_f)); wd=.26
for k,(col,c,lab) in enumerate((("pooled","#777","pooled"),
                                ("AUC_B",F.ORANGE,"$\\mathrm{AUC}_B$"),
                                ("AUC_W",F.BLUE,"$\\mathrm{AUC}_W$"))):
    v=_f[col].values
    a.bar(x+(k-1)*wd,v,wd,color=c,zorder=3,label=lab)
    for i_,vv in enumerate(v):
        a.text(i_+(k-1)*wd,vv+(.020 if col=="pooled" else .008),f"{vv:.3f}",
               ha="center",fontsize=5.5,fontweight="bold",color=c)
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(x)
_SHORT={"ECFP4 (2,048 bits) + 11 descriptors":"ECFP4 +\n11 descriptors",
        "11 physicochemical descriptors":"11 physicochemical\ndescriptors",
        "molecular weight":"molecular\nweight"}
a.set_xticklabels([f"{_SHORT.get(r.features,r.features)}\n{int(r.n_features):,} "
                   f"feature{'' if r.n_features==1 else 's'}" for r in _f.itertuples()],
                  fontsize=5.8)
a.set_ylabel("ROC-AUC"); a.set_ylim(.48,.92)
a.legend(fontsize=5.8,frameon=False,ncol=3,loc="upper center",columnspacing=1.0,
         handlelength=1.1)
a.set_title("A model with no structural fingerprint\nkeeps most of the score",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (e) the same, as a share of the full model's discrimination above chance
a=ax[4]
x=np.arange(len(_f)); wd=.26
for k,(col,c,lab) in enumerate((("share_pooled_above_chance","#777","pooled"),
                                ("share_AUC_B_above_chance",F.ORANGE,"$\\mathrm{AUC}_B$"),
                                ("share_AUC_W_above_chance",F.BLUE,"$\\mathrm{AUC}_W$"))):
    v=_f[col].values*100
    a.bar(x+(k-1)*wd,v,wd,color=c,zorder=3,label=lab)
    for i_,vv in enumerate(v):
        a.text(i_+(k-1)*wd,vv+1.4,f"{vv:.0f}",ha="center",fontsize=5.5,
               fontweight="bold",color=c)
a.set_xticks(x)
a.set_xticklabels([_SHORT.get(r.features,r.features) for r in _f.itertuples()],
                  fontsize=5.8)
a.set_ylabel("% of the full model's discrimination\nabove chance"); a.set_ylim(0,122)
a.legend(fontsize=5.8,frameon=False,ncol=3,loc="upper center",columnspacing=1.0,
         handlelength=1.1)
a.set_title("Bulk properties recover more of the\ncross-study term than the within-study one",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (f) the estimands side by side on one benchmark
a=ax[5]
_e=[("pooled,\nscaffold-disjoint",float(REP[REP.organism.str.strip().ne("")].target_only_scaffold.mean()),F.VERM),
    ("pooled,\nstudy-disjoint",float(PAIR.pooled.mean()),F.ORANGE),
    ("$\\mathrm{AUC}_B$",float(PAIR.auc_between.mean()),"#999"),
    ("$\\mathrm{AUC}_W$",float(PAIR.auc_within.mean()),F.BLUE),
    ("study $\\times$ scaffold\nseries proxy",float(PSUM.loc[GS,"within"]),F.GREEN)]
v=[e[1] for e in _e]
a.bar(range(len(_e)),v,.62,color=[e[2] for e in _e],zorder=3)
for i_,vv in enumerate(v):
    a.text(i_,vv+.009,f"{vv:.3f}",ha="center",fontsize=6.4,fontweight="bold",
           color=_e[i_][2])
a.axhline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(range(len(_e))); a.set_xticklabels([e[0] for e in _e],fontsize=5.8)
a.set_ylabel("ROC-AUC"); a.set_ylim(.48,.97)
a.set_title("Five estimands on one benchmark, each\nanswering a different question",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

F.save(fig,os.path.join(OUT,"figure6")); print("figure6 done")

# ══════════ FIGURE 7 : a second database and a second modality ══════════════
BDB = pd.read_csv(os.path.join(R,"m10_bindingdb","results","bindingdb_summary.csv"),index_col=0)
BJ  = json.load(open(os.path.join(R,"m10_bindingdb","results","bindingdb.json")))
fig,ax=plt.subplots(2,3,figsize=(11.0,7.0)); ax=ax.ravel()

# (a) scaffold vs study, per target
a=ax[0]
a.plot([.55,.98],[.55,.98],color="#c8c8c8",lw=1.0,ls="--",zorder=1)
a.scatter(BDB["scaffold"],BDB["document"],s=34,color=F.GREEN,zorder=4,lw=0)
a.set_xlabel("scaffold-disjoint ROC-AUC"); a.set_ylabel("study-disjoint ROC-AUC")
a.set_xlim(.55,.98); a.set_ylim(.55,.98)
a.set_title(f"BindingDB, {BJ['n_targets']} protein targets:\ndrop {BJ['drop']:+.3f} in "
            f"{BJ['drop_wins']}/{BJ['n_targets']}",loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a); F.despine(a)

# (b) the two components, paired
a=ax[1]
d=BDB.sort_values("auc_within"); y=np.arange(len(d))
a.hlines(y,d.auc_within,d.auc_between,color="#cfcfcf",lw=1.5,zorder=2)
a.scatter(d.auc_within,y,s=20,color=F.BLUE,zorder=4,lw=0,label="$\\mathrm{AUC}_W$")
a.scatter(d.auc_between,y,s=20,color=F.ORANGE,zorder=4,lw=0,label="$\\mathrm{AUC}_B$")
a.axvline(.5,color="#444",lw=.9,ls=":",zorder=1)
a.set_yticks(y); a.set_yticklabels(d.index,fontsize=5.0)
a.set_xlabel("ROC-AUC"); a.set_xlim(.42,.95)
a.set_title(f"Gap {BJ['gap']:+.3f}, positive in "
            f"{BJ['gap_wins']}/{BJ['n_targets']}",loc="left",fontweight="bold",fontsize=8)
a.legend(fontsize=6.0,loc="lower right")
F.grid_axis(a,"x"); F.despine(a)

# (c) the two databases side by side
a=ax[2]
lab=["$f_B$","$\\mathrm{AUC}_B$","$\\mathrm{AUC}_W$","scaffold→pub.\ndrop"]
cheml=[float(PAIR.f_between.mean()),float(PAIR.auc_between.mean()),
       float(PAIR.auc_within.mean()),float(NUM["drop_mean"])]
bdb=[BJ["f_between"],BJ["auc_between"],BJ["auc_within"],BJ["drop"]]
x=np.arange(4); wd=.36
a.bar(x-wd/2,cheml,wd,color=F.BLUE,zorder=3,label="ChEMBL, 25 organisms\n(whole-cell growth)")
a.bar(x+wd/2,bdb,wd,color=F.GREEN,zorder=3,label="BindingDB, 20 targets\n(protein potency)")
for xi,(c,b) in enumerate(zip(cheml,bdb)):
    a.text(xi-wd/2,c+.012,f"{c:.3f}",ha="center",fontsize=5.8,fontweight="bold",color=F.BLUE)
    a.text(xi+wd/2,b+.012,f"{b:.3f}",ha="center",fontsize=5.8,fontweight="bold",color=F.GREEN)
a.set_xticks(x); a.set_xticklabels(lab,fontsize=6.4); a.set_ylim(0,1.12)
a.set_ylabel("value")
a.set_title("Two databases, two modalities.\nSame direction, smaller effect",loc="left",
            fontweight="bold",fontsize=8)
a.legend(fontsize=5.4,loc="upper center",ncol=1)
F.grid_axis(a); F.despine(a)
fig.tight_layout(w_pad=2.4,h_pad=3.2); F.panel_letters(fig,ax,dx=0.042,dy=0.030); F.tag_axes(fig)
# (d) both effects after thinning the panel to non-overlapping targets
a=ax[3]
x=np.arange(len(T28)); wd=.37
a.bar(x-wd/2,T28.mean_drop,wd,color=F.VERM,zorder=3,label="scaffold-to-study drop")
a.bar(x+wd/2,T28.mean_gap,wd,color=F.ORANGE,zorder=3,label="$\\mathrm{AUC}_B-\\mathrm{AUC}_W$")
for i_,(d_,g_) in enumerate(zip(T28.mean_drop,T28.mean_gap)):
    a.text(i_-wd/2,d_+.004,f"{d_:.3f}",ha="center",fontsize=5.6,fontweight="bold",color=F.VERM)
    a.text(i_+wd/2,g_+.004,f"{g_:.3f}",ha="center",fontsize=5.6,fontweight="bold",color=F.ORANGE)
a.axhline(0,color="#444",lw=.9,ls=":",zorder=1)
a.set_xticks(x)
def _ceil(v):
    try:
        return f"{float(v):.0%}"
    except (TypeError, ValueError):
        return "all 20"
a.set_xticklabels([f"{_ceil(r.max_pairwise_overlap)}\n{int(r.targets)} targets"
                   for r in T28.itertuples()],fontsize=5.8)
a.set_xlabel("ceiling on how much two targets may share")
a.set_ylabel("mean across the retained targets")
a.set_title("The drop strengthens on non-redundant\ntargets, the gap weakens",
            loc="left",fontweight="bold",fontsize=8)
a.set_ylim(0,.155)
a.legend(fontsize=5.8,frameon=False,loc="lower left",ncol=2,columnspacing=1.0,
         handlelength=1.1,bbox_to_anchor=(0,.02))
F.grid_axis(a); F.despine(a)

# (e) how much the twenty targets actually share
a=ax[4]
_t=list(BD.uniprot_target)
M_=np.zeros((len(_t),len(_t)))
_ix={t:k for k,t in enumerate(_t)}
for r in OV.itertuples():
    if r.uniprot_a in _ix and r.uniprot_b in _ix:
        M_[_ix[r.uniprot_a],_ix[r.uniprot_b]]=r.frac_of_smaller_set
        M_[_ix[r.uniprot_b],_ix[r.uniprot_a]]=r.frac_of_smaller_set
np.fill_diagonal(M_,np.nan)
im=a.imshow(M_,cmap="YlOrRd",vmin=0,vmax=1,aspect="equal")
a.set_xticks(range(len(_t))); a.set_yticks(range(len(_t)))
a.set_xticklabels(_t,fontsize=4.4,rotation=90)
a.set_yticklabels(_t,fontsize=4.4)
a.tick_params(length=0)
cb=plt.colorbar(im,ax=a,orientation="horizontal",fraction=.040,pad=.13,shrink=.80)
cb.set_label("share of the smaller compound set",fontsize=5.6,labelpad=1.5)
cb.ax.tick_params(labelsize=5.2,length=1.5,pad=1.0)
_n=int((OV.frac_of_smaller_set>=.10).sum())
a.set_title(f"The targets are not independent:\n{_n} pairs share a tenth or more",
            loc="left",fontweight="bold",fontsize=8)

# (f) resampling intervals for the BindingDB gap
a=ax[5]
_b=T29[T29.quantity.str.startswith("BindingDB")].reset_index(drop=True)
lab=["per target","components,\n5% ceiling","components,\n10% ceiling",
     "components,\n20% ceiling","equal-component\nmean (another statistic)"]
for i_,r in _b.iterrows():
    c=F.GREEN if i_==len(_b)-1 else F.BLUE
    a.plot([r.ci_low,r.ci_high],[i_,i_],color=c,lw=2.2,zorder=3,solid_capstyle="butt")
    a.scatter([r.estimate],[i_],s=42,color=c,zorder=4,lw=0)
    a.text(r.ci_high+.006,i_,f"{r.estimate:.3f}",fontsize=6.0,va="center",
           color=c,fontweight="bold")
a.axvline(0,color="#444",lw=1.0,ls="--",zorder=1)
a.set_yticks(range(len(_b))); a.set_yticklabels(lab[:len(_b)],fontsize=5.8)
a.set_ylim(-.6,len(_b)-.4); a.set_xlim(-.02,.28)
a.set_xlabel("$\\mathrm{AUC}_B-\\mathrm{AUC}_W$")
a.set_title("The gap clears zero under every\nresampling unit we tried",
            loc="left",fontweight="bold",fontsize=8)
F.grid_axis(a,which="x"); F.despine(a)

F.save(fig,os.path.join(OUT,"figure7")); print("figure7 done")
