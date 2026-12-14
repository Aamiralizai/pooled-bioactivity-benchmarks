#!/usr/bin/env python3
"""Figure 1 - study workflow schematic. Editable SVG (all text stays as <text>)."""
import os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import (apply_style, save, BLUE, VERM, GREEN, PURPLE, ORANGE, SKY,
                      INK, INK2, MUTED)

HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,"..")
FIG=os.path.join(ROOT,"figures_pub"); os.makedirs(FIG,exist_ok=True)
apply_style(7.2)

BG   = "#f4f5f7"
EDGE = "#d4d6db"

def box(ax,x,y,w,h,title,body=None,accent=BLUE,fill="#ffffff",ts=6.0,bs=5.0,lw=1.0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=0.018",
                                lw=lw,edgecolor=EDGE,facecolor=fill,zorder=3))
    ax.add_patch(FancyBboxPatch((x,y),0.0085,h,boxstyle="round,pad=0,rounding_size=0.004",
                                lw=0,facecolor=accent,zorder=4))
    ax.text(x+0.026,y+h-0.030,title,fontsize=ts,fontweight="bold",va="top",ha="left",
            color=INK,zorder=5)
    if body:
        ax.text(x+0.026,y+h-0.030-0.036,body,fontsize=bs,va="top",ha="left",
                color=INK2,zorder=5,linespacing=1.55)

def arrow(ax,x1,y1,x2,y2,color=MUTED,lw=1.0,style="-|>",rad=0.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=7,
                                 lw=lw,color=color,zorder=2,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1,shrinkB=1))

def band(ax,x,y,w,h,label):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=0.012",
                                lw=0,facecolor=BG,zorder=1))
    ax.text(x+0.012,y+h-0.013,label,fontsize=5.4,fontweight="bold",va="top",ha="left",
            color=MUTED,zorder=2)

def main():
    fig,ax=plt.subplots(figsize=(7.2,5.0))
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    for s in ax.spines.values(): s.set_visible(False)
    ax.grid(False)

    # ---------------- bands ----------------
    band(ax,0.005,0.780,0.99,0.205,"PUBLIC SOURCES")
    band(ax,0.005,0.545,0.99,0.215,"CURATION")
    band(ax,0.005,0.272,0.99,0.245,"ANALYSES")
    band(ax,0.005,0.015,0.99,0.235,"FINDINGS")

    # ---------------- sources ----------------
    box(ax,0.035,0.795,0.42,0.128,"ChEMBL · bioactivity",
        "445,470 activity records\n26 organisms · 8 clades · 3 kingdoms\n+156,806 human cytotoxicity records",
        accent=BLUE)
    box(ax,0.545,0.795,0.42,0.128,"NCBI GEO / SRA · transcriptomes",
        "48 C. auris Series screened\n20 with processed matrices\n243 samples retained",
        accent=VERM)

    # ---------------- curation ----------------
    steps=[("potency endpoints only","MIC · MIC50/80/90\nMFC · MBC · IC50"),
           ("units → µM","via RDKit MW\nconverter unit-tested"),
           ("structures standardised","largest fragment,\nneutralised, normalised"),
           ("consensus labels","median across sources;\nconflicting cpds dropped")]
    x=0.035
    for i,(t,b) in enumerate(steps):
        box(ax,x,0.572,0.212,0.130,t,b,accent=GREEN,ts=5.8,bs=4.9)
        if i<3: arrow(ax,x+0.212,0.637,x+0.232,0.637,color=MUTED,lw=0.9)
        x+=0.232
    arrow(ax,0.245,0.795,0.16,0.706,color=MUTED,lw=0.9)
    arrow(ax,0.755,0.795,0.86,0.706,color=MUTED,lw=0.9)

    # representation strip
    ax.text(0.5,0.550,"ECFP4 (2048 bit) + 11 physicochemical descriptors   ·   "
                      "Bemis–Murcko scaffolds for all splits",
            fontsize=5.6,ha="center",va="center",color=INK2,style="italic",zorder=5)

    # ---------------- analyses ----------------
    mods=[("M1  scarce-target transfer",
           "213 C. auris compounds\nvs 28k cross-species pool\nweight sweep 1×→400×",BLUE),
          ("M2  selectivity",
           "4,533 matched antifungal\n+ human cytotoxicity pairs\nactivity vs safety tasks",PURPLE),
          ("M3  compendium",
           "5,378 genes × 243 samples\n9 studies harmonised\nsimulation power analysis",VERM),
          ("M4/M5  generalisation",
           "26 organisms, 3 kingdoms\nsize-matched donor pools\ndistance = clade→kingdom",GREEN)]
    x=0.035
    for t,b,c in mods:
        box(ax,x,0.298,0.212,0.172,t,b,accent=c,ts=5.8,bs=4.9)
        arrow(ax,x+0.106,0.572,x+0.106,0.472,color=MUTED,lw=0.9)
        x+=0.232

    # controls callout
    ax.text(0.5,0.284,"controls: scaffold-disjoint test folds  ·  test scaffolds stripped from every pool  ·  "
                      "pools size-matched  ·  compound-disjoint replication",
            fontsize=5.3,ha="center",va="center",color=INK2,zorder=5)

    # ---------------- findings ----------------
    finds=[("Upweighting is decisive","pooling at 1× gives nothing;\nat 400× transfer is worth\n+0.11 ROC-AUC (p = 0.0007)",BLUE),
           ("Relatedness: a threshold","same clade +0.021 (p=0.001);\nbeyond the clade, distance\ncarries no information",GREEN),
           ("Bounded by headroom","weak baselines gain most\n(ρ = −0.31, split-half\nverified)",ORANGE),
           ("Labels are the constraint","213 cpds · 107 genomes with\nAST · 18% of samples link\nto their metadata",VERM)]
    x=0.035
    for t,b,c in finds:
        box(ax,x,0.038,0.212,0.168,t,b,accent=c,ts=5.8,bs=4.9,fill="#fbfbfc")
        arrow(ax,x+0.106,0.298,x+0.106,0.208,color=MUTED,lw=0.9)
        x+=0.232

    paths=save(fig,os.path.join(FIG,"figure1_workflow"))
    print("wrote:",*[os.path.basename(p) for p in paths])

if __name__=="__main__":
    main()
