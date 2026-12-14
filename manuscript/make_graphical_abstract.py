#!/usr/bin/env python3
"""The graphical abstract, built from numbers.json so it cannot drift.

Three panels, left to right, which is the argument in order. What a pooled
test set is made of, the identity that splits it, and what the two halves
are worth. A strip underneath carries the evidence that the effect is not
one corpus.

Every value is read from numbers.json rather than typed, so the figure
cannot come to disagree with the manuscript. Note that the strict figure
is the panel-wide rerun, not the CN-MIC one, since the 0.187 the abstract
quotes is the 25-organism number.

Text is emitted as real SVG <text>, so the whole thing stays editable in
Illustrator or Inkscape, and the palette is the paper's own Okabe-Ito set.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import figstyle as F                                       # noqa: E402

N = json.load(open(os.path.join(HERE, "numbers.json")))
E = N["exact"]["panel"]["publication (pair-level sharing)"]
B = N["bindingdb"]
S = N["strict_panel"]["single-publication compounds only"]

POOLED, AUC_W, AUC_B = E["pooled"], E["auc_within"], E["auc_between"]
F_W, F_B = E["f_within"], E["f_between"]
SCAF, DOC, DROP = N["scaf_mean"], N["doc_mean"], N["drop_mean"]
GAP = AUC_B - AUC_W
GAP_STRICT = S["auc_between"] - S["auc_within"]

WITHIN, CROSS = F.SKY, F.BLUE          # the two pair classes, everywhere
ACT, INACT = F.VERM, "#cbd5de"         # active and inactive compounds
EDGE = "#d4dde6"


def card(ax, x, y, w, h, fc="#ffffff", ec=EDGE, lw=0.8, r=0.02, z=0):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=z, mutation_aspect=1.0))


def sub_label(ax, x, y, base, sub, size=5.9, color=None, weight=None,
              ha="center", va="top", gap=0.019):
    """"AUC" plus a small "B", as two plain strings.

    Matplotlib renders mathtext one glyph at a time, so $AUC_B$ arrives in
    the SVG as four separately positioned characters. That is fine for the
    equation, which nobody retypes, but the short labels are exactly what
    gets edited by hand, so they are drawn as ordinary text instead.
    """
    color = color or F.INK2
    t = ax.text(x - gap, y, base, fontsize=size, color=color, ha="right"
                if ha == "center" else ha, va=va, fontweight=weight)
    ax.text(x - gap + .0015, y - .013, sub, fontsize=size * 0.72, color=color,
            ha="left", va=va, fontweight=weight)
    return t


def head(ax, x, y, title, sub):
    ax.text(x, y, title, ha="left", va="center", fontsize=8.0,
            color=F.INK, fontweight="bold")
    ax.text(x, y - .085, sub, ha="left", va="top", fontsize=6.0,
            color=F.INK2, linespacing=1.5)


# --------------------------------------------------------------- panel one
def panel_structure(ax):
    """Studies as groups, with the two kinds of pair drawn between them."""
    card(ax, .02, .02, .96, .96)
    head(ax, .06, .925, "A test set is many source studies",
         "Compounds from one source study may share\nexperimental conditions and chemical context.")

    rng = np.random.default_rng(11)
    boxes = [(.075, .50, .25, .22), (.395, .50, .25, .22), (.715, .50, .22, .22),
             (.075, .19, .25, .22), (.395, .19, .25, .22)]
    names = ["Study A", "Study B", "Study C",
             "Study D", "Study E"]
    groups = []
    for (bx, by, bw, bh), nm in zip(boxes, names):
        card(ax, bx, by, bw, bh, fc="#fafcfd", ec="#dde5ec", lw=.7, r=.015)
        ax.text(bx + .012, by + bh - .026, nm, fontsize=5.2, color=F.INK2,
                ha="left", va="center")
        cols, rows = 4, 2
        gx = np.linspace(bx + .038, bx + bw - .038, cols)
        gy = np.linspace(by + .048, by + bh - .072, rows)
        # the top row is active, the bottom inactive, so the drawn pairs
        # below are the positive-negative ones the metric actually counts
        pts = [(a, b, r == 0) for r, b in enumerate(gy[::-1]) for a in gx]
        for a, b, on in pts:
            ax.add_patch(Circle((a, b), .0155, fc=ACT if on else INACT,
                                ec="white", lw=.55, zorder=5))
        groups.append(pts)

    # ROC-AUC counts positive-negative pairs only. Inside a study every such
    # pair is a within pair, so all of them are drawn.
    for pts in groups:
        for px, py, pon in pts:
            if not pon:
                continue
            for nx, ny, non in pts:
                if non:
                    continue
                ax.plot([px, nx], [py, ny], color=WITHIN, lw=.55, alpha=.95,
                        zorder=3)
    # Every cross-study pair is drawn too, not a sample of them. Sampling
    # was the earlier mistake here: it put 80 within lines against about 60
    # cross ones, under a card saying far more pairs cross than stay inside.
    # With five studies of four and four the true ratio is 320 to 80, and
    # the only way the picture can carry that is to draw all of it.
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            for a in (q for q in groups[i] if q[2]):
                for b in (q for q in groups[j] if not q[2]):
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=CROSS, lw=.25,
                            alpha=.13, zorder=2)
            for a in (q for q in groups[j] if q[2]):
                for b in (q for q in groups[i] if not q[2]):
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=CROSS, lw=.25,
                            alpha=.13, zorder=2)

    ax.add_patch(Circle((.090, .133), .0155, fc=ACT, ec="white", lw=.55))
    ax.text(.113, .133, "active", fontsize=5.5, va="center", color=F.INK2)
    ax.add_patch(Circle((.218, .133), .0155, fc=INACT, ec="white", lw=.55))
    ax.text(.241, .133, "inactive", fontsize=5.5, va="center", color=F.INK2)
    ax.plot([.075, .103], [.072, .072], color=WITHIN, lw=1.5)
    ax.text(.113, .072, "within-study pair", fontsize=5.5, va="center",
            color=F.INK2)
    ax.plot([.470, .498], [.072, .072], color=CROSS, lw=1.5)
    ax.text(.508, .072, "cross-study pair", fontsize=5.5, va="center",
            color=F.INK2)
    card(ax, .700, .185, .235, .225, fc="#eaf3fa", ec="#cfe0ee", lw=.7, r=.015)
    ax.text(.8175, .315, "Far more pairs\ncross than stay\ninside.", fontsize=6.0,
            va="center", ha="center", color=CROSS, fontweight="bold",
            linespacing=1.5)
    ax.text(.8175, .228, "Five studies here,\n8,769 in the panel.",
            fontsize=5.1, va="center", ha="center", color=F.MUTED,
            linespacing=1.4)


# --------------------------------------------------------------- panel two
def panel_identity(ax):
    """The identity, and the weight it puts on each class of pair."""
    card(ax, .02, .02, .96, .96)
    head(ax, .06, .925, "The metric splits exactly",
         "ROC-AUC counts positive-negative pairs. Every\npair shares a study, or it does not.")

    card(ax, .06, .600, .88, .148, fc="#f5f9fc", ec="#dde5ec", lw=.7, r=.018)
    ax.text(.50, .697, "AUC$_{pooled}$ = $f_W$ AUC$_W$ + $f_B$ AUC$_B$",
            ha="center", va="center", fontsize=9.6, color=F.INK)
    ax.text(.50, .632, "an identity, with no modelling assumption",
            ha="center", va="center", fontsize=5.6, color=F.MUTED, style="italic")

    ax.text(.06, .530, "Share of the pairs the score is built from",
            fontsize=6.2, color=F.INK, ha="left", va="center")

    x0, w, yb, hb = .06, .88, .380, .095
    ax.add_patch(Rectangle((x0, yb), w * F_W, hb, fc=WITHIN, ec="none", zorder=3))
    ax.add_patch(Rectangle((x0 + w * F_W, yb), w * F_B, hb, fc=CROSS, ec="none",
                           zorder=3))
    ax.add_patch(Rectangle((x0, yb), w, hb, fc="none", ec="#c3ced8", lw=.7,
                           zorder=4))
    ax.text(x0 + w * .55, yb + hb / 2, f"$f_B$ = {F_B:.3f}", fontsize=7.4,
            color="white", fontweight="bold", ha="center", va="center", zorder=5)

    # the within sliver is too narrow to label in place, so lead down to it
    ax.plot([x0 + w * F_W / 2, x0 + .055], [yb, yb - .075], color=WITHIN, lw=.8)
    ax.text(x0 + .055, yb - .105, f"$f_W$ = {F_W:.3f}", fontsize=6.8,
            color=WITHIN, fontweight="bold", ha="center", va="top")

    card(ax, .25, .085, .69, .155, fc="#eaf3fa", ec="#cfe0ee", lw=.7, r=.018)
    ax.text(.595, .162, f"{F_B * 100:.1f}% of the weight is\n"
                       "comparisons between studies",
            fontsize=6.8, color=CROSS, ha="center", va="center",
            fontweight="bold", linespacing=1.45)


# ------------------------------------------------------------- panel three
def panel_values(ax):
    """What each half is worth, and why pooled tracks the wrong one."""
    card(ax, .02, .02, .96, .96)
    head(ax, .06, .925, "A pooled score is mostly the cross-study half",
         f"Holding out whole studies rather than\nscaffolds costs {DROP:.3f} AUC, in 25 of 25 organisms.")

    lo, hi = .50, .95
    base, top = .255, .685

    def ypos(v):
        return base + (v - lo) / (hi - lo) * (top - base)

    for v in (.5, .6, .7, .8, .9):
        ax.plot([.215, .935], [ypos(v)] * 2, color=F.GRID, lw=.6, zorder=0)
        ax.text(.203, ypos(v), f"{v:.1f}", fontsize=5.4, color=F.MUTED,
                ha="right", va="center")
    ax.text(.105, (base + top) / 2, "ROC-AUC", fontsize=6.0, color=F.INK2,
            rotation=90, ha="center", va="center")

    bars = [(.255, SCAF, "#b9c7d4", "scaffold", None),
            (.400, POOLED, CROSS, "study", None),
            (.625, AUC_B, CROSS, "AUC", "B"),
            (.770, AUC_W, WITHIN, "AUC", "W")]
    for x, v, c, lab, sub in bars:
        ax.add_patch(Rectangle((x - .050, base), .100, ypos(v) - base,
                               fc=c, ec="none", zorder=3))
        ax.text(x, ypos(v) + .020, f"{v:.3f}", fontsize=6.4, ha="center",
                va="bottom", color=F.INK, fontweight="bold")
        if sub:
            sub_label(ax, x + .014, base - .026, lab, sub)
        else:
            ax.text(x, base - .026, lab, fontsize=5.9, ha="center", va="top",
                    color=F.INK2)

    ax.plot([.195, .460], [.185, .185], color="#dde5ec", lw=1.0)
    ax.plot([.565, .830], [.185, .185], color="#dde5ec", lw=1.0)
    ax.text(.3275, .150, "split protocol", fontsize=5.6, ha="center",
            va="center", color=F.MUTED, style="italic")
    ax.text(.6975, .150, "decomposed", fontsize=5.6, ha="center",
            va="center", color=F.MUTED, style="italic")

    # the drop sits left of the bars, where it cannot land on a value label
    ax.annotate("", xy=(.178, ypos(SCAF)), xytext=(.178, ypos(POOLED)),
                arrowprops=dict(arrowstyle="<->", color=F.VERM, lw=1.0,
                                shrinkA=0, shrinkB=0))
    ax.plot([.178, .255], [ypos(SCAF)] * 2, color=F.VERM, lw=.5, alpha=.5)
    ax.plot([.178, .400], [ypos(POOLED)] * 2, color=F.VERM, lw=.5, alpha=.5)
    ax.text(.168, (ypos(SCAF) + ypos(POOLED)) / 2, f"-{DROP:.3f}", fontsize=6.2,
            color=F.VERM, fontweight="bold", ha="right", va="center")

    ax.plot([.565, .830], [ypos(POOLED)] * 2, color=CROSS, lw=.7, ls=(0, (3, 2)),
            zorder=2)
    ax.annotate("", xy=(.855, ypos(AUC_B)), xytext=(.855, ypos(AUC_W)),
                arrowprops=dict(arrowstyle="<->", color=F.INK, lw=1.0,
                                shrinkA=0, shrinkB=0))
    ax.text(.872, (ypos(AUC_B) + ypos(AUC_W)) / 2, f"gap\n{GAP:.3f}",
            fontsize=6.2, color=F.INK, fontweight="bold", ha="left",
            va="center", linespacing=1.3)

    ax.text(.50, .075, "The pooled value tracks cross-study ranking,\n"
                       "which is the easier and less local task.",
            fontsize=6.3, color=F.INK, ha="center", va="center",
            fontweight="bold", linespacing=1.45)


# ------------------------------------------------------------------- strip
def evidence(ax):
    card(ax, .004, .05, .992, .90, fc="#f4f7fa", ec=EDGE, lw=.8, r=.11)
    items = [("ChEMBL, 25 pathogens", f"gap {GAP:.3f}, positive in 25 of 25"),
             ("Zero-bridge strict split",
              f"gap widens to {GAP_STRICT:.3f}, 25 of 25"),
             ("BindingDB, 20 protein targets",
              f"gap {B['gap']:.3f}, positive in {B['gap_wins']} of {B['n_targets']}"),
             ("CN-MIC benchmark released",
              f"{N['cn']['compounds']:,} compounds, {N['cn']['documents']} studies")]
    for i, (a, b) in enumerate(items):
        x = .040 + i * .243
        ax.add_patch(Rectangle((x - .014, .28), .0045, .44, fc=CROSS, ec="none"))
        ax.text(x, .615, a, fontsize=6.3, color=F.INK, ha="left", va="center",
                fontweight="bold")
        ax.text(x, .385, b, fontsize=6.0, color=F.INK2, ha="left", va="center")


def main():
    F.apply_style()
    fig = plt.figure(figsize=(7.4, 3.9))
    fig.patch.set_facecolor("white")

    fig.text(.012, .958, "Pooled bioactivity benchmarks overstate "
                         "within-study discrimination",
             fontsize=10.2, fontweight="bold", color=F.INK, ha="left",
             va="center")

    spans = [(.012, .322), (.342, .300), (.650, .338)]
    for (x, w), fn in zip(spans, (panel_structure, panel_identity, panel_values)):
        ax = fig.add_axes([x, .215, w, .695])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        fn(ax)

    ax = fig.add_axes([.012, .020, .976, .170])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    evidence(ax)

    out = os.path.join(HERE, "figures", "graphical_abstract")
    for p in F.save(fig, out, formats=("svg", "pdf", "png")):
        print(f"  {os.path.basename(p):34s} {os.path.getsize(p) / 1024:7.0f} KB")


if __name__ == "__main__":
    main()
