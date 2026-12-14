#!/usr/bin/env python3
"""The journal's graphical abstract: 920 x 300 pixels, under 150 KB.

Journal of Cheminformatics asks for exactly that size, a 3.07:1 strip. The
three-panel version in make_graphical_abstract.py does not survive being
squashed into it, so this is a separate and much simpler design carrying
one idea. Almost all of a pooled benchmark score is comparisons between
studies, and those are the easy ones.

Two panels, not three, because a 300-pixel strip cannot hold more. Every
value is read from numbers.json, so it cannot drift from the manuscript.
The illustrated pairs are positive-negative only, because that is what
ROC-AUC counts, and markers are drawn with scatter rather than Circle so
the 3:1 aspect does not turn them into ellipses.

Four studies, not two. Two equal studies put exactly half the pairs across
a boundary, which would contradict the f_B = 0.985 bar beside it. Four
reaches 0.75 and leans the right way. No drawable number reaches 0.985,
which would take about 67 equal studies, so the caption says the schematic
understates it and gives the real count.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import figstyle as F                                       # noqa: E402

N = json.load(open(os.path.join(HERE, "numbers.json")))
E = N["exact"]["panel"]["publication (pair-level sharing)"]
AUC_W, AUC_B = E["auc_within"], E["auc_between"]
F_W, F_B = E["f_within"], E["f_between"]

# the real number of source studies, so the caption cannot drift either
N_STUDIES = sum(json.load(open(os.path.join(
    ROOT, "m9_crypto", "results", "doctype_within.json")))["doc_type_counts"].values())

WITHIN, CROSS = F.SKY, F.BLUE
ACT, INACT = F.VERM, "#c2cfda"
EDGE = "#d4dde6"
W_PX, H_PX, DPI = 920, 300, 200


def left(ax):
    """Four studies, with only the positive-negative pairs ROC-AUC counts."""
    ax.text(.015, .95, "A test set is many source studies",
            fontsize=7.4, fontweight="bold", color=F.INK, va="top")

    pos, neg = [], []
    for bi, bx in enumerate((.030, .128, .226, .324)):
        ax.add_patch(FancyBboxPatch(
            (bx, .32), .086, .38, boxstyle="round,pad=0,rounding_size=.010",
            fc="#fafcfd", ec="#dde5ec", lw=.7, zorder=1))
        ax.text(bx + .043, .742, "Study " + "ABCD"[bi], fontsize=5.2,
                color=F.INK2, ha="center", va="center")
        for r, yy in enumerate((.600, .410)):
            for cx in (bx + .027, bx + .059):
                (pos if r == 0 else neg).append((cx, yy, bi))

    for px, py, pb in pos:                      # only positive-negative pairs
        for nx, ny, nb in neg:
            same = pb == nb
            ax.plot([px, nx], [py, ny], color=WITHIN if same else CROSS,
                    lw=.9 if same else .40, alpha=.95 if same else .20,
                    zorder=3 if same else 2, solid_capstyle="round")
    for grp, col in ((pos, ACT), (neg, INACT)):
        ax.scatter([p[0] for p in grp], [p[1] for p in grp], s=36, c=col,
                   edgecolors="white", linewidths=.7, zorder=5)

    ax.scatter([.040], [.205], s=40, c=ACT, edgecolors="white", linewidths=.7)
    ax.text(.057, .205, "active", fontsize=5.3, va="center", color=F.INK2)
    ax.scatter([.132], [.205], s=40, c=INACT, edgecolors="white", linewidths=.7)
    ax.text(.149, .205, "inactive", fontsize=5.3, va="center", color=F.INK2)
    ax.plot([.240, .272], [.205, .205], color=WITHIN, lw=1.7)
    ax.text(.280, .205, "within-study pair", fontsize=5.3, va="center",
            color=F.INK2)
    ax.text(.015, .105, "Only positive\N{EN DASH}negative pairs are drawn. "
                        "That is what ROC-AUC counts.",
            fontsize=5.0, color=F.MUTED, va="center")
    ax.text(.015, .042, "Four studies are drawn. The panel has "
                        "{:,}, which is how $f_B$ reaches {:.3f}.".format(
                            N_STUDIES, F_B),
            fontsize=5.0, color=F.MUTED, va="center")


def right(ax):
    ax.text(.455, .95, "Almost every pair crosses two studies",
            fontsize=7.4, fontweight="bold", color=F.INK, va="top")
    ax.text(.455, .755, "AUC$_{pooled}$ = $f_W$ AUC$_W$ + $f_B$ AUC$_B$",
            fontsize=7.6, color=F.INK, va="center")

    x0, w, yb, hb = .455, .33, .49, .095
    ax.add_patch(Rectangle((x0, yb), w * F_W, hb, fc=WITHIN, ec="none", zorder=3))
    ax.add_patch(Rectangle((x0 + w * F_W, yb), w * F_B, hb, fc=CROSS,
                           ec="none", zorder=3))
    ax.add_patch(Rectangle((x0, yb), w, hb, fc="none", ec="#c3ced8", lw=.7,
                           zorder=4))
    ax.text(x0 + w * .55, yb + hb / 2, f"$f_B$ = {F_B:.3f}", fontsize=6.2,
            color="white", fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(x0, yb - .095, f"{F_B * 100:.1f}% of the compared pairs are",
            fontsize=5.9, color=CROSS, fontweight="bold", va="center")
    ax.text(x0, yb - .205, "between studies, not inside one",
            fontsize=5.9, color=CROSS, fontweight="bold", va="center")
    ax.text(x0, yb - .325, f"$f_W$ = {F_W:.3f} within", fontsize=5.5,
            color=WITHIN, fontweight="bold", va="center")

    base, top, lo, hi = .255, .700, .55, .85

    def y(v):
        return base + (v - lo) / (hi - lo) * (top - base)

    for v, c, lab in ((AUC_B, CROSS, "AUC$_B$\ncross-study"),
                      (AUC_W, WITHIN, "AUC$_W$\nwithin-study")):
        x = .828 if c is CROSS else .935
        ax.add_patch(Rectangle((x - .028, base), .056, y(v) - base, fc=c,
                               ec="none", zorder=3))
        ax.text(x, y(v) + .028, f"{v:.3f}", fontsize=6.2, ha="center",
                va="bottom", color=F.INK, fontweight="bold")
        ax.text(x, base - .045, lab, fontsize=5.0, ha="center", va="top",
                color=F.INK2, linespacing=1.25)
    ax.annotate("", xy=(.975, y(AUC_B)), xytext=(.975, y(AUC_W)),
                arrowprops=dict(arrowstyle="<->", color=F.INK, lw=.9,
                                shrinkA=0, shrinkB=0))
    ax.text(.984, (y(AUC_B) + y(AUC_W)) / 2, f"gap\n{AUC_B - AUC_W:.3f}",
            fontsize=5.4, color=F.INK, fontweight="bold", ha="left",
            va="center", linespacing=1.25)


def main():
    F.apply_style()
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([.425, .425], [.08, .93], color=EDGE, lw=.8)
    left(ax)
    right(ax)

    out = os.path.join(HERE, "figures", "graphical_abstract_920x300")
    fig.savefig(out + ".svg", facecolor="white", pad_inches=0,
                metadata={"Date": None})
    fig.savefig(out + ".png", dpi=DPI, facecolor="white", pad_inches=0,
                metadata={"Date": None})
    plt.close(fig)

    from PIL import Image
    im = Image.open(out + ".png").convert("RGB")
    if im.size != (W_PX, H_PX):
        im = im.resize((W_PX, H_PX), Image.LANCZOS)
    # the journal caps the file at 150 KB; a flat-colour strip palettises
    # well below that with no visible loss
    im.quantize(colors=128, method=Image.MEDIANCUT).save(out + ".png",
                                                         optimize=True)
    kb = os.path.getsize(out + ".png") / 1024
    print(f"  graphical_abstract_920x300.png   {W_PX}x{H_PX} px   {kb:6.1f} KB"
          f"   {'OK' if kb <= 150 else 'OVER 150 KB'}")
    print(f"  graphical_abstract_920x300.svg   "
          f"{os.path.getsize(out + '.svg') / 1024:6.1f} KB")


if __name__ == "__main__":
    main()
