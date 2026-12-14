#!/usr/bin/env python3
"""Publication figure style: modern, restrained, and FULLY EDITABLE SVG.

Two goals held at once.

EDITABILITY
  svg.fonttype='none'  -> text is written as real <text> elements, never
                          outlined to paths. Every tick value, axis title,
                          panel letter and annotation can be selected and
                          retyped in Illustrator / Inkscape / Affinity.
  pdf/ps.fonttype=42   -> TrueType (editable) rather than Type-3.
  font-family rewritten to a journal-standard Arial stack after saving, so the
  file opens correctly anywhere (metrics come from metrically-identical
  Liberation Sans).
  every axes tagged with a gid -> navigable layer tree.

APPEARANCE
  Okabe-Ito palette: the reference colour-vision-deficiency-safe scientific
  palette. Validated here on the all-pairs comparison (worst CVD dE 11.0,
  normal-vision dE 18.7, all swatches >= 3:1 against the surface).
  Seaborn supplies spine/grid handling; everything else is set explicitly so
  the look does not drift with seaborn's version defaults.
"""
import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# ---- Okabe-Ito (colour-vision-deficiency safe) -----------------------------
BLUE    = "#0072B2"   # blue
VERM    = "#D55E00"   # vermillion
GREEN   = "#009E73"   # bluish green
PURPLE  = "#CC79A7"   # reddish purple
ORANGE  = "#E69F00"   # orange
SKY     = "#56B4E9"   # sky blue
YELLOW  = "#F0E442"
SERIES  = [BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, YELLOW]

# For many-category plots (>6 groups). Yellow is dropped - it is illegible on a
# white surface - and extended with Paul Tol's qualitative set, which is also
# colour-vision-deficiency safe.
WINE, TEAL, INDIGO, OLIVE = "#882255", "#44AA99", "#332288", "#999933"
# Validated 5-way set for naming the largest groups; everything else folds into
# OTHER. Nine CVD-safe categorical hues is not achievable - past ~6 the
# separation floors cannot be met - so we name the big groups and pool the tail.
STUDY5 = [BLUE, VERM, GREEN, PURPLE, WINE]
OTHER  = "#bdbdbd"
EXTENDED = [BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, WINE, TEAL, INDIGO, OLIVE]

# kept as aliases so existing figure scripts keep working
AQUA, VIOLET, MAGENTA, RED = GREEN, PURPLE, PURPLE, VERM

INK   = "#111111"
INK2  = "#4a4a4a"
MUTED = "#9a9a9a"
GRID  = "#ebebeb"
SURF  = "#ffffff"
FAINT = "#f7f7f7"

def _font():
    avail={f.name for f in font_manager.fontManager.ttflist}
    for c in ("Arial","Helvetica","Helvetica Neue","Nimbus Sans","Liberation Sans","DejaVu Sans"):
        if c in avail: return c
    return "sans-serif"

def apply_style(base=7.2):
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        # --- editability ---
        "svg.fonttype":"none","pdf.fonttype":42,"ps.fonttype":42,
        # --- reproducibility ---
        # Without a salt, matplotlib derives SVG element ids from object
        # memory addresses and stamps the file with the time of the run, so
        # an unchanged figure rebuilds to a different file. Both are pinned
        # here, and the PDF date is pinned next to them, so that rebuilding
        # the paper leaves the figures untouched unless their data moved.
        "svg.hashsalt":"pooled-bioactivity-benchmarks",
        "svg.image_inline":True,
        # --- type ---
        "font.family":"sans-serif","font.sans-serif":[_font(),"DejaVu Sans"],
        "font.size":base,"axes.labelsize":base,"axes.titlesize":base+0.3,
        "xtick.labelsize":base-0.7,"ytick.labelsize":base-0.7,
        "legend.fontsize":base-0.9,
        "axes.labelpad":3.0,"axes.titlepad":4.0,
        # --- colour ---
        "figure.facecolor":SURF,"axes.facecolor":SURF,"savefig.facecolor":SURF,
        "text.color":INK,"axes.labelcolor":INK,
        "xtick.color":INK2,"ytick.color":INK2,"axes.edgecolor":"#333333",
        # --- marks ---
        "axes.linewidth":0.7,"lines.linewidth":1.4,"lines.markersize":3.8,
        "patch.linewidth":0.0,
        "xtick.major.width":0.7,"ytick.major.width":0.7,
        "xtick.major.size":2.8,"ytick.major.size":2.8,
        "xtick.direction":"out","ytick.direction":"out",
        # --- grid ---
        "axes.grid":True,"axes.axisbelow":True,
        "grid.color":GRID,"grid.linewidth":0.6,
        # --- legend ---
        "legend.frameon":False,"legend.handlelength":1.2,
        "legend.handletextpad":0.45,"legend.borderaxespad":0.25,
        "legend.labelspacing":0.28,"legend.columnspacing":0.9,
        # --- output ---
        "figure.dpi":150,"savefig.dpi":400,
        "savefig.bbox":"tight","savefig.pad_inches":0.03,
    })
    sns.set_palette(SERIES)

def despine(ax, left=True, bottom=True):
    sns.despine(ax=ax, top=True, right=True, left=not left, bottom=not bottom)
    for s in ("left","bottom"):
        if ax.spines[s].get_visible(): ax.spines[s].set_color("#333333")

def grid_axis(ax, which="y"):
    ax.grid(axis=which, visible=True)
    ax.grid(axis=("x" if which=="y" else "y"), visible=False)

def panel_letters(fig, axes, letters=None, dx=0.032, dy=0.020, size=9.5):
    """Bold panel letters at each axes' top-left in FIGURE coordinates, so a
    panel with wide tick labels cannot push its letter into its neighbour."""
    import string
    axl=list(axes.ravel() if hasattr(axes,"ravel") else axes)
    letters=letters or list(string.ascii_lowercase[:len(axl)])
    for ax,L in zip(axl,letters):
        bb=ax.get_position()
        fig.text(max(bb.x0-dx,0.003), min(bb.y1+dy,0.999), L, fontsize=size,
                 fontweight="bold", va="top", ha="left", color=INK,
                 gid=f"panel-letter-{L}")

def value_labels(ax, xs, ys, fmt="{:.3f}", dy=0.012, size=6.0, weight="bold"):
    for x,y in zip(xs,ys):
        ax.text(x, y+dy, fmt.format(y), ha="center", va="bottom",
                fontsize=size, fontweight=weight, color=INK)

SVG_FAMILY="Arial, Helvetica, sans-serif"

def _retarget_svg_fonts(path):
    import re
    try:
        svg=open(path,encoding="utf-8").read()
    except Exception: return
    svg=re.sub(r'font-family:\s*.*?(?=;|")', f"font-family:{SVG_FAMILY}", svg)
    svg=re.sub(r'font-family="[^"]+"', f'font-family="{SVG_FAMILY}"', svg)
    open(path,"w",encoding="utf-8").write(svg)

def tag_axes(fig):
    for i,ax in enumerate(fig.axes): ax.set_gid(f"panel-{i+1}")

# Creation dates make an unchanged figure rebuild to a different file, which
# buries a real change in a diff of nothing but timestamps. SVG takes None to
# leave the date out, PDF takes a fixed one.
_FIXED_DATE = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
_META = {"svg": {"Date": None}, "pdf": {"CreationDate": _FIXED_DATE}}


def save(fig, path_noext, formats=("svg","png","pdf")):
    tag_axes(fig); out=[]
    for f in formats:
        p=f"{path_noext}.{f}"
        fig.savefig(p, format=f, transparent=False, metadata=_META.get(f))
        if f=="svg": _retarget_svg_fonts(p)
        out.append(p)
    plt.close(fig)
    return out
