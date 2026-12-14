#!/usr/bin/env python3
"""Supplementary figures S1-S4, built from the same result files as the tables."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import figstyle as fs

OUT = os.path.join(HERE, "supplementary", "figures")
os.makedirs(OUT, exist_ok=True)
R = lambda *p: os.path.join(ROOT, *p)
fs.apply_style()

def ital(o):
    p = o.split()
    return f"{p[0][0]}. {' '.join(p[1:])}" if len(p) > 1 else o

# =========================================================== S1 decomposition
dec = pd.read_csv(R("m9_crypto", "results", "pairwise_panel_per_organism.csv"))
dec = dec.rename(columns={"dataset": "organism"}).sort_values("pooled")
fig, ax = plt.subplots(figsize=(6.8, 6.2))
y = np.arange(len(dec)); h = 0.26
ax.barh(y + h, dec.pooled, h, color=fs.BLUE, label="pooled")
ax.barh(y,     dec.auc_between, h, color=fs.ORANGE, label="$\\mathrm{AUC}_B$ cross-study")
ax.barh(y - h, dec.auc_within, h, color=fs.VERM, label="$\\mathrm{AUC}_W$ within-study")
ax.axvline(0.5, color=fs.MUTED, lw=0.8, ls="--", zorder=0)
ax.set_yticks(y); ax.set_yticklabels([ital(o) for o in dec.organism], style="italic", fontsize=6.2)
ax.set_xlabel("ROC-AUC, study-disjoint, exact pairwise decomposition")
ax.set_xlim(0.45, 0.95)
ax.legend(loc="lower right", fontsize=6.4)
fs.grid_axis(ax, "x"); fs.despine(ax)
ax.text(0.503, len(dec) - 0.2, "chance", fontsize=5.8, color=fs.MUTED, ha="left")
for yy, fb in zip(y, dec.f_between):
    ax.text(0.952, yy, f"$f_B$ {fb:.3f}", fontsize=4.8, color=fs.INK2, va="center", ha="left")
fig.tight_layout()
print(fs.save(fig, os.path.join(OUT, "figureS1")))

# ============================================================= S2 size ladder
sc = pd.read_csv(R("m7_external", "results", "scale_summary.csv"))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
hosts = list(dict.fromkeys(sc.host))
for ax, host in zip(axes, hosts):
    d = sc[sc.host == host].sort_values("ndoc_target")
    ax.plot(d.ndoc_target, d.auc_scaffold if "auc_scaffold" in d else d.target_only_scaffold,
            "o-", color=fs.BLUE, label="scaffold")
    ax.plot(d.ndoc_target, d.target_only_document, "s-", color=fs.VERM, label="study")
    ax.axhline(0.5, color=fs.MUTED, lw=0.8, ls="--", zorder=0)
    ax.set_title(ital(host), style="italic", fontsize=7.2)
    ax.set_xlabel("studies sampled"); ax.set_ylim(0.45, 1.0)
    ax.set_xscale("log"); ax.set_xticks([33, 80, 150, 300])
    ax.set_xticklabels(["33", "80", "150", "300"])
    ax.minorticks_off()
    fs.grid_axis(ax, "y"); fs.despine(ax)
axes[0].set_ylabel("ROC-AUC")
axes[0].legend(loc="lower right", fontsize=6.2)
r = np.corrcoef(np.log10(sc.ndoc_target), sc["drop"])[0, 1]
axes[2].text(0.97, 0.03, f"drop vs. log$_{{10}}$(studies)\nr = {r:.2f}, p = 0.36",
             transform=axes[2].transAxes, ha="right", va="bottom",
             fontsize=6.0, color=fs.INK2)
fig.tight_layout()
fs.panel_letters(fig, axes, dx=0.046, dy=0.062)
print(fs.save(fig, os.path.join(OUT, "figureS2")))

# ====================================================== S3 CN corpus structure
cm = pd.read_parquet(R("m9_crypto", "data", "cn_mic.parquet"))
pp = pd.read_csv(R("m9_crypto", "results", "cn_per_paper_ci.csv"))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))

ax = axes[0]
v = cm.n_documents.value_counts().sort_index()
v = pd.concat([v[v.index <= 4], pd.Series({5: v[v.index >= 5].sum()})])
ax.bar([str(int(i)) if i < 5 else "5+" for i in v.index], v.values, color=fs.BLUE, width=0.72)
ax.set_xlabel("studies reporting the compound"); ax.set_ylabel("compounds")
ax.set_yscale("log"); fs.grid_axis(ax, "y"); fs.despine(ax)

ax = axes[1]
sizes = cm.explode("documents").groupby("documents").size() if cm.documents.dtype == object and isinstance(cm.documents.iloc[0], (list, np.ndarray)) else cm.assign(d=cm.documents.astype(str).str.split("|")).explode("d").groupby("d").size()
ax.hist(np.log10(sizes.values), bins=28, color=fs.GREEN)
ax.set_xlabel("compounds per study (log$_{10}$)"); ax.set_ylabel("studies")
ax.text(0.97, 0.94, f"median {int(sizes.median())}", transform=ax.transAxes,
        ha="right", va="top", fontsize=6.2, color=fs.INK2)
fs.grid_axis(ax, "y"); fs.despine(ax)

ax = axes[2]
ax.hist(pp.active_frac, bins=24, color=fs.ORANGE)
ax.set_xlabel("active fraction within a study"); ax.set_ylabel("evaluable study-folds")
ax.text(0.5, 0.94, f"n = {len(pp)} evaluable, SD = {pp.active_frac.std():.2f}",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color=fs.INK2)
fs.grid_axis(ax, "y"); fs.despine(ax)
fig.tight_layout()
fs.panel_letters(fig, axes, dx=0.046, dy=0.062)
print(fs.save(fig, os.path.join(OUT, "figureS3")))

# =================================================== S4 neighbourhood structure
dv = pd.read_csv(R("m7_external", "results", "diversity_v2.csv"))
lab = ["C. auris", "C. albicans*", "E. coli*", "M. tuberculosis*"]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
x = np.arange(len(dv)); wdt = 0.36

ax = axes[0]
ax.bar(x, dv.frac_nn_same_doc, 0.6, color=fs.GREEN)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.2, style="italic", rotation=16, ha="right")
ax.set_ylabel("nearest neighbour in same study"); ax.set_ylim(0, 1.0)
for xi, v, nn in zip(x, dv.frac_nn_same_doc, dv.n):
    ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color=fs.INK)
fs.grid_axis(ax, "y"); fs.despine(ax)

ax = axes[1]
ax.bar(x - wdt/2, dv.mean_nn_tanimoto, wdt, color=fs.BLUE, label="nearest neighbour")
ax.bar(x + wdt/2, dv.mean_forced_x_tanimoto, wdt, color=fs.VERM,
       label="nearest cross-study neighbour")
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.2, style="italic", rotation=16, ha="right")
ax.set_ylabel("mean Tanimoto similarity"); ax.set_ylim(0, 0.95)
ax.legend(loc="upper right", fontsize=5.6)
fs.grid_axis(ax, "y"); fs.despine(ax)

ax = axes[2]
ax.bar(x - wdt/2, dv.kappa_same_doc, wdt, color=fs.BLUE, label="same study")
ax.bar(x + wdt/2, dv.kappa_forced_x, wdt, color=fs.VERM, label="forced cross-study")
ax.axhline(0, color="#333333", lw=0.7)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.2, style="italic", rotation=16, ha="right")
ax.set_ylabel("label agreement, Cohen's $\\kappa$"); ax.set_ylim(-0.25, 0.95)
ax.legend(loc="upper right", fontsize=5.6)
fs.grid_axis(ax, "y"); fs.despine(ax)

fig.tight_layout()
fs.panel_letters(fig, axes, dx=0.042, dy=0.055)
fig.text(0.01, 0.005, "*subsampled to 33 studies, matching the C. auris corpus; means over repeated subsamples",
         fontsize=5.6, color=fs.INK2, ha="left", va="bottom")
fig.subplots_adjust(bottom=0.33)
print(fs.save(fig, os.path.join(OUT, "figureS4")))
print("done")
