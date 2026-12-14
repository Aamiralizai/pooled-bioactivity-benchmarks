"""Typeset the study workflow from the completed pipeline outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd


INK = "#20282c"
RULE = "#535b5d"
GRAY = "#e9e9e9"
BLUE = "#daf2f8"
GREEN = "#dcf1e6"
LILAC = "#e5e2f4"
CREAM = "#f6eed7"


def uniform_count(values, name):
    counts = set(values)
    if len(counts) != 1:
        raise ValueError(f"{name} has unequal repetition counts: {counts}")
    return counts.pop()


def draw(root, output):
    def read_json(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    def csv(path):
        return pd.read_csv(root / path)

    taxon = "Candidozyma auris"
    panel = pd.read_parquet(root / "m5_crosskingdom/data/activity.parquet",
                            columns=["target_organism", "std_smiles"])
    organisms = set(panel.target_organism)
    raw_files = [path for folder in ("data/raw", "m4_bacteria/data")
                 for path in (root / folder).glob("*.jsonl")
                 if path.stem.replace("_", " ") in organisms]
    if len(raw_files) != len(organisms):
        raise ValueError("Missing organism-level raw input files")
    raw_count = 0
    for path in raw_files:
        with path.open("rb") as source:
            raw_count += sum(bool(line.strip()) for line in source)
    performance = csv("m7_external/results/replicate_splits.csv")
    means = performance.groupby(["organism", "mode"]).target_only.mean().unstack()
    drops = means.scaffold - means.document
    n_reps = uniform_count(performance.groupby(["organism", "mode"]).rep.nunique(),
                           "primary panel")
    pairs = read_json("m9_crypto/results/pairwise.json")
    decomp = csv("m9_crypto/results/pairwise_panel.csv")
    n_pairs = uniform_count(decomp.groupby("dataset").rep.nunique(), "decomposition")
    cn = read_json("m9_crypto/data/cn_mic_meta.json")
    counts = csv("m9_crypto/results/cn_model.csv").groupby("mode").size()
    n_outer = uniform_count(counts, "CN-MIC nested comparison")
    comp = csv("m9_crypto/results/assay_vs_publication.csv")
    n_assay = uniform_count(comp.groupby("split_unit").rep.nunique(), "assay comparison")
    f_act = pd.read_parquet(root / "data/proc/activity.parquet",
                            columns=["target_organism", "std_smiles"])
    f_rec = pd.read_parquet(root / "data/proc/records.parquet",
                            columns=["target_organism", "std_smiles", "document_chembl_id"])
    auris = set(f_act.loc[f_act.target_organism.eq(taxon), "std_smiles"])
    docs = f_rec[f_rec.target_organism.eq(taxon) & f_rec.std_smiles.isin(auris)]
    n_auris_panel = panel.loc[panel.target_organism.eq(taxon), "std_smiles"].nunique()
    n_auris_rep = int(csv("m7_external/results/external_validation.csv")
                      .split.str.startswith("doc").sum())
    db = read_json("m10_bindingdb/results/bindingdb_dataset.json")
    bind = read_json("m10_bindingdb/results/bindingdb.json")

    height = 1267
    width = 1000
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    fig = plt.figure(figsize=(6.5, 6.5 * height / width), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    items = []

    def box(left, top, right, bottom, color):
        ax.add_patch(FancyBboxPatch((left, top), right-left, bottom-top,
                     boxstyle="round,pad=0,rounding_size=3.3", facecolor=color,
                     edgecolor=RULE, linewidth=.55, zorder=2))
        return (left, top, right, bottom)

    def label(area, y, words, size=8.4, weight="normal", style="normal"):
        left, _, right, _ = area
        text = ax.text((left+right)/2, y, words, ha="center", va="center",
                       color=INK, fontsize=size, fontweight=weight,
                       fontstyle=style, zorder=4)
        items.append((text, area))

    def heading(area, y, words):
        label(area, y, words, size=10, weight="bold")

    def line(points):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=RULE, lw=.63, zorder=1, solid_capstyle="butt")

    def down(x, start, stop):
        ax.annotate("", xy=(x, stop-.6), xytext=(x, start), zorder=1,
                    arrowprops={"arrowstyle": "->", "color": RULE, "lw": .65,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})

    label((8, 0, 992, 59), 28, "Selection and evaluation of provenance-annotated bioactivity datasets",
          size=12.7, weight="bold")
    retrieval = box(138, 65, 862, 124, GRAY)
    heading(retrieval, 84, "ChEMBL retrieval")
    label(retrieval, 107, f"{raw_count:,} activity records from {len(organisms)} organisms")
    down(500, 124, 145)

    curation = box(97, 145, 903, 252, BLUE)
    heading(curation, 164, "Record curation and consensus labelling")
    label(curation, 188, "Structure standardisation, unit conversion and censoring-aware activity classification")
    label(curation, 211, "Active if ≥70% of measurements were active, inactive if ≤30%, otherwise excluded")
    label(curation, 233, f"{panel.std_smiles.nunique():,} distinct compounds after consensus labelling")
    down(500, 252, 273)

    selection = box(138, 273, 862, 358, BLUE)
    heading(selection, 293, "Primary panel selection")
    label(selection, 320, "≥400 compounds, ≥30 linked studies and an active fraction >5% and <95%")
    label(selection, 342, f"{len(means)} eligible organisms with source-study links")
    down(500, 358, 379)

    representation = box(138, 379, 862, 441, BLUE)
    heading(representation, 399, "Molecular representation")
    label(representation, 424, "ECFP4 fingerprints (2,048 bits) and 11 RDKit physicochemical descriptors")
    line([(500, 441), (500, 461)])
    line([(254, 461), (746, 461)])
    down(254, 461, 481)
    down(746, 461, 481)

    scaffold = box(30, 481, 478, 585, GREEN)
    study = box(522, 481, 970, 585, LILAC)
    heading(scaffold, 500, "Scaffold-disjoint splitting")
    label(scaffold, 525, "Whole scaffolds held out to reach ~30% of compounds")
    heading(study, 500, "Study-disjoint splitting")
    label(study, 525, "30% of linked source studies held out")
    for area, val in ((scaffold, means.scaffold.mean()), (study, means.document.mean())):
        label(area, 547, f"Fixed, target-only LightGBM · {n_reps} repeats")
        label(area, 569, f"Mean pooled ROC-AUC = {val:.3f}")

    line([(254, 585), (254, 603), (746, 603), (746, 585)])
    down(500, 603, 622)
    compare = box(138, 622, 862, 684, CREAM)
    heading(compare, 642, "Scaffold-versus-study evaluation")
    label(compare, 667, f"Mean ROC-AUC decrease = {drops.mean():.3f} · Positive in "
          f"{(drops > 0).sum()} of {len(drops)} organisms")

    # Only study-disjoint predictions enter this decomposition. Connect that arm directly.
    down(898, 585, 715)
    decomposition = box(63, 715, 937, 865, BLUE)
    heading(decomposition, 735, "Exact pairwise ROC-AUC decomposition of study-disjoint predictions")
    label(decomposition, 759, f"{n_pairs} repeats per organism · Identity evaluated within each test fold")
    label(decomposition, 782, r"$\mathrm{AUC}_{\mathrm{pooled}}"
          r"=f_{\mathrm{W}}\,\mathrm{AUC}_{\mathrm{W}}+f_{\mathrm{B}}\,\mathrm{AUC}_{\mathrm{B}}$", size=9.2)
    within = box(87, 800, 483, 852, "white")
    between = box(517, 800, 913, 852, "white")
    label(within, 815, "Within-study pairs", size=9.1, weight="bold")
    label(between, 815, "Cross-study pairs", size=9.1, weight="bold")
    fraction = pairs["panel_f_between"]
    label(within, 838, (rf"$\mathrm{{AUC}}_{{\mathrm{{W}}}}$ = {pairs['panel_auc_within']:.3f}"
          rf" · $f_{{\mathrm{{W}}}}$ = {1-fraction:.1%}"))
    label(between, 838, (rf"$\mathrm{{AUC}}_{{\mathrm{{B}}}}$ = {pairs['panel_auc_between']:.3f}"
          rf" · $f_{{\mathrm{{B}}}}$ = {fraction:.1%}"))

    heading((30, 876, 970, 919), 895, "Additional organism analyses and cross-database replication")
    line([(44, 910), (956, 910)])
    left = box(13, 925, 332, 1134, GREEN)
    middle = box(343, 925, 657, 1134, CREAM)
    right = box(668, 925, 987, 1134, LILAC)
    for area, title in ((left, "CN-MIC case study"), (middle, "Small-corpus analysis"),
                        (right, "BindingDB replication")):
        heading(area, 945, title)
    label(left, 970, cn["organism"], size=8.4, style="italic")
    label(middle, 970, taxon, size=8.4, style="italic")
    label(left, 993, f"{cn['compounds']:,} compounds · {cn['documents']} studies", size=8.2)
    label(left, 1014, f"{cn['assays']} assays", size=8.2)
    label(left, 1038, "Nested model selection", size=8.2)
    label(left, 1059, f"{n_outer} scaffold and {n_outer} study outer splits", size=8.2)
    label(left, 1083, "Separate assay comparison", size=8.2)
    label(left, 1104, f"{n_assay} repeats with fixed ExtraTrees", size=8.2)
    label(middle, 993, f"{len(auris)} compounds · {docs.document_chembl_id.nunique()} studies", size=8.2)
    label(middle, 1018, f"{n_auris_panel} in the 26-organism dataset", size=8.2)
    label(middle, 1039, "Below the primary panel size cutoff", size=8.2)
    label(middle, 1072, f"{n_auris_rep} study-disjoint splits", size=8.2)
    label(middle, 1095, "Temporal and endpoint controls", size=8.2)
    label(right, 970, f"{db['n_targets']} protein targets · {db['n_compounds']:,} compounds", size=8.2)
    label(right, 993, "ChEMBL-sourced rows excluded", size=8.2)
    label(right, 1015, "Source studies defined by PubMed ID", size=8.2)
    label(right, 1039, "Same scaffold and study split protocols", size=8.2)
    label(right, 1072, rf"Mean $\mathrm{{AUC}}_{{\mathrm{{B}}}}-\mathrm{{AUC}}_{{\mathrm{{W}}}}$ = {bind['gap']:.3f}", size=8.2)
    label(right, 1095, f"Positive in {bind['gap_wins']} of {db['n_targets']} targets", size=8.2)

    controls = box(25, 1159, 975, 1248, "#f0f0f0")
    heading(controls, 1181, "Additional sensitivity and robustness analyses")
    label(controls, 1207, "Strict single-study subset · MIC-like endpoints · Activity thresholds · Eligibility criteria")
    label(controls, 1230, "Feature ablation · Matched training sizes · Test-set size and held-out-study stability")

    # Check all labels against their enclosing boxes before saving at publication resolution.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text, (left, top, right, bottom) in items:
        bounds = text.get_window_extent(renderer).transformed(ax.transData.inverted())
        xmin, xmax = sorted((bounds.x0, bounds.x1))
        ymin, ymax = sorted((bounds.y0, bounds.y1))
        if xmin < left+3 or xmax > right-3 or ymin < top+1 or ymax > bottom-1:
            raise ValueError(f"Label exceeds its assigned area: {text.get_text()}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.pipeline_root, args.output)

