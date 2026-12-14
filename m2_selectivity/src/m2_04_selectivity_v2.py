#!/usr/bin/env python3
"""M2 v2 - selectivity index with endpoint stratification, cell-context
stratification, censoring-aware bounds, and pan-fungal / C. auris separation.

Three defects in m2_02_selectivity.py that this replaces:

 1. HUMAN ENDPOINT WAS NOT AN ENDPOINT.  The old script took the median across
    every human ChEMBL record regardless of standard_type or assay_type. Of the
    156,806 records, 49,326 are assay_type 'B' IC50 values against purified
    protein targets (HDAC1, hERG, COX-2, oestrogen receptor ...). Those are
    pharmacology, not cytotoxicity, and they dominate the median. Even within
    assay_type 'F', many IC50 records are receptor-antagonism assays. Here the
    cytotoxicity endpoint is built from CC50/LC50/TD50 (direct viability or
    lethality), GI50 (growth inhibition) and only those IC50 records whose
    assay text describes a cytotoxicity/viability/proliferation readout.

 2. CENSORED VALUES WERE TREATED AS EXACT.  13,942 human records and a
    substantial share of fungal MICs carry '>' relations. A '>100 uM'
    cytotoxicity means the compound is at least that tolerable; a '>64 ug/mL'
    MIC means the compound is at least that weak. Collapsing both to the bound
    produces a ratio of two biased quantities. Here SI is carried as an
    interval and compounds are classified selective / non-selective /
    indeterminate, with an exact-values-only sensitivity analysis.

 3. PAN-FUNGAL SI WAS REPORTED AS IF IT WERE C. AURIS SI.  best_fungal_um was
    the minimum over six species, so the 4,533-compound selectivity set is
    mostly C. albicans. C. auris-specific selectivity is reported separately.
"""
import argparse
import json, os, re, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M2=os.path.join(HERE,".."); ROOT=os.path.join(M2,"..")
RES=os.path.join(M2,"results"); os.makedirs(RES,exist_ok=True)
sys.path.insert(0,HERE)
import importlib.util
spec=importlib.util.spec_from_file_location("m2a",os.path.join(HERE,"m2_02_selectivity.py"))
m2a=importlib.util.module_from_spec(spec); spec.loader.exec_module(m2a)
standardize, to_um = m2a.standardize, m2a.to_um

AURIS="Candidozyma auris"
SI_CUT=10.0
ACTIVE_UM=10.0

# ---------------------------------------------------------------- endpoints
CYTOTOX_TXT=re.compile(
    r"cytotox|viabilit|antiproliferat|anti-proliferat|proliferation|"
    r"cell growth|growth inhibition|cell death|lethal|mtt|sulforhodamine|"
    r"resazurin|alamar|trypan|ldh release|apoptosis|cell survival|"
    r"toxicity (against|to|in)", re.I)

def human_endpoint_class(st, at, desc):
    d=desc if isinstance(desc,str) else ""
    if st in ("CC50","LC50","TD50"): return "direct_cytotox"
    if st=="GI50":                   return "growth_inhibition"
    if st=="IC50":
        if at in ("F","T") and CYTOTOX_TXT.search(d): return "ic50_cytotox"
        return "EXCLUDE_pharmacology"
    return "EXCLUDE_other"

HEPATIC=re.compile(r"^(hepg2|huh-?7|l02|lo2|heparg|hep3b|hepatocyte|phh)$",re.I)
NONCANCER=re.compile(
    r"^(hek-?293t?|huvec|mrc-?5|mrc5|mcf-?10a|beas-?2b|vero|wi-?38|nih-?3t3|"
    r"3t3|cho|pbmc|imr-?90|hacat|bj|nhdf|hff|ccd-?\d+|l929|raw ?264\.7|"
    r"h9c2|ht-?22|sh-?sy5y|cv-?1|hfl-?1|hek293)$",re.I)
CELLISH=re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\.\/ ]{0,14}$")

def cell_class(name):
    n=(name or "").strip()
    if HEPATIC.match(n):   return "hepatic"
    if NONCANCER.match(n): return "non_cancer"
    if CELLISH.match(n) and not re.search(r"\b(receptor|kinase|synthase|"
        r"channel|transporter|protein|enzyme|oxidase|reductase|deacetylase|"
        r"polymerase|phosphatase|transferase|isomerase|peptidase|factor)\b",n,re.I):
        return "cancer_panel"
    return "non_cell"

def aggregate_censored(g, value_col="um", dir_col="cens_dir"):
    """One interval per group. Exact records win; otherwise use the bounds."""
    ex=g[g[dir_col]=="none"][value_col]
    if len(ex):
        v=float(ex.median()); return v, v, float(v), "exact"
    rt=g[g[dir_col]=="right"][value_col]
    lf=g[g[dir_col]=="left"][value_col]
    if len(rt) and not len(lf):
        b=float(rt.median()); return b, np.inf, b, "right_censored"
    if len(lf) and not len(rt):
        b=float(lf.median()); return 0.0, b, b, "left_censored"
    b=float(g[value_col].median()); return 0.0, np.inf, b, "mixed_censored"

# ---------------------------------------------------------------- human side
def build_human():
    rows=[]
    with open(os.path.join(M2,"data","human_tox.jsonl")) as fh:
        for line in fh:
            line=line.strip()
            if line:
                try: rows.append(json.loads(line))
                except Exception: pass
    tox=pd.DataFrame(rows)
    tox["standard_value"]=pd.to_numeric(tox["standard_value"],errors="coerce")
    tox=tox[tox["data_validity_comment"].isna()]
    tox=tox.dropna(subset=["canonical_smiles","standard_value"])
    print(f"human records after validity filter: {len(tox)}")

    tox["endpoint_class"]=[human_endpoint_class(st,at,de) for st,at,de in
        zip(tox["standard_type"],tox["assay_type"],tox["assay_description"])]
    print("\n=== human endpoint classification (records) ===")
    print(tox["endpoint_class"].value_counts().to_string())
    tox=tox[~tox["endpoint_class"].str.startswith("EXCLUDE")].copy()
    print(f"\nretained as cytotoxicity: {len(tox)} records")

    tox["cell_class"]=tox["target_pref_name"].map(cell_class)
    print("\n=== cell context (retained records) ===")
    print(pd.crosstab(tox["cell_class"],tox["endpoint_class"]).to_string())
    tox=tox[tox["cell_class"]!="non_cell"].copy()
    print(f"\nafter dropping non-cell targets: {len(tox)} records")

    uniq=tox["canonical_smiles"].unique()
    print(f"standardizing {len(uniq)} structures ...",flush=True)
    cache={s:standardize(s) for s in uniq}
    tox["std_smiles"]=tox["canonical_smiles"].map(lambda s:cache[s][0])
    tox["mw"]=tox["canonical_smiles"].map(lambda s:cache[s][1])
    tox=tox.dropna(subset=["std_smiles"])
    tox["um"]=[to_um(v,u,m) for v,u,m in
               zip(tox["standard_value"],tox["standard_units"],tox["mw"])]
    tox=tox.dropna(subset=["um"]); tox=tox[(tox["um"]>0)&(tox["um"]<1e7)]
    rel=tox["standard_relation"].fillna("=")
    tox["cens_dir"]=np.where(rel.isin([">",">=",">>"]),"right",
                     np.where(rel.isin(["<","<="]),"left","none"))
    print(f"usable human measurements: {len(tox)}  "
          f"compounds {tox['std_smiles'].nunique()}  "
          f"censored {(tox['cens_dir']!='none').mean():.1%}")
    return tox

def collapse_human(tox, subset=None, label="all"):
    t=tox if subset is None else tox[subset]
    out=[]
    for s,g in t.groupby("std_smiles"):
        lo,hi,pt,st=aggregate_censored(g)
        out.append(dict(std_smiles=s,h_lo=lo,h_hi=hi,h_pt=pt,h_state=st,
                        n_human=len(g),n_cell=g["target_pref_name"].nunique()))
    d=pd.DataFrame(out); d["h_scope"]=label
    return d

# ---------------------------------------------------------------- fungal side
def build_fungal():
    p=os.path.join(ROOT,"data","proc","records.parquet")
    rec=pd.read_parquet(p)
    rec=rec[rec["endpoint_class"]=="MIC-like"].copy()   # homogeneous primary endpoint
    rec["um"]=rec["value_um"]
    print(f"\nfungal MIC-like records: {len(rec)}  "
          f"compounds {rec['std_smiles'].nunique()}  "
          f"censored {(rec['cens_dir']!='none').mean():.1%}")
    out=[]
    for (s,org),g in rec.groupby(["std_smiles","target_organism"]):
        lo,hi,pt,st=aggregate_censored(g)
        out.append(dict(std_smiles=s,target_organism=org,
                        f_lo=lo,f_hi=hi,f_pt=pt,f_state=st,n_meas=len(g)))
    return pd.DataFrame(out)

# ---------------------------------------------------------------- SI
def compute_si(f, h):
    m=f.merge(h,on="std_smiles",how="inner").copy()
    # naive: both point estimates, censored bounds treated as exact
    m["SI_naive"]=m["h_pt"]/m["f_pt"]
    # bounded: SI in [h_lo/f_hi, h_hi/f_lo]
    with np.errstate(divide="ignore",invalid="ignore"):
        m["SI_lo"]=m["h_lo"]/m["f_hi"].replace(0,np.nan)
        m["SI_hi"]=m["h_hi"]/m["f_lo"].replace(0,np.nan)
    m["SI_lo"]=m["SI_lo"].fillna(0.0)
    m["SI_hi"]=m["SI_hi"].replace([np.nan],np.inf)
    m["both_exact"]=(m["f_state"]=="exact")&(m["h_state"]=="exact")
    def cls(r):
        if r["SI_lo"]>=SI_CUT: return "selective"
        if r["SI_hi"]< SI_CUT: return "not_selective"
        return "indeterminate"
    m["SI_class"]=m.apply(cls,axis=1)
    m["fungal_active"]=(m["f_hi"]<=ACTIVE_UM).astype(int)   # certainly active
    m["fungal_active_naive"]=(m["f_pt"]<=ACTIVE_UM).astype(int)
    return m

def report(m, title):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    print(f"matched compounds                : {len(m)}")
    if not len(m): return {}
    na=m[m["fungal_active_naive"]==1]
    print(f"antifungal-active (naive, <=10uM): {len(na)} ({len(na)/len(m):.0%})")
    if len(na):
        sel_naive=(na['SI_naive']>=SI_CUT).mean()
        print(f"  naive selective (SI>=10)       : {(na['SI_naive']>=SI_CUT).sum()} "
              f"({sel_naive:.0%})   median SI {na['SI_naive'].median():.1f}")
        vc=na["SI_class"].value_counts()
        print(f"  censor-aware classification    : "
              +", ".join(f"{k} {v} ({v/len(na):.0%})" for k,v in vc.items()))
        ex=na[na["both_exact"]]
        print(f"  exact-values-only subset       : {len(ex)} compounds", end="")
        if len(ex):
            print(f"   selective {(ex['SI_naive']>=SI_CUT).mean():.0%}"
                  f"   median SI {ex['SI_naive'].median():.1f}")
        else: print()
        return dict(n_matched=int(len(m)),n_active=int(len(na)),
                    frac_selective_naive=float(sel_naive),
                    median_SI_naive=float(na["SI_naive"].median()),
                    censor_aware={k:int(v) for k,v in vc.items()},
                    n_both_exact=int(len(ex)),
                    frac_selective_exact=float((ex["SI_naive"]>=SI_CUT).mean()) if len(ex) else None)
    return dict(n_matched=int(len(m)),n_active=0)

def main(tie_reference=None):
    tox=build_human()
    fung=build_fungal()
    summ={}

    hum_all=collapse_human(tox,None,"all_cytotox")
    pan=(fung.sort_values("f_pt").groupby("std_smiles").first().reset_index())
    if tie_reference is not None:
        labels = pd.read_parquet(tie_reference, columns=["std_smiles", "best_organism"])
        labels = labels.set_index("std_smiles", verify_integrity=True)["best_organism"]
        minima = fung[fung.f_pt == fung.groupby("std_smiles").f_pt.transform("min")]
        ties = minima[minima.duplicated("std_smiles", keep=False)]
        known = ties[ties.std_smiles.isin(labels.index)]
        choices = known[known.target_organism == known.std_smiles.map(labels)].set_index("std_smiles")
        if not choices.index.is_unique or len(choices) != known.std_smiles.nunique():
            raise ValueError("A supplied species label is unavailable among the tied minima")
        pan = pan.set_index("std_smiles")
        pan.loc[choices.index, choices.columns] = choices
        pan = pan.reset_index()
        print(f"Archive-assisted tied minimum choices: {len(choices)}")
    pan=pan.rename(columns={"target_organism":"best_organism"})
    summ["pan_fungal"]=report(compute_si(pan,hum_all),
        "PAN-FUNGAL selectivity (best of 6 species) x all cytotoxicity")
    au=fung[fung["target_organism"]==AURIS]
    summ["c_auris"]=report(compute_si(au,hum_all),
        "C. AURIS-SPECIFIC selectivity x all cytotoxicity")

    print(f"\n{'#'*70}\n# sensitivity: human endpoint class\n{'#'*70}")
    for ec in ["direct_cytotox","growth_inhibition","ic50_cytotox"]:
        h=collapse_human(tox,tox["endpoint_class"]==ec,ec)
        summ[f"pan_{ec}"]=report(compute_si(pan,h),f"PAN-FUNGAL x {ec}")
        summ[f"auris_{ec}"]=report(compute_si(au,h),f"C. AURIS x {ec}")

    print(f"\n{'#'*70}\n# sensitivity: human cell context\n{'#'*70}")
    for cc in ["hepatic","non_cancer","cancer_panel"]:
        h=collapse_human(tox,tox["cell_class"]==cc,cc)
        summ[f"pan_{cc}"]=report(compute_si(pan,h),f"PAN-FUNGAL x {cc} cells")
        summ[f"auris_{cc}"]=report(compute_si(au,h),f"C. AURIS x {cc} cells")

    compute_si(pan,hum_all).to_parquet(os.path.join(RES,"selectivity_v2_pan.parquet"),index=False)
    compute_si(au,hum_all).to_parquet(os.path.join(RES,"selectivity_v2_auris.parquet"),index=False)
    json.dump(summ,open(os.path.join(RES,"summary_v2.json"),"w"),indent=2,default=str)
    print("\nwrote results/selectivity_v2_{pan,auris}.parquet, summary_v2.json")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tie-reference", help="Historical pan parquet for an archive-assisted replay")
    main(parser.parse_args().tie_reference)
