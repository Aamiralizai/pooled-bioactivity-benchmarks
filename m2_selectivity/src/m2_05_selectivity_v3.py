#!/usr/bin/env python3
"""
SUPERSEDED by m2_05_filter_v3.py + m2_06_selectivity_v3.py, which validate
the filter with a BLIND annotation and a dev/held-out split rather than a
single annotation pass. Both analyses reach the same conclusion (C. auris
primary endpoint n=10, 6 active, 0 selective, 50% indeterminate), so this file
stands as an independent replication. Not in run_all.sh.

M2 v3 - corrected endpoint filter, narrow primary endpoint, worst-case SI,
and per-species selectivity instead of best-of-six.

Four changes on v2, each answering a specific criticism:

1. THE FILTER WAS VALIDATED AND THEN FIXED (results/annotation.md).
   200 assays annotated by hand. Precision of the retained set was 99%, but
   14% of EXCLUDED assays were genuine cytotoxicity, and the loss was not
   random: the `assay_type == 'A'` gate was throwing out HUVEC, HK-2 and NFF
   viability assays - the non-cancer human cells the primary endpoint needs.
   Three causes fixed here: the assay_type gate no longer applies when the
   target is a cell line, EC50 is admitted on explicit viability text, and the
   text pattern now covers antitumour/anticancer readouts named by stain.

2. PRIMARY ENDPOINT IS NARROW.  v2's headline pooled every cytotoxicity record
   into one median. The primary endpoint here is direct cytotoxicity
   (CC50/LC50/TD50) in NON-CANCER human cells; everything else is sensitivity
   analysis. Growth inhibition of an NCI-60 tumour line is not a host-toxicity
   endpoint.

3. WORST-CASE SI.  Safety is driven by the most sensitive relevant system, not
   the median one, so SI_worst = min(human cytotoxicity) / fungal MIC is
   reported beside the median-based SI.

4. NO BEST-OF-SIX.  v2's pan-fungal MIC was min() across six organisms, which
   is a best-of-multiple-measurements statistic and rewards compounds tested
   in more species. Each organism is now reported separately.
"""
import json, os, re, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M2=os.path.join(HERE,".."); ROOT=os.path.join(M2,"..")
RES=os.path.join(M2,"results"); os.makedirs(RES,exist_ok=True)
import importlib.util
spec=importlib.util.spec_from_file_location("m2a",os.path.join(HERE,"m2_02_selectivity.py"))
m2a=importlib.util.module_from_spec(spec); spec.loader.exec_module(m2a)
standardize,to_um=m2a.standardize,m2a.to_um

AURIS="Candidozyma auris"; SI_CUT=10.0; ACTIVE_UM=10.0

CYTOTOX_TXT=re.compile(
    r"cytotox|viabilit|antiproliferat|anti-proliferat|proliferation|"
    r"cell growth|growth inhibition|cell death|lethal|mtt|sulforhodamine|"
    r"resazurin|alamar|trypan|ldh release|apoptosis|cell survival|"
    r"methylene blue|vialight|cell.?titer|xtt|mts|srb |srb assay|"
    r"anti-?tumou?r activity|anticancer activity|reduce.{0,20}number of|"
    r"toxicity (against|to|in)|inhibit the growth of|death of", re.I)

HEPATIC=re.compile(r"^(hepg2|hepg2[ \-].*|huh-?7|l02|lo2|heparg|hep3b|hepatocyte|phh)$",re.I)
NONCANCER=re.compile(
    r"^(hek-?293t?|huvec|mrc-?5|mrc5|mcf-?10a|beas-?2b|vero|wi-?38|nih-?3t3|"
    r"3t3|cho|pbmc|imr-?90|hacat|bj|nhdf|hff|nff|hk-?2|ccd-?\d+|l929|"
    r"raw ?264\.7|h9c2|ht-?22|sh-?sy5y|cv-?1|hfl-?1|hek293|l132)$",re.I)
CELLISH=re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\.\/ ]{0,16}$")
PROTEINISH=re.compile(r"\b(receptor|kinase|synthase|channel|transporter|protein|"
    r"enzyme|oxidase|reductase|deacetylase|polymerase|phosphatase|transferase|"
    r"isomerase|peptidase|factor|topoisomerase|gyrase|cytochrome)\b",re.I)

def cell_class(name,desc=""):
    n=(name or "").strip()
    if re.search(r"embryonic lung",desc or "",re.I): return "non_cancer"
    if HEPATIC.match(n):   return "hepatic"
    if NONCANCER.match(n): return "non_cancer"
    if CELLISH.match(n) and not PROTEINISH.search(n): return "cancer_panel"
    return "non_cell"

def is_cell_target(name,desc=""):
    return cell_class(name,desc)!="non_cell"

def human_endpoint_class(st,at,desc,target):
    """assay_type no longer gates a cell-line target; EC50 admitted on text."""
    d=desc if isinstance(desc,str) else ""
    cell=is_cell_target(target,d)
    if st in ("CC50","LC50","TD50"): return "direct_cytotox"
    if st=="GI50":                   return "growth_inhibition"
    if st in ("IC50","EC50"):
        if cell and CYTOTOX_TXT.search(d): return "ic50_cytotox"
        if st=="IC50" and at in ("F","T") and CYTOTOX_TXT.search(d): return "ic50_cytotox"
        return "EXCLUDE_pharmacology"
    return "EXCLUDE_other"

def agg_interval(g,vcol="um",dcol="cens_dir"):
    ex=g[g[dcol]=="none"][vcol]
    if len(ex): v=float(ex.median()); return v,v,v,"exact"
    rt=g[g[dcol]=="right"][vcol]; lf=g[g[dcol]=="left"][vcol]
    if len(rt) and not len(lf): b=float(rt.median()); return b,np.inf,b,"right_censored"
    if len(lf) and not len(rt): b=float(lf.median()); return 0.,b,b,"left_censored"
    b=float(g[vcol].median()); return 0.,np.inf,b,"mixed_censored"

def build_human():
    rows=[]
    for line in open(os.path.join(M2,"data","human_tox.jsonl")):
        line=line.strip()
        if line:
            try: rows.append(json.loads(line))
            except Exception: pass
    t=pd.DataFrame(rows)
    t["standard_value"]=pd.to_numeric(t["standard_value"],errors="coerce")
    t=t[t["data_validity_comment"].isna()].dropna(subset=["canonical_smiles","standard_value"])
    t["endpoint_class"]=[human_endpoint_class(a,b,c,d) for a,b,c,d in
        zip(t["standard_type"],t["assay_type"],t["assay_description"],t["target_pref_name"])]
    print("=== endpoint classification, corrected filter (records) ===")
    print(t["endpoint_class"].value_counts().to_string())
    t=t[~t["endpoint_class"].str.startswith("EXCLUDE")].copy()
    t["cell_class"]=[cell_class(n,d) for n,d in
                     zip(t["target_pref_name"],t["assay_description"])]
    t=t[t["cell_class"]!="non_cell"].copy()
    print(f"\nretained, cell targets only: {len(t)} records")
    print(pd.crosstab(t["cell_class"],t["endpoint_class"]).to_string())
    uq=t["canonical_smiles"].unique(); print(f"\nstandardizing {len(uq)} ...",flush=True)
    c={s:standardize(s) for s in uq}
    t["std_smiles"]=t["canonical_smiles"].map(lambda s:c[s][0])
    t["mw"]=t["canonical_smiles"].map(lambda s:c[s][1])
    t=t.dropna(subset=["std_smiles"])
    t["um"]=[to_um(v,u,m) for v,u,m in zip(t["standard_value"],t["standard_units"],t["mw"])]
    t=t.dropna(subset=["um"]); t=t[(t["um"]>0)&(t["um"]<1e7)]
    r=t["standard_relation"].fillna("=")
    t["cens_dir"]=np.where(r.isin([">",">=",">>"]),"right",
                   np.where(r.isin(["<","<="]),"left","none"))
    print(f"usable: {len(t)} records, {t['std_smiles'].nunique()} compounds")
    return t

def collapse_human(t,mask=None):
    d=t if mask is None else t[mask]
    out=[]
    for s,g in d.groupby("std_smiles"):
        lo,hi,pt,st=agg_interval(g)
        ex=g[g["cens_dir"]=="none"]["um"]
        out.append(dict(std_smiles=s,h_lo=lo,h_hi=hi,h_pt=pt,h_state=st,
                        h_worst=float(ex.min()) if len(ex) else float(g["um"].min()),
                        n_human=len(g),n_cell=g["target_pref_name"].nunique()))
    return pd.DataFrame(out)

def build_fungal():
    rec=pd.read_parquet(os.path.join(ROOT,"data","proc","records.parquet"))
    rec=rec[rec["endpoint_class"]=="MIC-like"].copy(); rec["um"]=rec["value_um"]
    out=[]
    for (s,org),g in rec.groupby(["std_smiles","target_organism"]):
        lo,hi,pt,st=agg_interval(g)
        out.append(dict(std_smiles=s,target_organism=org,f_lo=lo,f_hi=hi,
                        f_pt=pt,f_state=st,n_meas=len(g)))
    return pd.DataFrame(out)

def si(f,h):
    m=f.merge(h,on="std_smiles",how="inner").copy()
    m["SI_median"]=m["h_pt"]/m["f_pt"]
    m["SI_worst"] =m["h_worst"]/m["f_pt"]
    with np.errstate(divide="ignore",invalid="ignore"):
        m["SI_lo"]=(m["h_lo"]/m["f_hi"].replace(0,np.nan)).fillna(0.)
        m["SI_hi"]=(m["h_hi"]/m["f_lo"].replace(0,np.nan)).replace([np.nan],np.inf)
    m["both_exact"]=(m["f_state"]=="exact")&(m["h_state"]=="exact")
    m["SI_class"]=np.where(m["SI_lo"]>=SI_CUT,"selective",
                   np.where(m["SI_hi"]<SI_CUT,"not_selective","indeterminate"))
    m["active"]=(m["f_pt"]<=ACTIVE_UM).astype(int)
    return m

def line(m,label):
    a=m[m["active"]==1]
    if not len(a): return f"{label:34s}{len(m):>8}{0:>8}" + " "*40, None
    s=f"{label:34s}{len(m):>8}{len(a):>8}{(a['SI_median']>=SI_CUT).mean()*100:>9.0f}%"\
      f"{a['SI_median'].median():>10.1f}{(a['SI_worst']>=SI_CUT).mean()*100:>9.0f}%"\
      f"{a['SI_worst'].median():>10.1f}"\
      f"{(a['SI_class']=='indeterminate').mean()*100:>9.0f}%"
    return s,dict(n=int(len(m)),n_active=int(len(a)),
                  sel_median=float((a["SI_median"]>=SI_CUT).mean()),
                  med_SI=float(a["SI_median"].median()),
                  sel_worst=float((a["SI_worst"]>=SI_CUT).mean()),
                  med_SI_worst=float(a["SI_worst"].median()),
                  indet=float((a["SI_class"]=="indeterminate").mean()))

HDR=(f"{'stratum':34s}{'matched':>8}{'active':>8}{'sel%':>10}{'medSI':>10}"
     f"{'selW%':>10}{'medSIw':>10}{'indet%':>10}")

def main():
    t=build_human(); f=build_fungal(); summ={}
    PRIMARY=(t["endpoint_class"]=="direct_cytotox")&(t["cell_class"]=="non_cancer")
    hp=collapse_human(t,PRIMARY)
    print(f"\n{'#'*96}\n# PRIMARY ENDPOINT: direct cytotoxicity (CC50/LC50/TD50) in NON-CANCER human cells")
    print(f"# {len(t[PRIMARY])} records, {hp['std_smiles'].nunique()} compounds\n{'#'*96}")
    print(HDR); print("-"*96)
    for org in sorted(f["target_organism"].unique()):
        s,d=line(si(f[f["target_organism"]==org],hp),org)
        print(s)
        if d: summ[f"primary::{org}"]=d
    print(f"\n{'#'*96}\n# SENSITIVITY: other human strata (per organism rows omitted except C. auris)\n{'#'*96}")
    print(HDR); print("-"*96)
    STRATA={"direct cytotox, hepatic":(t["endpoint_class"]=="direct_cytotox")&(t["cell_class"]=="hepatic"),
            "direct cytotox, cancer panel":(t["endpoint_class"]=="direct_cytotox")&(t["cell_class"]=="cancer_panel"),
            "IC50-cytotox, non-cancer":(t["endpoint_class"]=="ic50_cytotox")&(t["cell_class"]=="non_cancer"),
            "GI50 (NCI-60 growth inhib.)":(t["endpoint_class"]=="growth_inhibition"),
            "all cytotoxicity pooled (v2)":pd.Series(True,index=t.index)}
    au=f[f["target_organism"]==AURIS]
    ca=f[f["target_organism"]=="Candida albicans"]
    for nm,mask in STRATA.items():
        h=collapse_human(t,mask)
        s,d=line(si(au,h),f"C. auris x {nm}"[:33]); print(s)
        if d: summ[f"auris::{nm}"]=d
        s,d=line(si(ca,h),f"C. albicans x {nm}"[:33]); print(s)
        if d: summ[f"albicans::{nm}"]=d
    si(au,hp).to_parquet(os.path.join(RES,"selectivity_v3_auris.parquet"),index=False)
    json.dump(summ,open(os.path.join(RES,"summary_v3.json"),"w"),indent=2)
    print("\nwrote results/selectivity_v3_auris.parquet, summary_v3.json")

if __name__=="__main__":
    main()
