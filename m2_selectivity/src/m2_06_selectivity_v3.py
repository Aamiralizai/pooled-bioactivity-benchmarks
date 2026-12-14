#!/usr/bin/env python3
"""M2 v3 - audited filter, narrow primary endpoint, conservative SI,
per-species reporting.

Changes from v2, each answering a specific review point:

 1. FILTER IS NOW AUDITED, not asserted. m2_05_filter_v3 supplies the
    endpoint and cell-context rules, scored against a blind annotation of 290
    assays (held-out half: precision 0.988, recall 0.976).

 2. PRIMARY ENDPOINT IS NARROW. "Median across all human cell systems" is not
    a safety endpoint - drug safety is driven by the most sensitive relevant
    system. The primary analysis is now direct cytotoxicity (CC50/LC50/TD50)
    in NON-CANCER human cells. Everything else is sensitivity analysis.

 3. CONSERVATIVE SI REPORTED ALONGSIDE MEDIAN SI.
        SI_median = median(human) / fungal MIC
        SI_worst  = min(human)    / fungal MIC
    SI_worst is the medicinally honest statistic.

 4. NO BEST-OF-SIX SPECIES. v2's pan-fungal SI took min(MIC) over six
    organisms, which is a winner-selection statistic and favours compounds
    measured in more species. Each species is now reported separately.

 5. Censoring still carried as intervals (unchanged from v2).
"""
import json, os, re, sys, warnings, importlib.util
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M2=os.path.join(HERE,".."); ROOT=os.path.join(M2,"..")
RES=os.path.join(M2,"results")
def _load(n,f):
    s=importlib.util.spec_from_file_location(n,os.path.join(HERE,f))
    m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
f3=_load("f3","m2_05_filter_v3.py")
m2a=_load("m2a","m2_02_selectivity.py")
standardize,to_um=m2a.standardize,m2a.to_um
AURIS="Candidozyma auris"; SI_CUT=10.0; ACTIVE_UM=10.0

def agg_interval(g,col="um",dcol="cens_dir"):
    ex=g[g[dcol]=="none"][col]
    if len(ex):
        v=float(ex.median()); return v,v,v,float(ex.min()),"exact"
    rt=g[g[dcol]=="right"][col]; lf=g[g[dcol]=="left"][col]
    if len(rt) and not len(lf):
        b=float(rt.median()); return b,np.inf,b,float(rt.min()),"right_censored"
    if len(lf) and not len(rt):
        b=float(lf.median()); return 0.0,b,b,float(lf.min()),"left_censored"
    b=float(g[col].median()); return 0.0,np.inf,b,float(g[col].min()),"mixed"

def build_human():
    rows=[json.loads(l) for l in open(os.path.join(M2,"data","human_tox.jsonl")) if l.strip()]
    tox=pd.DataFrame(rows)
    tox["standard_value"]=pd.to_numeric(tox["standard_value"],errors="coerce")
    tox=tox[tox["data_validity_comment"].isna()].dropna(subset=["canonical_smiles","standard_value"])
    tox["endpoint_class"]=[f3.endpoint_class(s,a,d,"v3") for s,a,d in
        zip(tox.standard_type,tox.assay_type,tox.assay_description)]
    tox["cell_class"]=[f3.cell_class(x,"v3") for x in tox.target_pref_name]
    print("=== v3 endpoint classification (records) ===")
    print(tox.endpoint_class.value_counts().to_string())
    tox=tox[~tox.endpoint_class.str.startswith("EXCLUDE")]
    tox=tox[tox.cell_class!="not_a_cell"].copy()
    print(f"\nretained: {len(tox)} records")
    print(pd.crosstab(tox.cell_class,tox.endpoint_class).to_string())
    uniq=tox.canonical_smiles.unique()
    print(f"\nstandardizing {len(uniq)} structures ...",flush=True)
    cache={s:standardize(s) for s in uniq}
    tox["std_smiles"]=tox.canonical_smiles.map(lambda s:cache[s][0])
    tox["mw"]=tox.canonical_smiles.map(lambda s:cache[s][1])
    tox=tox.dropna(subset=["std_smiles"])
    tox["um"]=[to_um(v,u,m) for v,u,m in zip(tox.standard_value,tox.standard_units,tox.mw)]
    tox=tox.dropna(subset=["um"]); tox=tox[(tox.um>0)&(tox.um<1e7)]
    rel=tox.standard_relation.fillna("=")
    tox["cens_dir"]=np.where(rel.isin([">",">=",">>"]),"right",
                     np.where(rel.isin(["<","<="]),"left","none"))
    print(f"usable: {len(tox)} records, {tox.std_smiles.nunique()} compounds, "
          f"{(tox.cens_dir!='none').mean():.1%} censored")
    return tox

def collapse(tox,mask=None):
    t=tox if mask is None else tox[mask]
    out=[]
    for s,g in t.groupby("std_smiles"):
        lo,hi,pt,mn,st=agg_interval(g)
        out.append(dict(std_smiles=s,h_lo=lo,h_hi=hi,h_med=pt,h_min=mn,h_state=st,
                        n_human=len(g),n_cell=g.target_pref_name.nunique()))
    return pd.DataFrame(out)

def build_fungal():
    rec=pd.read_parquet(os.path.join(ROOT,"data","proc","records.parquet"))
    rec=rec[rec.endpoint_class=="MIC-like"].copy(); rec["um"]=rec.value_um
    out=[]
    for (s,o),g in rec.groupby(["std_smiles","target_organism"]):
        lo,hi,pt,mn,st=agg_interval(g)
        out.append(dict(std_smiles=s,target_organism=o,f_lo=lo,f_hi=hi,
                        f_med=pt,f_state=st,n_meas=len(g)))
    return pd.DataFrame(out)

def si_table(f,h):
    m=f.merge(h,on="std_smiles",how="inner").copy()
    m["SI_median"]=m.h_med/m.f_med
    m["SI_worst"] =m.h_min/m.f_med
    with np.errstate(divide="ignore",invalid="ignore"):
        m["SI_lo"]=(m.h_lo/m.f_hi.replace(0,np.nan)).fillna(0.0)
        m["SI_hi"]=(m.h_hi/m.f_lo.replace(0,np.nan)).replace([np.nan],np.inf)
    m["SI_class"]=np.where(m.SI_lo>=SI_CUT,"selective",
                    np.where(m.SI_hi<SI_CUT,"not_selective","indeterminate"))
    m["active"]=(m.f_med<=ACTIVE_UM).astype(int)
    m["both_exact"]=(m.f_state=="exact")&(m.h_state=="exact")
    return m

def row(m,label):
    na=m[m.active==1]
    if not len(na): return dict(label=label,n=len(m),n_active=0)
    return dict(label=label,n=int(len(m)),n_active=int(len(na)),
        sel_median=float((na.SI_median>=SI_CUT).mean()),
        med_SI=float(na.SI_median.median()),
        sel_worst=float((na.SI_worst>=SI_CUT).mean()),
        med_SI_worst=float(na.SI_worst.median()),
        indet=float((na.SI_class=="indeterminate").mean()))

def show(rows,title):
    print(f"\n{'='*94}\n{title}\n{'='*94}")
    print(f"{'stratum':38s}{'n':>7}{'active':>8}{'sel(med)':>10}{'medSI':>8}"
          f"{'sel(worst)':>12}{'medSIw':>9}{'indet':>8}")
    print("-"*94)
    for r in rows:
        if not r.get("n_active"):
            print(f"{r['label']:38s}{r['n']:>7}{0:>8}{'-':>10}{'-':>8}{'-':>12}{'-':>9}{'-':>8}")
            continue
        print(f"{r['label']:38s}{r['n']:>7}{r['n_active']:>8}{r['sel_median']:>10.0%}"
              f"{r['med_SI']:>8.1f}{r['sel_worst']:>12.0%}{r['med_SI_worst']:>9.1f}"
              f"{r['indet']:>8.0%}")

def main():
    tox=build_human(); fung=build_fungal()
    prim=(tox.endpoint_class=="direct_cytotox")&(tox.cell_class=="non_cancer")
    h_prim=collapse(tox,prim); h_all=collapse(tox,None)
    print(f"\nPRIMARY human endpoint (direct cytotoxicity, non-cancer cells): "
          f"{int(prim.sum())} records, {h_prim.std_smiles.nunique()} compounds")

    summ={}
    for hname,h in [("PRIMARY: direct cytotox, non-cancer",h_prim),
                    ("SENSITIVITY: all retained cytotox",h_all)]:
        rows=[]
        for org in sorted(fung.target_organism.unique()):
            rows.append(row(si_table(fung[fung.target_organism==org],h),org))
        show(rows,f"{hname} — per species, no best-of-six")
        summ[hname]={r["label"]:r for r in rows}

    print(f"\n{'#'*94}\n# human endpoint / cell-context sensitivity, C. auris only\n{'#'*94}")
    rows=[]
    for ep in ["direct_cytotox","growth_inhibition","ic50_cytotox"]:
        rows.append(row(si_table(fung[fung.target_organism==AURIS],
                    collapse(tox,tox.endpoint_class==ep)),f"endpoint: {ep}"))
    for cc in ["non_cancer","hepatic","cancer_panel"]:
        rows.append(row(si_table(fung[fung.target_organism==AURIS],
                    collapse(tox,tox.cell_class==cc)),f"cells: {cc}"))
    show(rows,"C. auris selectivity by human endpoint and cell context")
    summ["c_auris_sensitivity"]={r["label"]:r for r in rows}

    si_table(fung[fung.target_organism==AURIS],h_all).to_parquet(
        os.path.join(RES,"selectivity_v3_auris.parquet"),index=False)
    json.dump(summ,open(os.path.join(RES,"summary_v3.json"),"w"),indent=2,default=float)
    print("\nwrote results/selectivity_v3_auris.parquet, summary_v3.json")

if __name__=="__main__":
    main()
