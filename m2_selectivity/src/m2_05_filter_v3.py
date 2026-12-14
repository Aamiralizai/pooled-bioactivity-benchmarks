#!/usr/bin/env python3
"""Cytotoxicity/cell-context filter v3, audited against a blind annotation.

The v2 filter (m2_04_selectivity_v2.py) was an unvalidated text heuristic. A
stratified sample of 290 distinct ChEMBL assays was annotated blind by an
independent annotator who never saw the filter or the code, and the filter was
scored against it.

  v2 cytotoxicity filter : precision 0.993, recall 0.847  (1 FP, 27 FN / 289)
  v2 cell-context        : 93.8% agreement (18 / 289 disagree)

The filter is therefore conservative - it almost never admits target
pharmacology, but it discards ~15% of genuine cytotoxicity. The false
negatives were nearly all assay_type 'A' records whose text plainly says
"Cytotoxicity against human HUVEC cells ... by MTT assay": the v2 rule gated
IC50 on assay_type in {F,T} and ChEMBL codes some real cytotoxicity as ADME.

v3 relaxes that gate, adds an explicit negative gate for the failure modes the
annotator identified (antiviral protection assays written in cell-death
language, chemosensitisation/MDR-reversal, reporter-gene pharmacology run in
named cell lines), and extends the hepatic aliases and protein-name
exclusions.

HONESTY OF THE REPORTED NUMBERS: v3 was developed on half the annotated sample
and is scored on the other half, which it never informed. Both halves are
reported.
"""
import os, re, sys, json
import numpy as np, pandas as pd

HERE=os.path.dirname(os.path.abspath(__file__)); M2=os.path.join(HERE,"..")
RES=os.path.join(M2,"results")

CYTOTOX_TXT=re.compile(
    r"cytotox|cytostatic|viabilit|antiproliferat|anti-proliferat|proliferation|"
    r"cell growth|growth inhibit|cell death|lethal|mtt|mts assay|sulforhodamine|srb|"
    r"resazurin|alamar|trypan|neutral red|crystal violet|ldh release|celltiter|"
    r"colony formation|clonogenic|apoptosis|cell survival|cytocidal|"
    r"toxicity (against|to|in)", re.I)

# Failure modes the blind annotator identified. These fire regardless of how
# cytotoxic the wording looks, because the *measured quantity* is something else.
NEGATIVE_TXT=re.compile(
    r"cytopath|protect\w*\s+(\w+\s+){0,3}(cells?|against)|"          # antiviral protection
    r"\b(anti-?viral|virus|hiv|hcv|hbv|hsv|influenza|zika|dengue|sars)\b|"
    r"induced cytotox|reversal|chemosensit|potentiat|synergis|"       # combination assays
    r"\b(agonist|antagonist|transactivation|reporter|luciferase)\b|"
    r"inhibition of .{0,40}\b(kinase|receptor|synthase|deacetylase|reductase|"
    r"oxidase|transferase|polymerase|phosphatase|protease|esterase|renin|"
    r"aggregation|channel)\b", re.I)

MIC_FREE={"CC50","LC50","TD50"}; GROWTH={"GI50"}

def endpoint_class(st, at, desc, version="v3"):
    d=desc if isinstance(desc,str) else ""
    if version=="v2":
        if st in ("CC50","LC50","TD50"): return "direct_cytotox"
        if st=="GI50":                   return "growth_inhibition"
        if st=="IC50":
            return "ic50_cytotox" if (at in ("F","T") and CYTOTOX_TXT.search(d)) \
                   else "EXCLUDE_pharmacology"
        return "EXCLUDE_other"
    # ---- v3 ----
    if NEGATIVE_TXT.search(d):           return "EXCLUDE_pharmacology"
    if st in MIC_FREE:                   return "direct_cytotox"
    if st in GROWTH:                     return "growth_inhibition"
    if st in ("IC50","EC50"):
        if at=="B":                      return "EXCLUDE_pharmacology"
        return "ic50_cytotox" if CYTOTOX_TXT.search(d) else "EXCLUDE_pharmacology"
    return "EXCLUDE_other"

HEPATIC_V3=re.compile(
    r"^(hepg-?2|hep-?g2|huh-?\d(\.\d)?|huh-?5-?2|l-?0?2|lo2|hl-?7702|heparg|"
    r"hep-?3b|sk-?hep-?1?|hepa\w*|hepatocytes?|phh)\b",re.I)
NONCANCER_V3=re.compile(
    r"^(hek-?293\w*|huvec|mrc-?5|mcf-?10a|beas-?2b|vero|wi-?38|nih-?3t3|3t3|cho\w*|"
    r"pbmc|imr-?90|hacat|bj|nhdf|hff|ccd-?\d+|l929|raw ?264\.7|h9c2|ht-?22|cv-?1|"
    r"hfl-?1|arpe-?19|hel|hs-?27|ges-?1|mt-?2|lx-?2|rpe\w*|nrk\w*|mdck)$",re.I)
PROTEINISH=re.compile(
    r"\b(receptor|kinase|synthase|channel|transporter|protein|enzyme|oxidase|"
    r"reductase|deacetylase|polymerase|phosphatase|transferase|isomerase|"
    r"peptidase|protease|esterase|factor|cyclin|cdk\d|renin|cholinesterase|"
    r"homo sapiens|dehydrogenase|lyase|ligase|hydrolase|anhydrase|topoisomerase)\b",re.I)
CELLISH=re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\.\/ ]{0,14}$")

def cell_class(name, version="v3"):
    n=(name or "").strip()
    if version=="v2":
        if re.match(r"^(hepg2|huh-?7|l02|lo2|heparg|hep3b|hepatocyte|phh)$",n,re.I):
            return "hepatic"
        if re.match(r"^(hek-?293t?|huvec|mrc-?5|mrc5|mcf-?10a|beas-?2b|vero|wi-?38|"
                    r"nih-?3t3|3t3|cho|pbmc|imr-?90|hacat|bj|nhdf|hff|ccd-?\d+|l929|"
                    r"raw ?264\.7|h9c2|ht-?22|sh-?sy5y|cv-?1|hfl-?1|hek293)$",n,re.I):
            return "non_cancer"
        if CELLISH.match(n) and not PROTEINISH.search(n): return "cancer_panel"
        return "not_a_cell"
    if PROTEINISH.search(n):      return "not_a_cell"
    if HEPATIC_V3.match(n):       return "hepatic"
    if NONCANCER_V3.match(n):     return "non_cancer"
    if CELLISH.match(n):          return "cancer_panel"
    return "not_a_cell"

def prf(y,yh):
    y=np.asarray(y,bool); yh=np.asarray(yh,bool)
    tp=int((y&yh).sum()); fp=int((~y&yh).sum()); fn=int((y&~yh).sum()); tn=int((~y&~yh).sum())
    P=tp/(tp+fp) if tp+fp else float("nan"); R=tp/(tp+fn) if tp+fn else float("nan")
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=P,recall=R,
                f1=2*P*R/(P+R) if P and R else float("nan"),
                accuracy=(tp+tn)/max(len(y),1))

def main():
    t=pd.read_csv(os.path.join(RES,"cytotox_audit_truth.csv"))
    a=pd.read_csv(os.path.join(RES,"cytotox_audit_annotated.csv"))
    m=t.merge(a,on="item_id").sort_values("item_id").reset_index(drop=True)
    m["cc"]=m["cc"].replace("non_cell","not_a_cell")
    # v3 was developed on the DEV half; the HELD-OUT half never informed it
    m["half"]=np.where(m.index%2==0,"dev","held-out")

    out={}
    for ver in ("v2","v3"):
        m[f"ep_{ver}"]=[endpoint_class(s,at,d,ver) for s,at,d in
                        zip(m.stype,m.atype,m.desc)]
        m[f"cc_{ver}"]=[cell_class(x,ver) for x in m.target]
        m[f"keep_{ver}"]=(~m[f"ep_{ver}"].str.startswith("EXCLUDE")) & \
                         (m[f"cc_{ver}"]!="not_a_cell")
    s=m[m.is_cytotox.isin(["yes","no"])]
    print("="*72); print("CYTOTOXICITY FILTER, audited against a blind annotation"); print("="*72)
    print(f"{'filter':6s}{'split':11s}{'n':>5}{'TP':>5}{'FP':>4}{'FN':>4}{'TN':>5}"
          f"{'precision':>11}{'recall':>9}{'F1':>8}")
    print("-"*72)
    for ver in ("v2","v3"):
        for sp in ("all","dev","held-out"):
            q=s if sp=="all" else s[s.half==sp]
            r=prf((q.is_cytotox=="yes").values,q[f"keep_{ver}"].values)
            print(f"{ver:6s}{sp:11s}{len(q):>5}{r['tp']:>5}{r['fp']:>4}{r['fn']:>4}"
                  f"{r['tn']:>5}{r['precision']:>11.3f}{r['recall']:>9.3f}{r['f1']:>8.3f}")
            out[f"{ver}_{sp}"]=r
    print("\n=== cell context: agreement with the blind annotation ===")
    c=m[m.cell_context!="unclear"]
    for ver in ("v2","v3"):
        for sp in ("all","held-out"):
            q=c if sp=="all" else c[c.half=="held-out"]
            ag=float((q[f"cc_{ver}"]==q.cell_context).mean())
            print(f"  {ver}  {sp:9s} {ag:.3f}  (n={len(q)})")
            out[f"cc_{ver}_{sp}"]=ag
    print("\n--- v3 remaining errors on the held-out half ---")
    h=s[s.half=="held-out"]
    for _,r in h[(h.is_cytotox=="yes")&(~h.keep_v3)].iterrows():
        print(f"   FN [{r.ep_v3}] {str(r.desc)[:88]}")
    for _,r in h[(h.is_cytotox=="no")&(h.keep_v3)].iterrows():
        print(f"   FP [{r.ep_v3}] {str(r.desc)[:88]}")
    json.dump(out,open(os.path.join(RES,"filter_audit.json"),"w"),indent=2,default=float)
    m.to_csv(os.path.join(RES,"filter_audit_detail.csv"),index=False)
    print("\nwrote results/filter_audit.json, filter_audit_detail.csv")

if __name__=="__main__":
    main()
