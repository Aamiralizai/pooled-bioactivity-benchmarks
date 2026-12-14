#!/usr/bin/env python3
"""M3 step 2 - harmonise every downloaded matrix into one compendium.

Two traps handled explicitly:
  1. GEO filenames lie about their delimiter (a .csv.gz that is tab-separated).
     We sniff the delimiter from the header instead of trusting the extension.
  2. C. auris studies use strain-specific locus-tag namespaces (B9J08 = B8441,
     CJI97 = B11221, ...). Only same-namespace series can be merged directly;
     the rest are reported, not silently dropped.
"""
import gzip, json, os, re, sys, io
import numpy as np, pandas as pd

HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(HERE,"..","data"); MAT=os.path.join(DATA,"matrices"); META=os.path.join(DATA,"metadata")
OUT=os.path.join(DATA,"compendium"); os.makedirs(OUT,exist_ok=True)

def sniff(path):
    op=gzip.open if path.endswith(".gz") else open
    with op(path,"rt",errors="ignore") as fh:
        head=fh.readline()
    return "\t" if head.count("\t")>=head.count(",") else ","

def load_matrix(path):
    try:
        if path.endswith((".xlsx",".xls")):
            df=pd.read_excel(path,index_col=0)
        else:
            df=pd.read_csv(path,sep=sniff(path),index_col=0,low_memory=False)
    except Exception as e:
        return None,f"unreadable: {type(e).__name__}"
    df.index=[str(i).strip().strip('"').strip("'") for i in df.index]
    df=df[~df.index.duplicated(keep="first")]
    num=df.select_dtypes("number")
    num=num.loc[:,~num.columns.astype(str).str.contains(
        "length|start|end|strand|chr|biotype|width",case=False,regex=True)]
    # Trailing delimiters in a GEO matrix make pandas invent "Unnamed: N"
    # columns that are entirely empty. They are not samples. Seven of these
    # from GSE267057 were counted in an earlier version of the compendium.
    num=num.loc[:,~num.columns.astype(str).str.match(r"^Unnamed:\s*\d+$")]
    num=num.loc[:,num.notna().any(axis=0)]
    if num.shape[1]==0: return None,"no numeric sample columns"
    return num,None

def namespace(idx):
    m=[re.match(r'^([A-Za-z0-9]+)_\d+$',str(i)) for i in idx[:400]]
    pref=[x.group(1) for x in m if x]
    if not pref: return "OTHER"
    return pd.Series(pref).mode().iloc[0]

def parse_metadata(gse):
    import glob as _g
    paths=sorted(_g.glob(os.path.join(META,f"{gse}*series_matrix.txt.gz")))
    if not paths: return None
    out=[]
    for p in paths:
        d=_parse_one(p,gse)
        if d is not None: out.append(d)
    return pd.concat(out,ignore_index=True) if out else None

def _parse_one(p,gse):
    fields={}
    try:
        with gzip.open(p,"rt",errors="ignore") as fh:
            for line in fh:
                if line.startswith("!series_matrix_table_begin"): break
                if line.startswith("!Sample_"):
                    key=line.split("\t")[0].strip("!").strip()
                    vals=re.findall(r'"([^"]*)"',line)
                    if vals: fields.setdefault(key,[]).append(vals)
    except Exception: return None
    if "Sample_geo_accession" not in fields: return None
    gsm=fields["Sample_geo_accession"][0]
    rows=[{"gsm":g,"gse":gse} for g in gsm]
    for k,blocks in fields.items():
        if k in ("Sample_geo_accession",): continue
        for bi,vals in enumerate(blocks):
            if len(vals)!=len(gsm): continue
            col=k.replace("Sample_","")+("" if len(blocks)==1 else f"_{bi+1}")
            for i,v in enumerate(rows): v[col]=vals[i]
    return pd.DataFrame(rows)

def main():
    manifest=json.load(open(os.path.join(DATA,"manifest.json")))
    loaded=[]; report=[]
    for m in manifest:
        for f in m["expr_files"]:
            p=os.path.join(MAT,f)
            if not os.path.exists(p): continue
            df,err=load_matrix(p)
            if df is None:
                report.append(dict(gse=m["gse"],file=f,status=err,genes=0,samples=0)); continue
            ns=namespace(df.index)
            loaded.append(dict(gse=m["gse"],file=f,df=df,ns=ns))
            report.append(dict(gse=m["gse"],file=f,status="ok",genes=df.shape[0],
                               samples=df.shape[1],namespace=ns))
    rep=pd.DataFrame(report)
    rep.to_csv(os.path.join(OUT,"load_report.csv"),index=False)
    print("=== matrices loaded ===")
    print(rep.to_string(index=False,max_colwidth=42))

    ok=[l for l in loaded if l["ns"]!="OTHER"]
    ns_counts=pd.Series([l["ns"] for l in ok]).value_counts()
    print(f"\nnamespaces: {ns_counts.to_dict()}")
    if ns_counts.empty: sys.exit("no usable matrices")
    main_ns=ns_counts.index[0]
    keep=[l for l in ok if l["ns"]==main_ns]
    print(f"building compendium on '{main_ns}' ({len(keep)} matrices)")

    # one matrix per GSE (prefer the widest)
    best={}
    for l in keep:
        if l["gse"] not in best or l["df"].shape[1]>best[l["gse"]]["df"].shape[1]:
            best[l["gse"]]=l
    keep=list(best.values())

    common=set.intersection(*[set(l["df"].index) for l in keep])
    print(f"genes common to all {len(keep)} series: {len(common)}")
    genes=sorted(common)
    blocks=[]; smeta=[]
    for l in keep:
        d=l["df"].loc[genes].copy()
        d.columns=[f"{l['gse']}|{c}" for c in d.columns]
        blocks.append(d)
        for c in d.columns:
            smeta.append(dict(sample=c,gse=l["gse"],orig_column=c.split("|",1)[1]))
    X=pd.concat(blocks,axis=1)
    meta=pd.DataFrame(smeta)
    print(f"compendium: {X.shape[0]} genes x {X.shape[1]} samples from {len(keep)} studies")

    # attach GEO sample metadata where column order permits
    metas=[]
    for g in meta["gse"].unique():
        md=parse_metadata(g)
        if md is not None: metas.append(md)
    gm=pd.concat(metas,ignore_index=True) if metas else pd.DataFrame()
    gm.to_csv(os.path.join(OUT,"geo_sample_metadata.csv"),index=False)
    X.to_parquet(os.path.join(OUT,"counts.parquet"))
    meta.to_csv(os.path.join(OUT,"samples.csv"),index=False)
    print(f"\nwrote counts.parquet, samples.csv, geo_sample_metadata.csv ({len(gm)} GEO sample records)")

if __name__=="__main__":
    main()
