#!/usr/bin/env python3
"""M3 step 1 - discover and download every public C. auris expression dataset.

Queries GEO for all C. auris Series, downloads (a) supplementary processed
expression matrices and (b) series-matrix files carrying sample metadata.
Everything is cached; re-running skips completed downloads.
"""
import json, os, re, sys, time
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests

E="https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(HERE,"..","data")
MAT=os.path.join(DATA,"matrices"); META=os.path.join(DATA,"metadata")
for d in (DATA,MAT,META): os.makedirs(d,exist_ok=True)

TERM='("Candida auris"[Organism] OR "Candidozyma auris"[Organism]) AND "gse"[Filter]'
EXPR=re.compile(r'count|fpkm|tpm|rpkm|expression|matrix|deseq|normali',re.I)

def eget(path,**params):
    for i in range(4):
        try:
            r=requests.get(f"{E}/{path}",params={**params,"retmode":"json"},timeout=120)
            if r.ok: return r.json()
        except Exception: pass
        time.sleep(2*(i+1))
    raise RuntimeError(f"NCBI request failed after retries: {path}")

def discover():
    cache=os.path.join(DATA,"geo_series.json")
    if os.path.exists(cache): return json.load(open(cache))
    s=eget("esearch.fcgi",db="gds",term=TERM,retmax=200)
    ids=s.get("esearchresult",{}).get("idlist",[])
    out=[]
    for i in range(0,len(ids),50):
        x=eget("esummary.fcgi",db="gds",id=",".join(ids[i:i+50]))
        for k,v in x.get("result",{}).items():
            if k=="uids": continue
            acc=v.get("accession","")
            if acc.startswith("GSE"):
                out.append(dict(gse=acc,n=int(v.get("n_samples") or 0),
                                title=v.get("title",""),gdstype=v.get("gdstype","")))
        time.sleep(0.34)
    out={d["gse"]:d for d in out}; out=list(out.values())
    if not out: raise RuntimeError("No GEO series found; discovery cache was not written")
    json.dump(out,open(cache,"w"),indent=1)
    return out

def ftp_dir(gse,sub):
    pre=re.sub(r'\d{3}$','nnn',gse)
    url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pre}/{gse}/{sub}/"
    for attempt in range(4):
        try:
            with requests.get(url, timeout=60) as response:
                if response.status_code == 404:
                    return url, []
                response.raise_for_status()
                return url, [f for f in re.findall(r'href="([^"]+)"', response.text)
                             if not f.startswith("/") and f != "filelist.txt"]
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def fetch(url, dest):
    path = Path(dest)
    if path.is_file() and path.stat().st_size:
        return True
    for attempt in range(4):
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            pending = Path(file.name)
        try:
            with requests.get(url, timeout=300, stream=True) as response:
                if response.status_code == 404:
                    return False
                response.raise_for_status()
                with pending.open("wb") as output:
                    for chunk in response.iter_content(1 << 16):
                        output.write(chunk)
            if not pending.stat().st_size:
                raise OSError(f"Empty download: {url}")
            pending.replace(path)
            return True
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
        finally:
            pending.unlink(missing_ok=True)


def main():
    series=discover()
    print(f"GEO Series found: {len(series)}   total samples: {sum(s['n'] for s in series)}")
    manifest=[]
    for s in sorted(series,key=lambda d:-d["n"]):
        gse=s["gse"]
        base,files=ftp_dir(gse,"suppl")
        expr=[f for f in files if EXPR.search(f)]
        got=[]
        for f in expr[:3]:
            if fetch(base+f, os.path.join(MAT,f)): got.append(f)
        # large series split their series-matrix across several per-platform files
        mbase,mfiles=ftp_dir(gse,"matrix")
        mfiles=[f for f in mfiles if f.endswith("series_matrix.txt.gz")] or [f"{gse}_series_matrix.txt.gz"]
        sm=any([fetch(mbase+f, os.path.join(META,f)) for f in mfiles])
        manifest.append(dict(**s,expr_files=got,has_metadata=bool(sm)))
        print(f"  {gse:12s} n={s['n']:>4}  matrices={len(got)}  meta={'y' if sm else 'n'}  {s['title'][:44]}",flush=True)
        time.sleep(0.2)
    json.dump(manifest,open(os.path.join(DATA,"manifest.json"),"w"),indent=1)
    ok=[m for m in manifest if m["expr_files"]]
    print(f"\nseries with expression matrices: {len(ok)}   samples: {sum(m['n'] for m in ok)}")
    print(f"wrote {os.path.join(DATA,'manifest.json')}")

if __name__=="__main__":
    main()
