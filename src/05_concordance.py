#!/usr/bin/env python3
"""How transferable is antifungal activity across species?

For compounds measured in BOTH C. auris and another species, measure label
agreement and pMIC correlation. This sets the empirical ceiling on what any
cross-species transfer model can achieve, independent of algorithm.
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
os.makedirs(RES,exist_ok=True)
AURIS="Candidozyma auris"

def main():
    a=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    au=a[a["target_organism"]==AURIS][["std_smiles","active","pmic_median"]].rename(
        columns={"active":"active_auris","pmic_median":"pmic_auris"})
    rows=[]
    for org,g in a[a["target_organism"]!=AURIS].groupby("target_organism"):
        g=g[["std_smiles","active","pmic_median"]].rename(
            columns={"active":"active_o","pmic_median":"pmic_o"})
        m=au.merge(g,on="std_smiles",how="inner")
        if len(m)<20: 
            rows.append(dict(species=org,n_shared=len(m),agreement=np.nan,
                             spearman=np.nan,sens=np.nan,spec=np.nan)); continue
        agree=float((m["active_auris"]==m["active_o"]).mean())
        rho=float(spearmanr(m["pmic_auris"],m["pmic_o"]).statistic)
        # if we used "active in other species" as a direct predictor of auris:
        tp=int(((m.active_o==1)&(m.active_auris==1)).sum()); fp=int(((m.active_o==1)&(m.active_auris==0)).sum())
        fn=int(((m.active_o==0)&(m.active_auris==1)).sum()); tn=int(((m.active_o==0)&(m.active_auris==0)).sum())
        sens=tp/(tp+fn) if tp+fn else np.nan; spec=tn/(tn+fp) if tn+fp else np.nan
        ppv=tp/(tp+fp) if tp+fp else np.nan
        rows.append(dict(species=org,n_shared=len(m),agreement=agree,spearman=rho,
                         sens=sens,spec=spec,ppv=ppv,
                         auris_pos=float(m.active_auris.mean()),
                         other_pos=float(m.active_o.mean())))
    df=pd.DataFrame(rows).sort_values("n_shared",ascending=False)
    pd.set_option("display.width",160)
    print("\n=== Cross-species concordance with C. auris (shared compounds) ===")
    print(df.round(3).to_string(index=False))
    df.to_csv(os.path.join(RES,"concordance.csv"),index=False)
    print("\nwrote results/concordance.csv")

if __name__=="__main__":
    main()
