#!/usr/bin/env python3
"""Uncertainty on the 'pooling stops helping' threshold.

Module 12 reports zero-crossings of 0.832, 0.834 and 0.785 and a mean of 0.817.
Three digits on a quantity estimated from 17 deliberately constructed
configurations of ONE benchmark is overprecision, and the configurations are
not independent: they share compounds, folds, donor pool and endpoint source.

This bootstraps the whole crossing estimate. Two resampling schemes:

  configuration bootstrap  resample configurations within each lever
  lever bootstrap          resample the three levers themselves

The second is the honest one for "is this a general threshold?" and it has
three units, so its interval is wide by construction. That is the point.
"""
import os, json
import numpy as np
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")
L=json.load(open(os.path.join(RES,"headroom_levers.json")))
KEYS=["lever1","lever2","lever3"]; NB=20000

def pts(k):
    keep=~np.array(L[k]["degenerate"])
    return np.array(L[k]["base_sh"])[keep], np.array(L[k]["delta_sh"])[keep]

def crossing(b,d):
    if len(b)<3 or np.ptp(b)<1e-6: return np.nan
    sl,ic=np.polyfit(b,d,1)
    return np.nan if abs(sl)<1e-9 else -ic/sl

obs={k:crossing(*pts(k)) for k in KEYS}
allb=np.concatenate([pts(k)[0] for k in KEYS]); alld=np.concatenate([pts(k)[1] for k in KEYS])
obs_pool=crossing(allb,alld); obs_mean=float(np.mean(list(obs.values())))
print("observed crossings :",{k:round(v,3) for k,v in obs.items()})
print(f"mean of three      : {obs_mean:.3f}")
print(f"pooled regression  : {obs_pool:.3f}\n")

rng=np.random.default_rng(0)
# --- scheme 1: resample configurations within each lever -------------------
bs_mean=[]; bs_pool=[]
for _ in range(NB):
    cs=[]; B=[]; D=[]
    for k in KEYS:
        b,d=pts(k); i=rng.integers(0,len(b),len(b))
        c=crossing(b[i],d[i])
        if np.isfinite(c): cs.append(c)
        B.append(b[i]); D.append(d[i])
    if cs: bs_mean.append(np.mean(cs))
    c=crossing(np.concatenate(B),np.concatenate(D))
    if np.isfinite(c): bs_pool.append(c)
ci_mean=np.percentile(bs_mean,[2.5,97.5]); ci_pool=np.percentile(bs_pool,[2.5,97.5])

# --- scheme 2: resample the three levers -----------------------------------
bs_lev=[]
for _ in range(NB):
    ks=[KEYS[i] for i in rng.integers(0,3,3)]
    cs=[obs[k] for k in ks]
    bs_lev.append(np.mean(cs))
ci_lev=np.percentile(bs_lev,[2.5,97.5])

print("=== bootstrap 95% CI for the baseline AUC at which pooling stops helping ===")
print(f"  configuration bootstrap, mean of three levers : "
      f"{obs_mean:.2f}  [{ci_mean[0]:.2f}, {ci_mean[1]:.2f}]")
print(f"  configuration bootstrap, pooled regression    : "
      f"{obs_pool:.2f}  [{ci_pool[0]:.2f}, {ci_pool[1]:.2f}]")
print(f"  LEVER bootstrap (n = 3 units)                 : "
      f"{obs_mean:.2f}  [{ci_lev[0]:.2f}, {ci_lev[1]:.2f}]")
w=ci_lev[1]-ci_lev[0]
print(f"\n  The lever bootstrap spans {w:.3f} AUC on three units. Reporting the")
print(f"  crossing to three decimals is not supportable; '{obs_mean:.1f}' is.")

# --- slope, the quantity that actually carries the claim -------------------
sl_obs=np.polyfit(allb,alld,1)[0]
bs_sl=[]
for _ in range(NB):
    B=[];D=[]
    for k in KEYS:
        b,d=pts(k); i=rng.integers(0,len(b),len(b)); B.append(b[i]); D.append(d[i])
    B=np.concatenate(B); D=np.concatenate(D)
    if np.ptp(B)>1e-6: bs_sl.append(np.polyfit(B,D,1)[0])
ci_sl=np.percentile(bs_sl,[2.5,97.5])
print(f"\n  pooled slope Δ per unit baseline AUC : {sl_obs:+.2f} "
      f"[{ci_sl[0]:+.2f}, {ci_sl[1]:+.2f}]   (excludes 0: {ci_sl[1]<0})")

json.dump(dict(observed={k:float(v) for k,v in obs.items()},
               mean=obs_mean,pooled=float(obs_pool),
               ci_config_mean=[float(x) for x in ci_mean],
               ci_config_pooled=[float(x) for x in ci_pool],
               ci_lever=[float(x) for x in ci_lev],
               slope=float(sl_obs),ci_slope=[float(x) for x in ci_sl]),
          open(os.path.join(RES,"threshold_ci.json"),"w"),indent=2)
print("\nwrote results/threshold_ci.json")
