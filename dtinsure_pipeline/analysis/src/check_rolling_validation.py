"""Chronological rolling checks with tuning confined to each training window."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scada,thermal
ROOT=Path(__file__).resolve().parents[1]
d=scada.load()
T=scada.panel(d,'T');idx=T.index;Tv=T.values
P=scada.panel(d,'P',idx);St=scada.panel(d,'Status',idx)
mask=np.isfinite(Tv)&St.isin(scada.ON_GRID).values&(P.fillna(0).values>2)
days=np.asarray((idx.normalize()-idx.normalize().min()).days,float)
keep=np.asarray(T.columns)!='ES2230160780'
out=[]
for d0 in (8,14,20,26):
    sel=days<=d0
    train=mask&sel[:,None]
    test=mask&((days>d0)&(days<=d0+6))[:,None]
    rows=d[d.Time<=idx[np.flatnonzero(sel)[-1]]]
    rows=rows[rows.Status.isin(scada.ON_GRID)&(rows.P>2)&(rows.Pdc>0)]
    c,_=thermal.fit_loss_model(rows.S.values,(rows.Pdc-rows.P).values)
    L,_=scada.loss_panel(d,idx,c)
    tau,cv=thermal.select_tau(Tv[sel],L[sel],mask[sel],days[sel])
    F=thermal.lowpass(L,tau)
    _,th,be=thermal.fit_als(Tv,F,train);ev=thermal.evaluate(Tv,F,th,be,test)
    Z=np.zeros_like(F);_,th0,_=thermal.fit_als(Tv,Z,train);ev0=thermal.evaluate(Tv,Z,th0,np.zeros(len(T.columns)),test)
    rec=dict(origin_day=d0,tau_min=tau,rmse=ev['rmse'],benchmark_rmse=ev0['rmse'],
             rmse_excl_drift=float(np.sqrt(np.nanmean(ev['err'][:,keep]**2))),
             benchmark_rmse_excl_drift=float(np.sqrt(np.nanmean(ev0['err'][:,keep]**2))))
    out.append(rec);print(rec,flush=True)
(ROOT/'out/rolling_validation.json').write_text(json.dumps(out,indent=2))
