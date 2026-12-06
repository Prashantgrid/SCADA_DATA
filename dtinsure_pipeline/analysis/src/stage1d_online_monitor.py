"""Retrospective sequential alarm with every calibration input confined to the initial 14 days."""
import json
from pathlib import Path
import numpy as np
import scada
import thermal
import monitor
import mission
import config as C

out = scada.ROOT / 'out'
d = scada.load()
T = scada.panel(d,'T'); idx=T.index; tv=T.values
P=scada.panel(d,'P',idx); status=scada.panel(d,'Status',idx)
mask=np.isfinite(tv)&status.isin(scada.ON_GRID).values&(P.fillna(0).values>2)
days=np.asarray((idx.normalize()-idx.normalize().min()).days,float)
reference=days<14
last=idx[np.flatnonzero(reference)[-1]]
rows=d[(d.Time<=last)&d.Status.isin(scada.ON_GRID)&(d.P>2)&(d.Pdc>0)]
c,_=thermal.fit_loss_model(rows.S.values,(rows.Pdc-rows.P).values)
L,_=scada.loss_panel(d,idx,c)
tau,cv=thermal.select_tau(tv[reference],L[reference],mask[reference],days[reference])
F=thermal.lowpass(L,tau)
_,th,be=thermal.fit_als(tv,F,mask&reference[:,None])
ud,resid=monitor.daily_residuals(tv,F,th,be,mask,days)
sd=float(np.nanstd(resid[ud<14],ddof=1))
Z=resid/sd
paths=np.zeros_like(Z);alarms={}
for k,sn in enumerate(T.columns):
    z=Z[:,k].copy();z[ud<14]=np.nan
    path,alarm=monitor.cusum(z,k=.5,h=5.)
    paths[:,k]=path
    alarms[sn]=None if alarm is None else str((idx[0].normalize()+__import__('pandas').Timedelta(days=int(ud[alarm]))).date())
result={'reference_days':14,'reference_end':str(last),'tau_min':int(tau),'training_cv':cv,
        'loss_coefficients':c.tolist(),'residual_scale':sd,'cusum_k':.5,'cusum_h':5.,
        'alarm_date':alarms,'calibration_uses_future_data':False,
        'interpretation':'Retrospective replay with fixed conventional thresholds; prospective detection performance is unmeasured.'}
# Recount rainflow cycles on each truncated record, so cycles closing later cannot enter an earlier rank.
def prefix_ranking(end_day):
    take=days<=end_day
    di=days[take].astype(int)
    nday=int(end_day)+1
    rates=[]
    for k in range(len(T.columns)):
        measured=np.isfinite(tv[take,k])
        valid=np.unique(di[measured])
        op=mask[take,k]|((np.nan_to_num(P.values[take,k])<=2)&(L[take,k]>0))
        if len(valid)==0:
            rates.append(np.full(3,np.nan))
            continue
        prof=mission.profile(tv[take,k],L[take,k],op,di,nday,C.MISSION['r_jh'][0])
        pm={key:C.MISSION[key][0] for key in ['b1','b2','n_cm','Ea_s','Ea_a']}
        damage=mission.damage(prof,pm,nday)
        rates.append(damage[:,valid].sum(axis=1)/len(valid))
    rates=np.array(rates)
    A=(rates/np.nanmedian(rates,axis=0))@np.array(C.MISSION['w'][0])
    order=np.argsort(-np.nan_to_num(A,nan=-np.inf))
    return {'condition_factors':{str(sn):(float(A[k]) if np.isfinite(A[k]) else None) for k,sn in enumerate(T.columns)},
            'ranks':{str(sn):(int(np.argsort(order)[k])+1 if np.isfinite(A[k]) else None) for k,sn in enumerate(T.columns)},
            'available_units':int(np.isfinite(A).sum()),
            'top_three':[str(T.columns[k]) for k in order[:3]],'last_day':int(end_day),
            'rainflow_recounted_on_truncated_record':True}
failure_sn=C.SITE['failed_sn']
alarm_days=int((__import__('pandas').Timestamp(alarms[failure_sn])-idx[0].normalize()).days)
result['ranking_at_alarm']=prefix_ranking(alarm_days)
result['ranking_first_14_days']=prefix_ranking(13)
(out/'monitor_online.json').write_text(json.dumps(result,indent=2))
np.savez_compressed(out/'monitor_online_arrays.npz',ud=ud,R=resid,Z=Z,cusum=paths)
print(json.dumps(result,indent=2))
