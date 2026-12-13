"""Reconcile the SPARC year-eight audit tables without rerunning physics."""
from pathlib import Path
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent/'audit'
C=['Battery','PCS','Controls','BOS']
x,g,s,one,alt=[pd.read_csv(D/(f+'.csv')) for f in ('year8_by_cause','year8_gaps_by_cause',
    'year8_state_drivers','one_converter','battery_severity_check')]
for z in [x,g,one]:
    np.testing.assert_allclose(z[C].sum(axis=1),z.total,atol=1e-6)
np.testing.assert_allclose(s.iloc[:,-3:].sum(axis=1),s.section_change,atol=1e-6)
assert len(x)==3*3*(16*6+2*2)
summary=[]
for (law,basis,tariff),z in g[g.case.str.contains('>')].groupby(['law','basis','tariff']):
    assert len(z)==6
    delta=z.total/z.section_total
    parts=100*z[C].mul(np.sign(delta)/z.section_total,axis=0).mean()
    mae=100*delta.abs().mean()
    np.testing.assert_allclose(parts.sum(),mae,atol=1e-9)
    summary.append(dict(law=law,basis=basis,tariff=tariff,mean_abs_gap_pct=mae,**parts.to_dict()))
out=pd.DataFrame(summary)
out.to_csv(D/'switch_gap_points.csv',index=False,float_format='%.8f')
print(out[(out.law=='load')&(out.tariff.isin(['age','duty','history']))].round(3).to_string(index=False))
def increment(frame,law,basis,metric):
    a=frame[(frame.law==law)&(frame.basis==basis)].set_index('case')
    return a.loc['Q0.9',metric]-a.loc['Combined',metric]
shares=[]
for law in ['load','thermal','cycling']:
    for layout,tab,metric in [('four_modules',alt,'original'),('one_converter',one,'total'),
                              ('four_modules_battery_own_severity',alt,'battery_only_severity')]:
        gross=increment(tab,law,'gross',metric)
        for basis in ['grid25','continuous25']:
            paid=increment(tab,law,basis,metric)
            shares.append(dict(law=law,layout=layout,payment=basis,extra_gross_eur=gross,
                               extra_paid_eur=paid,paid_pct=100*paid/gross))
reactive=pd.DataFrame(shares)
reactive.to_csv(D/'reactive_cost_sharing.csv',index=False,float_format='%.8f')
print(reactive[reactive.law=='load'].round(3).to_string(index=False))
