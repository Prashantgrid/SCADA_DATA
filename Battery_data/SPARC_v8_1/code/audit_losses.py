"""Year-eight SPARC decomposition and independent deductible sensitivity.

Run inside code with Python 3.10+. Requires the prepared input files.
By default rebuilds physics in memory. --selection also repeats the experiment
with continuous claim probabilities. All CSV amounts are in EUR.
"""
import argparse
from dataclasses import replace
from itertools import permutations
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import betaincc, ndtr
from scipy.integrate import quad_vec
import run_v8 as v
from sparc.hazards import severity_score, tier_weights
from sparc.params import CAUSES
from sparc.loss import outage_lognormal

HERE = Path(__file__).resolve().parent
OUT = HERE / 'audit'
KS = [v.N_PERIODS - 2, v.N_PERIODS - 1]
BASES = ('gross','grid25','continuous25')

def save(name, rows):
    with (OUT/name).open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def continuous(p,d=25.0):
    """Mean payment (kEUR) and probability conditional on cause and tier.
    Integrate over standard-normal outage innovations, using the survival
    and truncated first moment of beta damage conditional on the outage.
    Treat the full-damage atom analytically. Same independence as loss.py.
    """
    l=p.loss
    mu, sigma=outage_lognormal(l)
    V=p.insured_values_keur()[:,None]
    a,b=[np.array(t)[:,None] for t in (l.beta_a,l.beta_b)]
    w=np.minimum(np.outer(l.p_tot0,l.tier_tot_mult),l.p_tot_cap)
    med=np.exp(mu)*p.unit_power_mw*l.revenue_eur_mwh/1e3*np.array(l.tier_out_mult)[None,:]
    mean=med*np.exp(sigma**2/2)
    k=d-V
    z=np.log(np.maximum(k,1e-100)/med)/sigma
    atom=np.where(k>0,ndtr(-z),1.0)
    excess=mean*ndtr(sigma-z)-k*atom
    def integrand(x):
        cutoff=d-med*np.exp(sigma*x)
        y=np.clip(cutoff/V,0,1)
        prob=betaincc(a,b,y)
        partial=V*a/(a+b)*betaincc(a+1,b,y)-cutoff*prob
        return np.stack((partial,prob))*np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    mix,err=quad_vec(integrand,-12,12,epsabs=1e-11,epsrel=1e-11)
    assert err<1e-7
    return (1-w)*mix[0]+w*excess,(1-w)*mix[1]+w*atom

def weights(e,r):
    assert np.max(r.p_u)*np.max(e.shock.z)<1
    return np.einsum('s,cs,st->ct',r.p_u,r.w,r.tier_w)*e.shock.mean*e.params.loss.units_per_section

def as_eur(w,means):
    return 1000*(w*means).sum(axis=1)

def row(law,case,method,basis,values):
    return dict(law=law,case=case,tariff=method,basis=basis,
                total=values.sum(),**dict(zip(CAUSES,values)))

def simulate_law(p,inputs):
    _,steady=v.make_fleet_engine(p,inputs)
    return {**steady,**{name:v.simulate(sc,p,inputs) for name,sc in v.SCN.items()}}

def paths(e,base,other,means):
    """Exact Shapley allocation over three groups for a matched scenario pair.
    Replace inputs to the loss function, holding the fleet calibration fixed.
    The hybrid states are accounting devices, not physical counterfactuals.
    """
    groups=['battery_state','converter_state','remaining_inputs']
    vals={}
    for mask in range(8):
        b=other if mask&1 else base
        p=other if mask&2 else base
        all_other=other if mask&4 else base
        ph=replace(all_other,H_bat=b.H_bat,H_pcs=p.H_pcs)
        w=sum(weights(e,e.cond_rates(ph,k)) for k in KS)
        vals[mask]=np.array([as_eur(w,m).sum() for m in means])
    contrib=np.zeros((3,len(means)))
    for order in permutations(range(3)):
        u=0
        for g in order:
            new=u|1<<g
            contrib[g]+=(vals[new]-vals[u])/6
            u=new
    diff=vals[7]-vals[0]
    assert np.max(abs(diff-contrib.sum(axis=0)))<1e-7
    return [dict(section_change=diff[j],**dict(zip(groups,contrib[:,j]))) for j in range(len(means))]

def selection(keep,prob):
    # The published code builds a deductible table for every gamma. Replace
    # only the payment probabilities used by expected_counts. Restore on exit.
    old=v.deductible_engine
    def with_prob(e,d):
        assert d==25.0
        return replace(e,sev=replace(e.sev,p_pay=prob))
    v.deductible_engine=with_prob
    try:
        mus=[]; mg=[]
        for law in v.LAWS:
            eng,ph=keep[law]
            steady={n:ph[n] for n in v.FLEET_DUTIES}
            mus.append(v.expected_counts(eng,steady,True))
            mg.append(v.counts_free_gamma(eng,steady,v.GAMMAS,True))
        return v.law_selection(mus,(eng.shock.z,eng.shock.w),mus_g=mg,reps=300)
    finally:
        v.deductible_engine=old

def sensitivity(eng,phys,means):
    """For battery repair size only, use the battery index instead of the
    worse of battery and converter. Hold all frequencies and other sizes fixed.
    The control and BOS hazard links to the maximum remain in effect.
    """
    for case,ph in phys.items():
        w=sum(weights(eng,eng.cond_rates(ph,k)) for k in KS)
        alt=w.copy()
        alt[0]=0
        for k in KS:
            rt=eng.cond_rates(ph,k)
            tiers=tier_weights(severity_score(ph.H_bat[k],ph.T_max[k-2],eng.params.loss))
            alt[0]+=weights(eng,replace(rt,tier_w=tiers))[0]
        for basis,m in zip(BASES,means):
            yield dict(case=case,basis=basis,original=as_eur(w,m).sum(),battery_only_severity=as_eur(alt,m).sum())

def main(builder=simulate_law,do_selection=False):
    OUT.mkdir(exist_ok=True)
    ref=json.loads((HERE/'results_v8/main.json').read_text()) if (HERE/'results_v8/main.json').exists() else None
    p0=v.Params()
    inp=v.Inputs(p0)
    results=[]; gaps=[]; drivers=[]; layouts=[]; keep={}; checks=[]; ex=[]; sensitivities=[]
    for law in v.LAWS:
        p=v.law_params(p0,law)
        phys=builder(p,inp)
        phys['Preventive-NoCredit']=replace(phys['Preventive'],m=np.ones_like(phys['Preventive'].m))
        steady={n:phys[n] for n in v.FLEET_DUTIES}
        e,_=v.make_fleet_engine(p,inp,fleet=steady)
        keep[law]=(e,phys)
        cells=v.cell_tables(e,steady)
        paid=v.deductible_engine(e,25).sev
        cm,cp=continuous(p)
        means=[e.sev.mean,paid.mean,cm]
        sensitivities.extend(dict(law=law,**row_) for row_ in sensitivity(e,phys,means))
        if law=='load':
            r=e.cond_rates(steady['Combined'],KS[0])
            ix=int(np.argsort(r.p_f)[len(r.p_f)//2])
            for name,m,prob in zip(BASES,means,[np.ones_like(cp),paid.p_pay,cp]):
                for i,c in enumerate(CAUSES):
                    ex.append(dict(section=ix,cause=c,basis=name,claim_mean_eur=1000*m[i]@r.tier_w[ix],
                                   payment_probability=prob[i]@r.tier_w[ix]))
        for nm,ph in phys.items():
            wh=v.wear_history(steady,nm,p.aging.hpcs_scale)
            rates=[v.tariff_rates(e,cells,nm,ph,k,wh) for k in KS]
            group={t:sum(weights(e,r[t]) for r in rates) for t in rates[0]}
            for basis,m in zip(BASES,means):
                sec=as_eur(group['section'],m)
                for t,w in group.items():
                    a=as_eur(w,m)
                    results.append(row(law,nm,t,basis,a))
                    if t!='section':
                        gaps.append({**row(law,nm,t,basis,sec-a),'section_total':sum(sec)})
                    if ref and basis!='continuous25':
                        data=ref['ladder'][law][nm]
                        orig=data['EL_by_year']['8'][t] if basis=='gross' else data['year8_EL_d25'][t]
                        checks.append(abs(a.sum()-orig*1000))
            if '>' in nm or nm.startswith('Q') or nm=='Defect-NoAction':
                start=v.duty_in_period(nm,KS[0])
                for basis,d in zip(BASES,paths(e,steady[start],ph,means)):
                    drivers.append(dict(law=law,case=nm,base=start,basis=basis,**d))
        # Compare section-sized converters to the default four modules.
        one=replace(p,loss=replace(p.loss,units_per_section=1))
        m1=[v.section_pcs_severity(e,d).mean for d in (0,25)]+[continuous(one)[0]]
        for nm in ['Combined','Q0.9']:
            w_units=np.zeros((4,4)); w_sec=np.zeros_like(w_units)
            for k in KS:
                r=e.cond_rates(phys[nm],k)
                h=r.h.copy(); h[1]=0
                w_units+=weights(e,v.rates_from_h(h,r.tier_w,p))
                w_sec[1]+=e.shock.mean*(-np.expm1(-.5*r.h[1]))@r.tier_w
            for basis,m,ms in zip(BASES,means,m1):
                a=as_eur(w_units,m)+as_eur(w_sec,ms)
                layouts.append(row(law,nm,'one_converter',basis,a))
                if ref and basis!='continuous25':
                    orig=ref['reactive'][law]['section_converter_d'+('0' if basis=='gross' else '25')][nm]
                    checks.append(abs(a.sum()-1000*orig))
        print(law,'done',flush=True)
    if checks:
        print('Checked',len(checks),'totals. Max discrepancy in EUR:',max(checks),flush=True)
        assert max(checks)<1e-4
    save('year8_by_cause.csv',results)
    save('year8_gaps_by_cause.csv',gaps)
    save('year8_state_drivers.csv',drivers)
    save('one_converter.csv',layouts)
    save('worked_claims.csv',ex)
    save('battery_severity_check.csv',sensitivities)
    if do_selection:
        for label,pr in [('grid25',paid.p_pay),('continuous25',cp)]:
            out=selection(keep,pr)
            if ref and label=='grid25':
                assert json.loads(json.dumps(out))==ref['law_selection']['paid_d25']
            (OUT/('selection_'+label+'.json')).write_text(json.dumps(out,indent=2)+'\n')
            print(label,out['free level and gamma']['right law'][1000],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selection',action='store_true')
    main(do_selection=ap.parse_args().selection)
