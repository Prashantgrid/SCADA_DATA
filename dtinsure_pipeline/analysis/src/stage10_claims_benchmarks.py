"""Finite-claims Poisson-rating comparison on the calibrated synthetic portfolio.

All eight risk processes have the same mean failure frequency. Within a replication,
every claims-fitted model receives the same Poisson counts. Evaluation uses the
generating expected losses in the same fixed population, isolating estimation error.
No field claims or new sites are introduced by this experiment.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import climate as CL
import comparators as CMP
import config as C
import insurance as INS
import mission
import pipeline as PL
import scada

OUT = scada.ROOT / 'out'
N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else 400
YEARS = [1, 5, 10]
CA = np.load(OUT / 'central_arrays.npz')
CJ = json.loads((OUT / 'central.json').read_text())
TJ = json.loads((OUT / 'thermal.json').read_text())
MON = json.loads((OUT / 'monitor.json').read_text())
st = PL.load_stress(OUT)
pc = PL.central_params()
w, rp = pc['w'], pc['rp']
Am = st.A(pc['mp'], pc['r'], st.scen)
fleet = {k: CA[k] for k in ('parent', 'plant', 'dth', 'dbe', 'dbe_a', 'anom', 'e_day')}
par = fleet['parent']
n = len(par)
Amech = PL.emulate(Am, fleet, 'base')
A_now = Amech @ w
A_past = PL.emulate(Am, fleet, 'base', -fleet['dbe_a']) @ w
assert np.allclose(A_now, CA['A_f']) and np.allclose(A_past, CA['A_na'])
lev = C.CLIMATE['levels']['today']
Er, duration, shift = C.CLIMATE['E_r'][0], C.CLIMATE['D'][0], C.CLIMATE['dT_H0'][0]
LR = CL.log_ratio_curves(Am)
RC = CL.random_curves(st, Er)
fac = CL.year_factors(Amech, w, par, LR, RC, lev, duration, shift)
p0 = CL.heat_prob(lev)
ln, lh = CL.year_lams(A_now, A_past, fac, p0, rp, 0, fac, p0)
lam = (1-p0)*ln+p0*lh
assert np.allclose(lam, CA['lam_f'])
mbar = CJ['pricing']['mbar']
sev = PL.sev_params(pc['cp'], pc['pol'])
event_loss = PL.expected_loss(np.ones(n), fleet['e_day'], sev)['per_event']['ins']
assert np.allclose(CA['pi'], lam*mbar*event_loss)

# Claim probability under conditional independence of damage and downtime by class.
q = 0.
for j in range(3):
    mu, sd = INS.ln_par(sev['pd'][j], INS.CV_PD)
    p_pd0 = norm.cdf((np.log(sev['ded'])-mu)/sd)
    mu, sd = INS.ln_par(sev['dt_mean'][j], sev['dt_cv'])
    p_bi0 = norm.cdf((np.log(sev['wait'])-mu)/sd)
    q += sev['cls_p'][j]*(1-p_pd0*p_bi0)

TA = np.load(OUT/'thermal_arrays.npz', allow_pickle=True)
Tmean = np.nanmean(np.where(TA['mask'], TA['Tv'], np.nan), axis=0)
Fmean = np.nanmean(np.where(TA['mask'], TA['F'], np.nan), axis=0)
Tbar = Tmean[par]+fleet['dth']+(fleet['dbe']+fleet['dbe_a'])*Fmean[par]
standard = lambda x: (x-x.mean())/x.std()
logE = standard(np.log(fleet['e_day']))
X_E = np.column_stack([np.ones(n), logE])
X_E3 = np.column_stack([np.ones(n), logE, logE**2, logE**3])
X_ET = np.column_stack([np.ones(n), logE, standard(Tbar)])
theta = np.array([TJ['theta'][sn] for sn in st.SN])[par]
beta = np.array([TJ['beta'][sn] for sn in st.SN])[par]
se_theta, se_beta = MON['boot']['se_theta_median'], MON['boot']['se_beta_median']

def twin_draw(rng):
    fl = dict(fleet)
    fl['dth'] = fleet['dth']+rng.normal(0,se_theta,n)
    fl['dbe'] = fleet['dbe']+rng.normal(0,se_beta,n)
    fl['dbe_a'] = np.where(fleet['anom'], np.maximum(fleet['dbe_a']+rng.normal(0,se_beta,n),0),0)
    mech = PL.emulate(Am,fl,'base')
    An = mech@w
    Ap = PL.emulate(Am,fl,'base',-fl['dbe_a'])@w
    ff = CL.year_factors(mech,w,par,LR,RC,lev,duration,shift)
    nl,hl = CL.year_lams(An,Ap,ff,p0,rp,0,ff,p0)
    freq = (1-p0)*nl+p0*hl
    tariff = freq*mbar*event_loss
    X_H = np.column_stack([np.ones(n),standard(np.log(An)),standard(theta+fl['dth']),
                           standard(beta+fl['dbe']+fl['dbe_a']),logE])
    return tariff, X_H

FIT_ITERATIONS = []
def poisson_fit(X,y,exposure,ridge=1e-6,max_iter=100):
    """Damped Newton fit; fixed tiny slope penalty ensures finite sparse-data fits."""
    if y.sum() == 0:
        FIT_ITERATIONS.append(0)
        return np.ones(len(y))
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(float(y.sum()),.5)/(len(y)*exposure))
    penalty = np.full(X.shape[1],ridge);penalty[0]=0.
    def objective(bb):
        eta = X@bb
        if eta.max()>600:
            return np.inf
        return float(exposure*np.exp(eta).sum()-y@eta+.5*np.sum(penalty*bb*bb))
    old = objective(b)
    for it in range(max_iter):
        eta = X@b
        mu = exposure*np.exp(eta)
        grad = X.T@(mu-y)+penalty*b
        hess = X.T@(X*mu[:,None])+np.diag(penalty)
        step = np.linalg.solve(hess,grad)
        rate = 1.
        while rate>2**-30:
            proposal = b-rate*step
            obj = objective(proposal)
            if obj <= old+1e-10:
                break
            rate *= .5
        b = proposal
        change = old-obj
        old = obj
        if np.max(np.abs(rate*step))<1e-8 or (change>=0 and change<1e-10):
            FIT_ITERATIONS.append(it+1)
            return np.exp(np.maximum(X@b,-700.))
    raise RuntimeError('Poisson fit did not converge')

# Alternative shapes match the structural experiment. Each is renormalised to mean(lam).
Tk = mission.TMID+mission.K0
pressure_proxy = np.exp(17.62*mission.TMID/(243.12+mission.TMID))
hist = np.array([st.hist_base(sn) for sn in st.SN])
fan = hist@(np.exp(-(0.86/8.617333e-5)/Tk)*pressure_proxy**(-3.06))
fan = fan[par]/fan[par].mean()
processes = {
    'reference':lambda rng:lam.copy(),
    'age_only':lambda rng:np.ones(n),
    'energy_throughput':lambda rng:fleet['e_day'].copy(),
    'threshold':lambda rng:np.where(A_past>1.3,3.,1.),
    'attenuated':lambda rng:A_past**.3,
    'hidden_frailty':lambda rng:lam*np.exp(.5*rng.standard_normal(n)-.125),
    'fan_TRH':lambda rng:fan.copy(),
    'mixed_thermal_fan':lambda rng:.5*lam+.5*lam.mean()*fan,
}
schemes = ['class','dt_full','dt_mmr','glm_energy','glm_flex','glm_energy_temp','glm_hybrid']
rng_twin = np.random.default_rng(C.SEED+229)
twins = [twin_draw(rng_twin) for _ in range(N_REP)]
rng_claims = np.random.default_rng(C.SEED+231)
alpha = .55
arrays = {}
summary = {'n_rep':N_REP,'years':YEARS,'ridge':1e-6,'alpha':alpha,'claim_probability':float(q),
           'expected_claims_per_portfolio_year':float(n*lam.mean()*mbar*q),
           'mean_frequency_normalised':True,'processes':{},
           'evaluation':'Generating expected losses in the same fixed synthetic population; all tariffs rescaled to its true total.'}
for name,shape in processes.items():
    errs = {k:np.zeros((len(YEARS),N_REP)) for k in schemes}
    counts = np.zeros((len(YEARS),N_REP))
    for r in range(N_REP):
        f = shape(rng_claims)
        f = f/f.mean()*lam.mean()
        assert np.isclose(f.mean(),lam.mean(),rtol=1e-12)
        true = f*mbar*event_loss
        dt,X_H = twins[r]
        fixed = {'class':np.ones(n),'dt_full':dt,'dt_mmr':1+alpha*(dt/dt.mean()-1)}
        designs = {'glm_energy':X_E,'glm_flex':X_E3,'glm_energy_temp':X_ET,'glm_hybrid':X_H}
        for iy,Y in enumerate(YEARS):
            y = rng_claims.poisson(Y*f*mbar*q)
            counts[iy,r] = y.sum()
            tariffs = dict(fixed)
            for key,X in designs.items():
                tariffs[key] = poisson_fit(X,y,Y*q)*event_loss
            for key,t in tariffs.items():
                assert np.all(t>0) and np.isfinite(t).all()
                scaled=t/t.sum()*true.sum()
                assert np.isclose(scaled.sum(),true.sum(),rtol=1e-12)
                errs[key][iy,r] = CMP.metrics(t,true)['misalloc']
    info = {'mean':{},'median':{},'p05':{},'p95':{},'mean_claims':counts.mean(axis=1).tolist()}
    for key,v in errs.items():
        info['mean'][key]=v.mean(axis=1).tolist()
        info['median'][key]=np.median(v,axis=1).tolist()
        info['p05'][key]=np.quantile(v,.05,axis=1).tolist()
        info['p95'][key]=np.quantile(v,.95,axis=1).tolist()
        arrays[name+'__'+key]=v
    info['best_glm_by_mean']=[min(designs,key=lambda k:info['mean'][k][i]) for i in range(len(YEARS))]
    summary['processes'][name]=info
    arrays[name+'__counts']=counts
    print(name,{k:[round(100*x,2) for x in info['mean'][k]] for k in schemes},flush=True)
summary['fit_checks']={'n_fits':len(FIT_ITERATIONS),'max_iterations':int(max(FIT_ITERATIONS)),
                       'all_finite_positive':True,'premium_totals_preserved':True}
(OUT/'claims_benchmarks.json').write_text(json.dumps(summary,indent=2))
np.savez_compressed(OUT/'claims_benchmarks_arrays.npz',**arrays)
print('Saved claims benchmark results.',flush=True)
