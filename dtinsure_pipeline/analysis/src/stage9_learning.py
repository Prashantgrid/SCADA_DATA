"""AUDIT RECONSTRUCTION: adds prior centre 0.55 to archived code, holding counts and seeds fixed.
Original authoring script for this added centre was unavailable.
"""
"""Stage 9: learning from claims (claims-based benchmark and Bayesian update of the reliance on the twin).

The benchmark tariffs of stages 3 and 7 are fitted to the *true* expected losses, which no insurer observes. Here
every tariff that learns from data is fitted to simulated claims instead.

Truth. The eight risk-generating processes of stage 7 (reference, age only, energy throughput, threshold,
attenuated, hidden frailty, fan temperature-humidity law, mixed thermal/fan), all at the same class mean.

Claims. For a history of Y portfolio-years, unit k reports N_k ~ Poisson(Y * Lambda_k * q_k) claims, where
Lambda_k = f_p,k * mbar is the expected failure count of process p and q_k = P(insured loss > 0 | failure) follows
from the severity model and the policy terms (deductible, BI waiting period). Claims arrive at each unit's current
expected frequency, so the experiment isolates how many claims an insurer needs; ageing over the observation period
is common to all units and is ignored for all schemes alike. Severity per claim is taken from the class severity
model with each unit's generation, which the insurer knows, so every scheme differs only in its frequency estimate.

Schemes (all rescaled to the true total; only the allocation is compared, Eq. (12) of the paper):
  class rate                      r_k = 1
  experience rating               Buhlmann-Straub plant credibility on the simulated claim counts
  GLM energy / flexible energy /  Poisson GLMs with log link fitted to the simulated claim counts, covariates as in
  energy + temperature            stage 7 (log E_k; cubic in log E_k; log E_k and mean cabinet temperature)
  hybrid GLM                      Poisson GLM on log A_k, theta_k, beta_k and log E_k from the twin (no damage model
                                  in the frequency link)
  DT, fixed weight                r_k(alpha) = 1 + alpha (r_k^DT - 1), alpha = 1 and the minimax-regret weight
  DT, Bayesian gamma update       N_k ~ Poisson(Y lambda_0 q_k s_k^gamma), s_k the twin's frequency relativity;
                                  prior gamma ~ N(1, s_gamma^2) (trust in the twin), lambda_0 ~ Gamma with the class
                                  mean and the prior CV of the class rate; exact posterior on a grid in gamma.
The twin enters with estimation noise (a fresh draw of the bootstrap noise of (theta, beta) and of the anomaly size
for each replication), as in stages 3 and 7. Replications are paired across schemes and processes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import climate as CL
import comparators as CMP
import config as C
import insurance as INS
import mission
import pipeline as PL
import scada

OUT = scada.ROOT / "out"
N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else C.LEARN["n_rep"]
YEARS = list(C.LEARN["years"])
S_GAMMA = C.LEARN["s_gamma"]      # prior s.d. of gamma (central); sensitivity below
_g0, _g1, _dg = C.LEARN["gamma_grid"]
GAMMA = np.round(np.arange(_g0, _g1 + _dg / 100, _dg), 2)

CA = np.load(OUT / "central_arrays.npz")
CJ = json.loads((OUT / "central.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
TJ = json.loads((OUT / "thermal.json").read_text())
DJ = json.loads((OUT / "dynamic.json").read_text())
st = PL.load_stress(OUT)
SN = st.SN
cp0 = PL.central_params()
w, rp, cp, pol = cp0["w"], cp0["rp"], cp0["cp"], cp0["pol"]
Am = st.A(cp0["mp"], cp0["r"], st.scen)
fleet = {k: CA[k] for k in ("parent", "plant", "dth", "dbe", "dbe_a", "anom", "e_day")}
par = fleet["parent"]
n = len(par)
Amech = PL.emulate(Am, fleet, "base")
A_f = Amech @ w
A_na = PL.emulate(Am, fleet, "base", -fleet["dbe_a"]) @ w
assert np.allclose(A_f, CA["A_f"]) and np.allclose(A_na, CA["A_na"]), "portfolio does not match stage 3"
LEV = C.CLIMATE["levels"]
E_r, Dh, dTH = C.CLIMATE["E_r"][0], C.CLIMATE["D"][0], C.CLIMATE["dT_H0"][0]
LR = CL.log_ratio_curves(Am)
RC = CL.random_curves(st, E_r)
fac0 = CL.year_factors(Amech, w, par, LR, RC, LEV["today"], Dh, dTH)
p0 = CL.heat_prob(LEV["today"])
ln0, lh0 = CL.year_lams(A_f, A_na, fac0, p0, rp, 0, fac0, p0)
lam_f = (1 - p0) * ln0 + p0 * lh0
assert np.allclose(lam_f, CA["lam_f"]), "intensity does not match stage 3"
mbar = CJ["pricing"]["mbar"]
sev = PL.sev_params(cp, pol)
m_ins = PL.expected_loss(np.ones(n), fleet["e_day"], sev)["per_event"]["ins"]
assert np.allclose(CA["pi"], lam_f * mbar * m_ins)

# ------------------------------------------------------------------ probability that a failure produces a claim
def p_claim(e_day):
    """P(insured loss > 0 | failure) per unit: some PD above the deductible, or downtime beyond the waiting period
    (BI pays from the first day after the waiting period; e_day > 0 for every unit)."""
    q = 0.0
    for c in range(3):
        mu, s = INS.ln_par(sev["pd"][c], INS.CV_PD)
        p_pd0 = norm.cdf((np.log(sev["ded"]) - mu) / s)
        mu, s = INS.ln_par(sev["dt_mean"][c], sev["dt_cv"])
        p_bi0 = norm.cdf((np.log(sev["wait"]) - mu) / s)
        q = q + sev["cls_p"][c] * (1 - p_pd0 * p_bi0)
    return np.full(len(e_day), q)


qc = p_claim(fleet["e_day"])
sev_claim = m_ins / qc                                     # expected insured loss per claim

# ------------------------------------------------------------------ the eight risk-generating processes (stage 7)
lam_age = np.full(n, lam_f.mean())
sta = PL.AnnualStress(OUT / "mission_profiles.pkl", OUT / "annual_profiles.pkl")
mp_f = dict(cp0["mp"]); mp_f["Ea_a"] = 0.86 / 8.617333e-5
Tk = mission.TMID + mission.K0
psat = np.exp(17.62 * mission.TMID / (243.12 + mission.TMID))
H = np.array([sta.hist_base(s) for s in SN])
fan = H @ (np.exp(-mp_f["Ea_a"] / Tk) * psat ** (-3.06))
fan = fan / np.median(fan)
fan_p = fan[par] / fan[par].mean()
PROC = {
    "reference": lambda r_: lam_f,
    "age_only": lambda r_: lam_age,
    "energy_throughput": lambda r_: lam_age * fleet["e_day"] / fleet["e_day"].mean(),
    "threshold": lambda r_: lam_age * np.where(A_na > 1.3, 3.0, 1.0),
    "attenuated": lambda r_: lam_age * A_na ** 0.3,
    "hidden_frailty": lambda r_: lam_f * np.exp(0.5 * r_.standard_normal(n) - 0.125),
    "fan_TRH": lambda r_: lam_age * fan_p,
    "mixed_thermal_fan": lambda r_: 0.5 * lam_f + 0.5 * lam_age * fan_p,
}

# ------------------------------------------------------------------ the twin with estimation noise (stage 3)
se_b, se_t = MON["boot"]["se_beta_median"], MON["boot"]["se_theta_median"]
theta_m = np.array([TJ["theta"][s] for s in SN])
beta_m = np.array([TJ["beta"][s] for s in SN])


def twin_draw(rng_):
    """Noisy twin: expected loss, condition factor and thermal parameters as the insurer estimates them."""
    fh = dict(fleet)
    fh["dth"] = fleet["dth"] + rng_.normal(0.0, se_t, n)
    fh["dbe"] = fleet["dbe"] + rng_.normal(0.0, se_b, n)
    fh["dbe_a"] = np.where(fleet["anom"], np.maximum(fleet["dbe_a"] + rng_.normal(0.0, se_b, n), 0.0), 0.0)
    Amh = PL.emulate(Am, fh, "base")
    Ah = Amh @ w
    Anah = PL.emulate(Am, fh, "base", -fh["dbe_a"]) @ w
    fach = CL.year_factors(Amh, w, par, LR, RC, LEV["today"], Dh, dTH)
    ln_, lh_ = CL.year_lams(Ah, Anah, fach, p0, rp, 0, fach, p0)
    lam_h = (1 - p0) * ln_ + p0 * lh_
    return dict(T=lam_h * mbar * m_ins, lam=lam_h, A=Ah, theta=theta_m[par] + fh["dth"],
                beta=beta_m[par] + fh["dbe"] + fh["dbe_a"])


# ------------------------------------------------------------------ covariates without a twin (stage 7)
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
Tm = np.nanmean(np.where(TA["mask"], TA["Tv"], np.nan), axis=0)
Fm = np.nanmean(np.where(TA["mask"], TA["F"], np.nan), axis=0)
Tbar = Tm[par] + fleet["dth"] + (fleet["dbe"] + fleet["dbe_a"]) * Fm[par]
assert np.allclose(Tbar, np.load(OUT / "dynamic_arrays.npz")["Tbar"])
le = np.log(fleet["e_day"])
z = lambda x: (x - x.mean()) / x.std()
X_E = np.column_stack([np.ones(n), z(le)])
X_E3 = np.column_stack([np.ones(n), z(le), z(le) ** 2, z(le) ** 3])
X_ET = np.column_stack([np.ones(n), z(le), z(Tbar)])


def poisson_glm(X, y, expo, ridge=C.LEARN["ridge"], it=50):
    """Poisson GLM with log link and exposure offset, by Newton-Raphson (IRLS); a tiny ridge on the slopes keeps
    the fit defined when a covariate pattern has no claims."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.sum(), 0.5) / expo.sum())
    R = ridge * np.eye(X.shape[1]); R[0, 0] = 0.0
    for _ in range(it):
        mu = expo * np.exp(np.clip(X @ b, -30, 30))
        g = X.T @ (y - mu) - R @ b
        Hm = X.T @ (X * mu[:, None]) + R
        step = np.linalg.solve(Hm, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return np.exp(np.clip(X @ b, -30, 30)), b


def gamma_posterior(N, Y, s, lam0_mean, lam0_cv, s_gamma=S_GAMMA, gamma0=1.0):
    """Exact posterior over gamma (grid) with lambda_0 integrated out (Gamma prior); returns the posterior
    predictive frequency of every unit (up to the common claim probability) and posterior summaries."""
    a0 = 1.0 / lam0_cv ** 2
    b0 = a0 / lam0_mean
    ls = np.log(s)
    Ntot = N.sum()
    S = np.exp(np.outer(GAMMA, ls))                                   # (G, n): s_k^gamma
    expo = Y * (S @ qc)                                               # sum_k Y q_k s_k^gamma
    logw = norm.logpdf(GAMMA, gamma0, s_gamma) + GAMMA * (N @ ls) + gammaln(a0 + Ntot) - (a0 + Ntot) * np.log(b0 + expo)
    wg = np.exp(logw - logw.max()); wg /= wg.sum()
    lam0_post = (a0 + Ntot) / (b0 + expo)                             # E[lambda_0 | gamma, data]
    pred = (wg * lam0_post) @ S                                        # E[lambda_0 s_k^gamma | data]
    m = float(wg @ GAMMA)
    cdf = np.cumsum(wg)
    q05, q95 = float(GAMMA[np.searchsorted(cdf, 0.05)]), float(GAMMA[np.searchsorted(cdf, 0.95)])
    return pred, m, (q05, q95)


A_MMR = DJ["credibility"]["minimax_regret_alpha"]
SCHEMES = ["class", "experience", "glm_energy", "glm_flex", "glm_energy_temp", "glm_hybrid", "dt_full", "dt_mmr",
           "dt_bayes", "dt_bayes_mmr"]
rng_t = np.random.default_rng(C.SEED + 29)
TW = [twin_draw(rng_t) for _ in range(N_REP)]
lam0_mean, lam0_cv = float(lam_f.mean() * mbar), C.LEARN["lam0_cv"]    # class-level prior (Table E.1, LN sd 0.42)

res = dict(n_rep=N_REP, years=YEARS, s_gamma=S_GAMMA, alpha_mmr=A_MMR, p_claim=float(qc.mean()),
           claims_per_year_reference=float((lam_f * mbar * qc).sum()), processes={})
rng = np.random.default_rng(C.SEED + 31)
ARR = {}
for name, f in PROC.items():
    E = {s: np.zeros((len(YEARS), N_REP)) for s in SCHEMES}
    G = np.zeros((len(YEARS), N_REP, 3))
    G_MMR = np.zeros_like(G)
    NC = np.zeros((len(YEARS), N_REP))
    for r in range(N_REP):
        lam_true = f(rng) * mbar
        true = lam_true * m_ins
        tw = TW[r]
        s_dt = tw["lam"] / tw["lam"].mean()                            # twin's frequency relativity
        X_H = np.column_stack([np.ones(n), z(np.log(tw["A"])), z(tw["theta"]), z(tw["beta"]), z(le)])
        T_full = tw["T"]
        T_mmr = 1 + A_MMR * (T_full / T_full.mean() - 1)
        for iy, Y in enumerate(YEARS):
            N = rng.poisson(Y * lam_true * qc)
            NC[iy, r] = N.sum()
            expo = np.full(n, float(Y)) * qc
            # Buhlmann-Straub plant credibility on the same simulated counts (as comparators.experience)
            P = int(fleet["plant"].max()) + 1
            m_p = np.bincount(fleet["plant"], minlength=P) * float(Y)
            N_p = np.bincount(fleet["plant"], N, minlength=P)
            X_p, Xb = N_p / m_p, N.sum() / m_p.sum()
            mm = m_p.sum()
            a_ = max((np.sum(m_p * (X_p - Xb) ** 2) - (P - 1) * Xb) / (mm - np.sum(m_p ** 2) / mm), 0.0)
            Zp = m_p / (m_p + Xb / a_) if a_ > 0 else np.zeros(P)
            Te = (Zp * X_p + (1 - Zp) * Xb)[fleet["plant"]] * sev_claim
            tariffs = dict(
                **{"class": np.ones(n), "experience": Te},
                glm_energy=poisson_glm(X_E, N, expo)[0] * m_ins,
                glm_flex=poisson_glm(X_E3, N, expo)[0] * m_ins,
                glm_energy_temp=poisson_glm(X_ET, N, expo)[0] * m_ins,
                glm_hybrid=poisson_glm(X_H, N, expo)[0] * m_ins,
                dt_full=T_full, dt_mmr=T_mmr)
            pred, gm, gq = gamma_posterior(N, Y, s_dt, lam0_mean, lam0_cv)
            tariffs["dt_bayes"] = pred * m_ins
            G[iy, r] = (gm, *gq)
            pred_mmr, gm_mmr, gq_mmr = gamma_posterior(N, Y, s_dt, lam0_mean, lam0_cv, gamma0=A_MMR)
            tariffs["dt_bayes_mmr"] = pred_mmr * m_ins
            G_MMR[iy, r] = (gm_mmr, *gq_mmr)
            for s_ in SCHEMES:
                E[s_][iy, r] = CMP.metrics(tariffs[s_], true)["misalloc"]
    ARR[name] = (E, G, NC, G_MMR)
    res["processes"][name] = dict(
        mean={s_: E[s_].mean(axis=1).round(5).tolist() for s_ in SCHEMES},
        median={s_: np.median(E[s_], axis=1).round(5).tolist() for s_ in SCHEMES},
        p10={s_: np.quantile(E[s_], 0.1, axis=1).round(5).tolist() for s_ in SCHEMES},
        p90={s_: np.quantile(E[s_], 0.9, axis=1).round(5).tolist() for s_ in SCHEMES},
        gamma_mean=G[:, :, 0].mean(axis=1).round(4).tolist(),
        gamma_mmr_mean=G_MMR[:, :, 0].mean(axis=1).round(4).tolist(),
        gamma_p10_p90_of_post_mean=np.quantile(G[:, :, 0], [0.1, 0.9], axis=1).T.round(4).tolist(),
        gamma_ci_width=(G[:, :, 2] - G[:, :, 1]).mean(axis=1).round(4).tolist(),
        claims_mean=NC.mean(axis=1).round(2).tolist(),
        bayes_better_than_best_glm=[float(np.mean(E["dt_bayes"][iy] < np.minimum.reduce(
            [E[s_][iy] for s_ in ("glm_energy", "glm_flex", "glm_energy_temp", "glm_hybrid")]))) for iy in range(len(YEARS))],
    )
    print(name, {s_: [round(100 * v, 2) for v in res["processes"][name]["mean"][s_]] for s_ in SCHEMES},
          "gamma", res["processes"][name]["gamma_mean"], flush=True)

# regret against the best scheme in each process (mean errors), and the maximum over processes
reg = {}
for iy, Y in enumerate(YEARS):
    M = np.array([[res["processes"][p]["mean"][s_][iy] for s_ in SCHEMES] for p in PROC])   # (P, S)
    R_ = M - M.min(axis=1, keepdims=True)
    reg[str(Y)] = dict(max_regret={s_: float(R_[:, j].max()) for j, s_ in enumerate(SCHEMES)},
                       mean_error={s_: float(M[:, j].mean()) for j, s_ in enumerate(SCHEMES)},
                       best_scheme={p: SCHEMES[int(np.argmin(M[i]))] for i, p in enumerate(PROC)})
res["regret"] = reg

res["audit"] = dict(prior_centres=[1.0, A_MMR], paired_counts=True, baseline_source="Oct 14 archived stage9_learning.py", prior_spread_sensitivity="computed in this run")

# sensitivity of the Bayesian update to the prior spread on gamma (reference and age-only, Y = 1, 5, 10)
sens = {}
rng_s = np.random.default_rng(C.SEED + 37)
for sg in C.LEARN["s_gamma_sens"]:
    out = {}
    for name in ("reference", "age_only", "energy_throughput", "fan_TRH"):
        acc = {Y: [] for Y in (1, 5, 10)}
        gacc = {Y: [] for Y in (1, 5, 10)}
        for r in range(min(N_REP, 200)):
            lam_true = PROC[name](rng_s) * mbar
            tw = TW[r]
            s_dt = tw["lam"] / tw["lam"].mean()
            for Y in (1, 5, 10):
                N = rng_s.poisson(Y * lam_true * qc)
                pred, gm, _ = gamma_posterior(N, Y, s_dt, lam0_mean, lam0_cv, s_gamma=sg)
                acc[Y].append(CMP.metrics(pred * m_ins, lam_true * m_ins)["misalloc"])
                gacc[Y].append(gm)
        out[name] = {str(Y): dict(error=float(np.mean(acc[Y])), gamma=float(np.mean(gacc[Y]))) for Y in (1, 5, 10)}
    sens[str(sg)] = out
res["prior_sensitivity"] = sens

(OUT / "learning.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(OUT / "learning_arrays.npz", years=np.array(YEARS), schemes=np.array(SCHEMES),
                    **{f"E_{p}_{s_}": ARR[p][0][s_] for p in PROC for s_ in SCHEMES},
                    **{f"G_{p}": ARR[p][1] for p in PROC}, **{f"N_{p}": ARR[p][2] for p in PROC},
                    **{f"G_MMR_{p}": ARR[p][3] for p in PROC})
print(json.dumps(res["regret"], indent=1))

