"""Stage 7: dynamic insurance tests, parametric trigger design and credibility weighting (Sections 2.5 and 3.4-3.5).

1. Credibility curves. The DT relativity r_k = T_k / mean(T) (twin tariff with estimation noise, stage 3) is blended
   with the class rate, r_k(alpha) = 1 + alpha (r_k - 1), 0 <= alpha <= 1, and the allocation error is evaluated
   against eight assumed risk-generating processes (the same processes as the misspecification check of stage 6).
2. Reactive-power test. One insured unit changes its operating mode at renewal (power factor 0.95 or 0.90 during
   the day, or 85 kvar reactive power at night); everything else stays as measured. The DT re-evaluates the unit's
   stress (twin as a delta model, stage 2) and its expected insured loss for the policy year; a yield-based tariff
   sees only the change in delivered energy (GLM energy plan); the class rate and experience rating see no change.
3. Heat-wave test. A regional heat wave of D = 42 days at +dT above normal operating temperatures. The DT gives
   each unit's failure-intensity multiplier during the heat wave, its expected-loss change over the policy year,
   and the change in the renewal-year expectation that the extra damage leaves behind.
4. Parametric heat cover. An independently observed 42-day regional ambient anomaly is the index; the twin maps it
   to each unit's excess expected insured loss. The market-practice payout structures (binary, linear, stepped) are
   calibrated to the portfolio curve and allocated per limit, per expected generation or per DT relativity; the DT
   curve pays the curve itself. Basis risk is reported per inverter and per plant.
5. Further market-practice GLM rating plans (cubic in log energy; log energy plus mean cabinet temperature).
6. Design defects (hot placement, poor ventilation): DT re-rating, GLM response, and the value of a remedy.
The synthetic portfolio is read from stage 3 (central_arrays.npz) and reproduced exactly (checked below).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import climate as CL
import comparators as CMP
import config as C
import mission
import pipeline as PL
import reliability as RL
import scada

OUT = scada.ROOT / "out"
rng = np.random.default_rng(C.SEED + 17)
CA = np.load(OUT / "central_arrays.npz")
CJ = json.loads((OUT / "central.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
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

# climate machinery of stage 3 (present heat-season regime)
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
pi = CA["pi"]
assert np.allclose(pi, lam_f * mbar * m_ins)
res = dict(n_units=n)

# ============================================================ 1. credibility curves
T_twin = CA["T_twin"]
Tn = T_twin / T_twin.mean()
lam_age = np.full(n, lam_f.mean())
sta = PL.AnnualStress(OUT / "mission_profiles.pkl", OUT / "annual_profiles.pkl")
mp_f = dict(cp0["mp"]); mp_f["Ea_a"] = 0.86 / 8.617333e-5                    # cooling-fan law (Wang et al. 2026)
Tk = mission.TMID + mission.K0
psat = np.exp(17.62 * mission.TMID / (243.12 + mission.TMID))
H = np.array([sta.hist_base(s) for s in SN])
fan = H @ (np.exp(-mp_f["Ea_a"] / Tk) * psat ** (-3.06))
fan = fan / np.median(fan)
fan_p = fan[par] / fan[par].mean()
truths = {
    "reference": (lambda r_: lam_f, False),
    "age_only": (lambda r_: lam_age, False),
    "energy_throughput": (lambda r_: lam_age * fleet["e_day"] / fleet["e_day"].mean(), False),
    "threshold": (lambda r_: lam_age * np.where(A_na > 1.3, 3.0, 1.0), False),
    "attenuated": (lambda r_: lam_age * A_na ** 0.3, False),
    "hidden_frailty": (lambda r_: lam_f * np.exp(0.5 * r_.standard_normal(n) - 0.125), True),
    "fan_TRH": (lambda r_: lam_age * fan_p, False),
    "mixed_thermal_fan": (lambda r_: 0.5 * lam_f + 0.5 * lam_age * fan_p, False),
}
ALPHA = np.round(np.arange(0.0, 1.0001, 0.05), 2)
curves = {}
for name, (f, rnd) in truths.items():
    reps = 200 if rnd else 1
    E = np.zeros(len(ALPHA))
    for _ in range(reps):
        true = f(rng) * mbar * m_ins
        E += np.array([CMP.metrics(1 + a * (Tn - 1), true)["misalloc"] for a in ALPHA])
    curves[name] = E / reps
best = {k: float(ALPHA[np.argmin(v)]) for k, v in curves.items()}
regret = np.array([v - v.min() for v in curves.values()])                 # (processes, alpha)
a_mmr = float(ALPHA[np.argmin(regret.max(axis=0))])
res["credibility"] = dict(
    alpha=ALPHA.tolist(), error={k: v.round(5).tolist() for k, v in curves.items()},
    best_alpha=best, best_error={k: float(v.min()) for k, v in curves.items()},
    minimax_regret_alpha=a_mmr, max_regret_at={str(a): float(regret.max(axis=0)[i]) for i, a in enumerate(ALPHA)},
    error_at_half={k: float(v[ALPHA.tolist().index(0.5)]) for k, v in curves.items()},
    error_at_minimax={k: float(v[ALPHA.tolist().index(a_mmr)]) for k, v in curves.items()},
    error_at_one={k: float(v[-1]) for k, v in curves.items()},
    error_at_zero={k: float(v[0]) for k, v in curves.items()},
)

# ============================================================ 2. reactive-power test
import pandas as pd
feat = pd.DataFrame(MON["features"]).set_index("SN").to_dict("index")
QU = SN.index(MON["night_q"]["unit"])
valid_days = st.valid_days
b_yield = CJ["comparators"]["yield_elasticity"]
lam_b = PL.policy_year(A_f, rp, A_past=A_na)


def prod_loss(scen):
    """Relative change of delivered daily energy of each portfolio unit (window extras, per valid day)."""
    d = np.array([(st.extra[(SN[p], scen)]["kwh_lost"] + st.extra[(SN[p], scen)]["dloss_kwh_day"]
                   - st.extra[(SN[p], "base")]["kwh_lost"] - st.extra[(SN[p], "base")]["dloss_kwh_day"])
                  / valid_days[p] / feat[SN[p]]["E_day_kWh"] for p in par])
    return d


RP = {}
keep = par != QU                                     # units whose parent already supplies night reactive power
for s in ("pf95", "pf90", "qnight"):
    A_s = PL.emulate(Am, fleet, s) @ w
    lam_ratio = PL.policy_year(A_s, rp, A_past=A_na) / lam_b
    dE = prod_loss(s)
    e_s = fleet["e_day"] * (1 - dE)
    m_s = PL.expected_loss(np.ones(n), e_s, sev)["per_event"]["ins"]
    dt_change = lam_ratio * m_s / m_ins - 1
    y_change = (1 - dE) ** b_yield - 1
    q = lambda x: [float(np.quantile(x[keep], u)) for u in (0.1, 0.5, 0.9)]
    RP[s] = dict(dt_change_p10_p50_p90=q(dt_change), dt_change_mean=float(dt_change[keep].mean()),
                 lam_change_p10_p50_p90=q(lam_ratio - 1), severity_change_median=float(np.median((m_s / m_ins - 1)[keep])),
                 A_mult_p10_p50_p90=q(A_s / A_f), energy_change_median=float(-np.median(dE[keep])),
                 yield_change_p10_p50_p90=q(y_change), share_dt_up_10pct=float(np.mean(dt_change[keep] > 0.10)),
                 rank_shift_median=float(np.median(np.abs(np.argsort(np.argsort(A_s)) - np.argsort(np.argsort(A_f)))[keep])))
    RP[s]["_arr"] = (dt_change[keep], y_change[keep])
# field anchor: the measured unit that supplies night reactive power, if night support stopped
Ab = {s: Am[s] @ w for s in ("base", "noq")}
lq = PL.policy_year(Ab["noq"][QU:QU + 1], rp, A_past=Ab["base"][QU:QU + 1]) / PL.policy_year(Ab["base"][QU:QU + 1], rp,
                                                                                            A_past=Ab["base"][QU:QU + 1])
RP["measured_q_unit"] = dict(SN=SN[QU], A_base=float(Ab["base"][QU]), A_noq=float(Ab["noq"][QU]),
                             lam_change_if_night_q_stopped=float(lq[0] - 1),
                             A_rank_base=int(np.argsort(np.argsort(-Ab["base"]))[QU] + 1))
res["reactive_power"] = {k: {kk: vv for kk, vv in v.items() if kk != "_arr"} for k, v in RP.items()}
res["reactive_power"]["yield_elasticity"] = b_yield
res["reactive_power"]["n_units_tested"] = int(keep.sum())

# ============================================================ 3. heat-wave test
lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
a_p = (1 - p0) * fac0[0] + p0 * fac0[1]
a_e, r_e = (1 - p0) * fac0[0] + p0 * fac0[1], (1 - p0) * fac0[2] + p0 * fac0[3]
DTS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
HW = dict(dT=DTS, D_days=Dh)
inyear, during, renewal, relshift = [], [], [], []
for x in DTS:
    fac = CL.year_factors(Amech, w, par, LR, RC, (0.0, 1.0, 0.0), Dh, x)          # heat season at +x K for D days
    facD = CL.year_factors(Amech, w, par, LR, RC, (0.0, 1.0, 0.0), 365.0, x)      # rate multiplier while it lasts
    ln, lh = CL.year_lams(A_f, A_na, fac, p0, rp, 0, fac0, p0)
    _, lD = CL.year_lams(A_f, A_na, facD, p0, rp, 0, fac0, p0)
    # renewal year: expected events in year 2 after a heat year vs after a normal year (expected climate in year 2)
    ph = RL.events_path(A_f, A_na, np.vstack([fac[1], a_e]), np.vstack([fac[3], r_e]), rp["psi"], lam_r, eta,
                        rp["kappa"], C.RELIAB["t0"][0], a_p)[1]
    pn = RL.events_path(A_f, A_na, np.vstack([fac[0], a_e]), np.vstack([fac[2], r_e]), rp["psi"], lam_r, eta,
                        rp["kappa"], C.RELIAB["t0"][0], a_p)[1]
    inyear.append(lh / ln - 1)
    during.append(lD / ln - 1)
    renewal.append(ph / pn - 1)
    rel = (lh * m_ins) / (lh * m_ins).sum() / ((ln * m_ins) / (ln * m_ins).sum())
    relshift.append(rel - 1)
inyear, during, renewal, relshift = map(np.array, (inyear, during, renewal, relshift))
qq = lambda M: np.quantile(M, [0.1, 0.5, 0.9], axis=1).T.round(5).tolist()
HW.update(inyear_p10_p50_p90=qq(inyear), during_p10_p50_p90=qq(during), renewal_p10_p50_p90=qq(renewal),
          relativity_shift_p10_p50_p90=qq(relshift))
i4 = DTS.index(dTH)
HW["at_assumed"] = dict(dT=dTH, inyear=qq(inyear)[i4], during=qq(during)[i4], renewal=qq(renewal)[i4],
                        relativity_shift=qq(relshift)[i4],
                        inyear_max=float(inyear[i4].max()), relativity_shift_range=[float(relshift[i4].min()),
                                                                                   float(relshift[i4].max())],
                        rho_inyear_vs_A=float(np.corrcoef(np.log(A_f), inyear[i4])[0, 1]),
                        inyear_anomalous_median=float(np.median(inyear[i4][fleet["anom"]])),
                        inyear_normal_median=float(np.median(inyear[i4][~fleet["anom"]])))
# decomposition at the assumed heat season: stress-driven wear-out only (stress-independent failures held at 1)
RC1 = np.ones_like(RC)
f01 = CL.year_factors(Amech, w, par, LR, RC1, LEV["today"], Dh, dTH)
fs = CL.year_factors(Amech, w, par, LR, RC1, (0.0, 1.0, 0.0), Dh, dTH)
lns, lhs = CL.year_lams(A_f, A_na, fs, p0, rp, 0, f01, p0)
facD4 = CL.year_factors(Amech, w, par, LR, RC, (0.0, 1.0, 0.0), 365.0, dTH)
HW["at_assumed"].update(inyear_stress_only=np.quantile(lhs / lns - 1, [0.1, 0.5, 0.9]).round(5).tolist(),
                        A_mult_during=np.quantile(facD4[1], [0.1, 0.5, 0.9]).round(4).tolist(),
                        random_factor_during=float(np.median(facD4[3])))
# what the energy GLM captures of the DT relativity (central portfolio)
res["yield_share"] = dict(r2_log_pi_on_log_e=float(np.corrcoef(np.log(pi), np.log(fleet["e_day"]))[0, 1] ** 2),
                          r2_log_A_on_log_e=float(np.corrcoef(np.log(A_na), np.log(fleet["e_day"]))[0, 1] ** 2))
# consistency with stage 3 (present heat season, 4 K, 42 days)
HW["check_stage3_heat_ratio_portfolio"] = float(lh0.sum() / ln0.sum())
res["heat_wave"] = HW

# ============================================================ 4. DT-calibrated parametric heat cover
# (see parametric.py). Tiers are placed on the central model; basis risk is evaluated on the grid X_EVAL (2-8 K).
# Stage 4 freezes the same design and evaluates it in each of the 2,000 parameter scenarios.
import parametric as PM
XF = PM.X_DESIGN
EXC = PM.heat_excess(A_f, A_na, Amech, w, par, LR, RC, fac0, p0, rp, mbar, m_ins, XF)
G = EXC.sum(axis=1) / pi.sum()                         # portfolio excess as a fraction of annual expected loss
edges, tier_pay = PM.design_tiers(XF, G)
tier = PM.tier_of(XF, edges, tier_pay)
ev = np.isin(XF, PM.X_EVAL)
T_dt = CA["T_twin"] / CA["T_twin"].mean()             # twin relativity with estimation noise
T_y = CA["T_yield"] / CA["T_yield"].mean()
r_true = pi / pi.mean()
plant = fleet["plant"]
fr, spar = PM.structures(XF, G, PM.X_EVAL)
W_alloc = dict(limit=np.ones(n), generation=fleet["e_day"] / fleet["e_day"].mean(), dt=T_dt)
designs = PM.design_matrix(fr, pi.mean(), W_alloc)
designs["stepped_true"] = fr["stepped"][:, None] * pi.mean() * r_true[None, :]   # without estimation noise
designs["curve_true"] = fr["curve"][:, None] * pi.mean() * r_true[None, :]
PAR = dict(
    index="42-day regional ambient anomaly (K)", levels=list(PM.LEVELS), tier_edges_K=edges, tier_payout_frac=tier_pay,
    eval_grid=PM.X_EVAL.tolist(),
    curve_x=XF.tolist(), curve_portfolio_frac=G.round(6).tolist(),
    curve_unit_frac_p10_p50_p90=np.quantile(EXC / pi, [0.1, 0.5, 0.9], axis=1).T.round(6).tolist(),
    excess_eur_per_unit_at_4K=float(EXC[XF.tolist().index(4.0)].mean()),
    excess_eur_portfolio_at_4K=float(EXC[XF.tolist().index(4.0)].sum()),
    excess_eur_per_unit_at_8K=float(EXC[-1].mean()),
    annual_expected_loss_portfolio=float(pi.sum()),
    excess_unit_eur_p10_p90_at_4K=np.quantile(EXC[XF.tolist().index(4.0)], [0.1, 0.9]).tolist(),
    basis_risk_unit={k: PM.basis_risk(EXC[ev], v) for k, v in designs.items()},
    basis_risk_plant={k: PM.basis_risk(EXC[ev], v, plant) for k, v in designs.items()},
    convexity_G8_over_2G4=float(G[-1] / (2 * G[XF.tolist().index(4.0)])),
    structure_params=spar,
    structure_curves={k: v.round(6).tolist() for k, v in PM.structures(XF, G)[0].items()},
)
res["parametric"] = PAR

# ============================================================ 5. further market-practice GLM rating plans
# flexible energy: log tariff = cubic polynomial in log daily energy; energy + temperature: log tariff = a + b log E
# + c * mean on-grid cabinet temperature (both measured without a twin). Both are fitted to the true expected losses
# (their best case). The mean cabinet temperature of a synthetic unit is its parent's measured on-grid mean plus the
# unit's offset and its extra thermal resistance times the parent's mean filtered loss.
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
assert list(TA["SN"]) == SN
Tm = np.nanmean(np.where(TA["mask"], TA["Tv"], np.nan), axis=0)
Fm = np.nanmean(np.where(TA["mask"], TA["F"], np.nan), axis=0)
Tbar = Tm[par] + fleet["dth"] + (fleet["dbe"] + fleet["dbe_a"]) * Fm[par]
le = np.log(fleet["e_day"])


def fit_y3(true):
    return np.exp(np.polyval(np.polyfit(le, np.log(true), 3), le))


def fit_pt(true):
    X = np.column_stack([np.ones(n), le, Tbar])
    return np.exp(X @ np.linalg.lstsq(X, np.log(true), rcond=None)[0])


Xpt = np.column_stack([np.ones(n), le, Tbar])
coef_pt = np.linalg.lstsq(Xpt, np.log(pi), rcond=None)[0]
BM = dict(central=dict(yield_cubic=CMP.metrics(fit_y3(pi), pi)["misalloc"],
                       production_temperature=CMP.metrics(fit_pt(pi), pi)["misalloc"],
                       yield_loglinear=CMP.metrics(CA["T_yield"], pi)["misalloc"]),
          coef_production_temperature=coef_pt.tolist(),
          r2_log_pi=dict(production_temperature=float(1 - np.var(np.log(pi) - Xpt @ coef_pt) / np.var(np.log(pi)))),
          tbar_range=[float(Tbar.min()), float(Tbar.max())])
proc = {}
rng_b = np.random.default_rng(C.SEED + 17)          # same draws as the credibility block for the frailty process
for name, (f, rnd) in truths.items():
    reps = 200 if rnd else 1
    acc = {"yield_cubic": [], "production_temperature": [], "energy_loglinear": []}
    for _ in range(reps):
        true = f(rng_b) * mbar * m_ins
        acc["energy_loglinear"].append(CMP.metrics(CMP.yield_tariff(fleet["e_day"], CMP.yield_fit(fleet["e_day"], true)), true)["misalloc"])
        acc["yield_cubic"].append(CMP.metrics(fit_y3(true), true)["misalloc"])
        acc["production_temperature"].append(CMP.metrics(fit_pt(true), true)["misalloc"])
    proc[name] = {k: float(np.mean(v)) for k, v in acc.items()}
BM["processes_refitted"] = proc
res["benchmarks_extra"] = BM

# ============================================================ 6. design defects: identify, re-rate, remedy
# A unit installed in a hot location (cabinet offset +3 K, e.g. direct sun or an unventilated enclosure) or with poor
# ventilation (thermal resistance +2 K/kW, the size of the drift observed on the failed unit), present since
# commissioning. The twin re-rates the unit; the operator can remedy the defect at renewal (stress returns to normal,
# damage already accumulated stays). Units with an existing cooling anomaly and the night reactive-power parent are
# excluded. Severity per failure is unchanged (delivered energy is not affected).
ok_d = (~fleet["anom"]) & (par != QU)
SE_TH, SE_BE = float(np.median(list(MON["boot"]["se_theta"].values()))), float(np.median(list(MON["boot"]["se_beta"].values())))
lam_ok = PL.policy_year(A_f, rp, A_past=A_f)
DES = {}
for name, dth_x, dbe_x in (("hot_placement", 3.0, 0.0), ("poor_ventilation", 0.0, 2.0), ("both", 3.0, 2.0)):
    fl2 = dict(fleet, dth=fleet["dth"] + dth_x)
    A_d = PL.emulate(Am, fl2, "base", dbe_x) @ w
    lam_d = PL.policy_year(A_d, rp, A_past=A_d)                      # defect since commissioning
    lam_fix = PL.policy_year(A_f, rp, A_past=A_d)                    # remedied at renewal
    L10_d = PL.policy_year(A_d, rp, years=10.0, A_past=A_d)
    L10_fix = PL.policy_year(A_f, rp, years=10.0, A_past=A_d)
    dT_bar = dth_x + dbe_x * Fm[par]
    glm_t = np.exp(coef_pt[2] * dT_bar) - 1
    qd = lambda x: [float(np.quantile(x[ok_d], u)) for u in (0.1, 0.5, 0.9)]
    DES[name] = dict(dtheta_K=dth_x, dbeta_K_per_kW=dbe_x,
                     A_mult_p10_p50_p90=qd(A_d / A_f), dt_premium_change_p10_p50_p90=qd(lam_d / lam_ok - 1),
                     glm_energy_change=0.0, glm_energy_temperature_change_median=float(np.median(glm_t[ok_d])),
                     next_year_loss_change_after_remedy_median=float(np.median((lam_fix / lam_d - 1)[ok_d])),
                     loss_saved_10yr_eur_median=float(np.median(((L10_d - L10_fix) * mbar * m_ins)[ok_d])),
                     failures_avoided_10yr_per_100_units=float(100 * np.mean((L10_d - L10_fix)[ok_d])),
                     defect_over_twin_se=float(max(dth_x / SE_TH if dth_x else 0, dbe_x / SE_BE if dbe_x else 0)))
DES["n_units"] = int(ok_d.sum())
DES["twin_se"] = dict(theta_K=SE_TH, beta_K_per_kW=SE_BE)
res["design_defects"] = DES
print(json.dumps(DES, indent=1))

(OUT / "dynamic.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(OUT / "dynamic_arrays.npz", alpha=ALPHA, **{f"cred_{k}": v for k, v in curves.items()},
                    **{f"rp_dt_{s}": RP[s]["_arr"][0] for s in ("pf95", "pf90", "qnight")},
                    **{f"rp_yield_{s}": RP[s]["_arr"][1] for s in ("pf95", "pf90", "qnight")},
                    hw_dT=np.array(DTS), hw_inyear=inyear, hw_during=during, hw_renewal=renewal, hw_rel=relshift,
                    anom=fleet["anom"], par_x=XF, par_exc=EXC, par_tier=tier, par_G=G, Tbar=Tbar)
print(json.dumps({k: v for k, v in res["credibility"].items() if k not in ("error", "max_regret_at")}, indent=1))
print(json.dumps(res["reactive_power"], indent=1))
print(json.dumps({k: v for k, v in HW.items() if k not in ("inyear_p10_p50_p90",)}, indent=1)[:4000])
