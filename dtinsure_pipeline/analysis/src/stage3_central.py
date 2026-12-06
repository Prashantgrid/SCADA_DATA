"""Stage 3: central analysis — measured units, 100 MW synthetic portfolio, pricing against the matched
age-only tariff, capital, recurrent-failure lifecycle, and decisions (service/VoI, reactive power,
curtailment, deductible design, anomaly detection)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import decisions as DC
import insurance as INS
import pipeline as PL
import reliability as RL
import scada

OUT = scada.ROOT / "out"
rng = np.random.default_rng(C.SEED + 3)
TJ = json.loads((OUT / "thermal.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
MJ = json.loads((OUT / "mission.json").read_text())
st = PL.load_stress(OUT)
SN = st.SN
cp0 = PL.central_params()
w, rp, cp, sp, pol = cp0["w"], cp0["rp"], cp0["cp"], cp0["sp"], cp0["pol"]
SCEN = st.scen
Am = st.A(cp0["mp"], cp0["r"], SCEN)
Ac = {s: Am[s] @ w for s in SCEN}
feat = pd.DataFrame(MON["features"]).set_index("SN")
e_day = feat.loc[SN, "E_day_kWh"].values * getattr(st, "e_ratio", 1.0)   # annual mean daily energy
valid_days = st.valid_days
sev = PL.sev_params(cp, pol)
ANOM = MON["anomaly_unit"]
QUNIT = MON["night_q"]["unit"]
res = {}

# ======================================================= 1. measured units
lam_m = PL.policy_year(Ac["base"], rp)
el_m = PL.expected_loss(lam_m, e_day, sev)
res["measured"] = dict(SN=SN, A=Ac["base"].round(4).tolist(), lam=lam_m.round(5).tolist(),
                       pure=el_m["ins"].round(2).tolist(), gu=el_m["gu"].round(2).tolist(),
                       A_range=[float(Ac["base"].min()), float(Ac["base"].max())],
                       lam_ratio_max_min=float(lam_m.max() / lam_m.min()))
# drivers of A: regress log A on log daily energy, thermal offset and resistance (descriptive)
X = np.column_stack([np.ones(len(SN)), np.log(e_day), feat.loc[SN, "theta"].values, feat.loc[SN, "beta"].values])
ok = np.array([s not in (QUNIT,) for s in SN])
coef, *_ = np.linalg.lstsq(X[ok], np.log(Ac["base"][ok]), rcond=None)
pred = X[ok] @ coef
r2 = 1 - np.var(np.log(Ac["base"][ok]) - pred) / np.var(np.log(Ac["base"][ok]))
res["measured"]["driver_regression"] = dict(coef=dict(zip(["const", "log_Eday", "theta", "beta"], coef.round(4).tolist())),
                                            r2=float(r2), n=int(ok.sum()))
# scenario multipliers per measured unit
res["measured"]["scenario_A"] = {s: Ac[s].round(4).tolist() for s in SCEN}

# ======================================================= 2. synthetic 100 MW portfolio
healthy = [s for s in SN if s not in (ANOM, QUNIT)]
parents = [s for s in SN if s != ANOM]
theta = np.array([TJ["theta"][s] for s in SN])
beta = np.array([TJ["beta"][s] for s in SN])
hidx = [SN.index(s) for s in healthy]
fleet = PL.build_fleet(SN, theta, beta, e_day, parents, rng, n_units=C.FLEET["n_units"], n_plants=C.FLEET["n_plants"],
                       site_sd=C.FLEET["site_sd"][0], anom_share=C.FLEET["anom_share"][0],
                       anom_dbeta=C.FLEET["anom_dbeta"][0], bw_from=healthy)
# bandwidths from healthy units only
n = len(fleet["parent"])
Af = {s: PL.emulate(Am, fleet, s) @ w for s in ("base", "pf95", "pf90", "qnight", "amb1", "amb2", "cap160", "cap142")}
A_na = PL.emulate(Am, fleet, "base", -fleet["dbe_a"]) @ w
lam_old = PL.policy_year(Af["base"], rp, A_past=A_na)        # normal-year intensity without climate factors
# ---- today's climate: regional heat seasons and temperature-dependent stress-independent failures
import climate as CL
LEV = C.CLIMATE["levels"]
E_r, Dh, dTH = C.CLIMATE["E_r"][0], C.CLIMATE["D"][0], C.CLIMATE["dT_H0"][0]
LR = CL.log_ratio_curves(Am)
RC = CL.random_curves(st, E_r)
Amech = PL.emulate(Am, fleet, "base")
par = fleet["parent"]
fac0 = CL.year_factors(Amech, w, par, LR, RC, LEV["today"], Dh, dTH)
p0 = CL.heat_prob(LEV["today"])
lam_norm, lam_heat = CL.year_lams(Af["base"], A_na, fac0, p0, rp, 0, fac0, p0)
lam_f = (1 - p0) * lam_norm + p0 * lam_heat                   # anomalies are recent: past stress without them
NREG = C.CLIMATE["n_regions_div"]
heat0 = dict(p=p0, region=np.zeros(n, int), ratio=lam_heat / lam_norm, n_draw=NREG)
mbar = 1.0 + sp["p_E"] * (sp["k_E"] - 1.0)                     # expected systemic multiplier (frailty mean 1)
el_f = PL.expected_loss(lam_f * mbar, fleet["e_day"], sev)     # pure premium includes the expected regime load
pi = el_f["ins"]

# ---- emulator validation against full rainflow for a sample of synthetic units
import mission
import thermal as TH
d = scada.load()
T = scada.panel(d, "T")
idx = T.index
P = scada.panel(d, "P", idx).values
Q = scada.panel(d, "Q", idx).values
c_loss = np.array(TJ["loss_model"]["c"])
L, qop = scada.loss_panel(d, idx, c_loss)
hour = np.asarray(idx.hour + idx.minute / 60.0)
day_index = np.asarray((idx.normalize() - idx.normalize().min()).days)
n_days = int(day_index.max()) + 1
# the emulator is validated on the measured window, where full rainflow of synthetic units is available
stw = PL.Stress(OUT / "mission_profiles.pkl")
Am_w = stw.A(cp0["mp"], cp0["r"], ["base", "amb1", "dbetam", "dbeta", "dbeta2"])
Af_w = PL.emulate(Am_w, fleet, "base") @ w
ref_rates = stw.rates(cp0["mp"], cp0["r"], "base")
Dref = np.median(ref_rates, axis=0)
val = []
for j in rng.choice(n, 40, replace=False):
    k = int(fleet["parent"][j])
    sc = dict(dtheta=float(fleet["dth"][j]), dbeta=float(fleet["dbe"][j] + fleet["dbe_a"][j]))
    T2, L2, op2, _ = mission.transform(sc, T.values[:, k], P[:, k], Q[:, k], L[:, k], qop[:, k], beta[k],
                                       TJ["tau_min"], c_loss, MON["night_q"]["R_night_K_per_kW"], hour)
    okd = ~np.isnan(T.values[:, k])
    valid_k = np.zeros(n_days, bool)
    valid_k[np.unique(day_index[okd])] = True
    okm = valid_k[day_index]
    pr = mission.profile(np.where(okm, T2, np.nan), L2 * okm, op2 & okm, day_index, n_days, cp0["r"])
    D = mission.damage(pr, cp0["mp"], n_days)[:, valid_k].sum(axis=1) / valid_k.sum()
    val.append((float((D / Dref) @ w), float(Af_w[j])))
val = np.array(val)
rel = val[:, 1] / val[:, 0] - 1
res["emulator_validation"] = dict(n=len(val), median_abs_rel_err=float(np.median(np.abs(rel))),
                                  max_abs_rel_err=float(np.max(np.abs(rel))), pairs=val.round(4).tolist())

# ======================================================= 3. pricing: twin vs matched age-only tariff
sys_c = insurance_sys = dict(sigma_z=sp["sigma_z"], p_E=sp["p_E"], k_E=sp["k_E"])


def last_year_g(fac, pH, year, lev):
    """d log Lambda / dT of policy year `year` for an ambient anomaly of +1 K in that year only."""
    lam_r_, eta_ = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
    a_e = (1 - pH) * fac[0] + pH * fac[1]
    r_e = (1 - pH) * fac[2] + pH * fac[3]
    f1 = CL.year_factors(Amech, w, par, LR, RC, (lev[0] + 1.0, lev[1], lev[2]), Dh, dTH)
    a_p = (1 - p0) * fac0[0] + p0 * fac0[1]
    out = []
    for a_last, r_last in ((fac[0], fac[2]), (f1[0], f1[2])):
        ap = np.vstack([np.tile(a_e, (year, 1)), a_last[None, :]])
        rr = np.vstack([np.tile(r_e, (year, 1)), r_last[None, :]])
        out.append(RL.events_path(Af["base"], A_na, ap, rr, rp["psi"], lam_r_, eta_, rp["kappa"], C.RELIAB["t0"][0], a_p)[-1])
    return np.log(out[1] / out[0])


g = last_year_g(fac0, p0, 0, LEV["today"])                     # d log Lambda / dT
NY = 200_000


def simcap(Lam, sysp_, heat=None, gg=None, e=None, sv=None, ny=NY):
    """Portfolio simulation with common random numbers (same seed for every capital comparison)."""
    return INS.portfolio_annual(Lam, fleet["e_day"] if e is None else e, sev if sv is None else sv, sysp_, ny,
                                np.random.default_rng(C.CLIMATE["crn_seed"]), g=gg,
                                sigma_T=C.SYSTEMIC["sigma_T"][0] if gg is not None else 0.0, heat=heat)


sim = simcap(lam_norm, sys_c, heat0, g)
cap = INS.capital(sim["ins"], pol["q"])
prem_dt = INS.premiums(pi, cap["scr"], pol["load"], pol["coc"])
prem_age = np.full(n, prem_dt.mean())                          # matched age-only tariff (same total premium)
ratio = prem_age / prem_dt
order = np.argsort(pi)
lor_x = np.arange(1, n + 1) / n
lor_y = np.cumsum(pi[order]) / pi.sum()
gini = float(1 - 2 * np.trapezoid(lor_y, lor_x))
over = np.maximum(prem_age - prem_dt, 0).sum() / prem_dt.sum()
# one-round adverse selection: low-risk units leave for a twin-priced competitor
leave = prem_dt < 0.95 * prem_age
lr_before = pi.sum() / (prem_age.sum() / (1 + pol["load"]))
lr_after = pi[~leave].sum() / (prem_age[~leave].sum() / (1 + pol["load"]))
res["pricing"] = dict(
    pure_mean=float(pi.mean()), pure_p10=float(np.quantile(pi, .1)), pure_p90=float(np.quantile(pi, .9)),
    prem_dt_mean=float(prem_dt.mean()), prem_dt_p10=float(np.quantile(prem_dt, .1)), prem_dt_p90=float(np.quantile(prem_dt, .9)),
    p90_p10=float(np.quantile(prem_dt, .9) / np.quantile(prem_dt, .1)), gini=gini,
    cross_subsidy_share=float(over), share_dev_25=float(np.mean(np.abs(prem_age / prem_dt - 1) > 0.25)),
    adverse=dict(share_leaving=float(leave.mean()), loss_ratio_planned=float(lr_before), loss_ratio_after=float(lr_after)),
    capital=cap, E_annual_events=float(sim["N"].mean()), lam_mean=float(lam_f.mean()),
    premium_rate_of_replacement_cost=float(prem_dt.mean() / C.COST["pd"][0][2]),
)
# capital decomposition: independent units; + common frailty and ambient; + regional heat seasons; + regime
sim0 = simcap(lam_f, dict(sigma_z=0.0, p_E=0.0, k_E=1.0))
res["pricing"]["capital_independent"] = INS.capital(sim0["ins"], pol["q"])
sim1 = simcap(lam_norm, dict(sigma_z=sp["sigma_z"], p_E=0.0, k_E=1.0), dict(heat0, p=0.0), g)
res["pricing"]["capital_no_regime_no_heat"] = INS.capital(sim1["ins"], pol["q"])
sim2 = simcap(lam_norm, dict(sigma_z=sp["sigma_z"], p_E=0.0, k_E=1.0), heat0, g)
res["pricing"]["capital_no_regime"] = INS.capital(sim2["ins"], pol["q"])
res["pricing"]["heat_share_of_expected_loss"] = float(lam_f.sum() / lam_norm.sum() - 1)
# homogeneous portfolio: same total intensity spread evenly (what an age-only view assumes)
simH = simcap(np.full(n, lam_norm.mean()), sys_c,
              dict(p=p0, region=np.zeros(n, int), ratio=np.full(n, lam_heat.sum() / lam_norm.sum()), n_draw=NREG),
              np.full(n, np.average(g, weights=lam_f)), e=np.full(n, fleet["e_day"].mean()))
res["pricing"]["capital_homogeneous"] = INS.capital(simH["ins"], pol["q"])
res["pricing"]["lam_first_year_nhpp"] = float(lam_f.mean())
res["pricing"]["expected_events_nhpp"] = float(lam_f.sum())
res["pricing"]["expected_events_with_regime"] = float(lam_f.sum() * mbar)
res["pricing"]["mbar"] = mbar

# ======================================================= 4. lifecycle: Brown-Proschan recurrent failures
lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
YRS = C.RELIAB["horizon"][0]
NS = 400
mult, _ = INS.systemic_multipliers(NS * YRS, sp["sigma_z"], sp["p_E"], sp["k_E"], rng)
mult = mult.reshape(NS, YRS)
Nbp, Rbp = RL.simulate_bp(A_na, C.RELIAB["t0"][0], YRS, rp["psi"], lam_r, eta, rp["kappa"],
                          C.RELIAB["cls_p"][0][2], NS, rng, year_mult=mult)
nhpp = DC.window_events(A_na, A_na, rp, YRS)                       # (years, units) minimal-repair expectation
q5 = pd.qcut(A_na, 5, labels=False)
msim = float(mult.mean())                                         # realised mean systemic multiplier
res["lifecycle"] = dict(
    bp_mean_by_year=Nbp.mean(axis=(0, 2)).round(5).tolist(), nhpp_mean_by_year=nhpp.mean(axis=1).round(5).tolist(),
    rel_diff_total=float(Nbp.sum(axis=1).mean() / nhpp.sum(axis=0).mean() - 1),
    mean_multiplier_sim=msim,
    renewal_effect_total=float(Nbp.sum(axis=1).mean() / (msim * nhpp.sum(axis=0).mean()) - 1),
    renewal_effect_by_quintile={int(qq): float(Nbp.sum(axis=1)[:, q5 == qq].mean() /
                                               (msim * nhpp.sum(axis=0)[q5 == qq].mean()) - 1) for qq in range(5)},
    cum10_by_quintile={int(qq): float(Nbp.sum(axis=1)[:, q5 == qq].mean()) for qq in range(5)},
    nhpp10_by_quintile={int(qq): float(nhpp.sum(axis=0)[q5 == qq].mean()) for qq in range(5)},
    repl10_share={int(qq): float((Rbp.sum(axis=1)[:, q5 == qq] > 0).mean()) for qq in range(5)},
    A_quintile_means={int(qq): float(A_na[q5 == qq].mean()) for qq in range(5)},
    p_ge2_by_quintile={int(qq): float((Nbp.sum(axis=1)[:, q5 == qq] >= 2).mean()) for qq in range(5)},
)
pure_traj = {int(qq): (mbar * nhpp[:, q5 == qq].mean(axis=1) * el_f["per_event"]["ins"][q5 == qq].mean()).round(2).tolist()
             for qq in range(5)}
res["lifecycle"]["pure_premium_trajectory"] = pure_traj

# ======================================================= 5. decisions
m1 = el_f["per_event"]
gu_ev = m1["gu"]
c_unpl = C.COST["pd"][0][0] + C.COST["dt_mean"][0][0] * fleet["e_day"] * cp["price"]
beta_med = float(np.median(beta[hidx]))
se_beta = MON["boot"]["se_beta_median"]
SI = DC.fleet_service_inputs(Am, fleet, w, beta_med, cp["svc_eff"], se_beta, rng)
b_true = DC.service_benefit(*SI["true"], fleet["anom"], gu_ev, c_unpl, rp, cp)
b_est = DC.service_benefit(*SI["est"], SI["anom_hat"], gu_ev, c_unpl, rp, cp)
cur = DC.allocation_curves(b_true, b_est, cp["svc_cost"], rng)
vs = DC.voi_summary(cur)
# break-even service cost for anomalous vs structural-only units
res["service"] = dict(summary=vs, benefit_anom_mean=float(b_true[fleet["anom"]].mean()),
                      benefit_struct_mean=float(b_true[~fleet["anom"]].mean()),
                      benefit_struct_p90=float(np.quantile(b_true[~fleet["anom"]], .9)),
                      n_anom=int(fleet["anom"].sum()), svc_cost=cp["svc_cost"],
                      precision_top_anom=float(fleet["anom"][np.argsort(-b_est)[:int(fleet["anom"].sum())]].mean()))
# service at detection vs at inspection for the anomaly type observed in the data
tau_dt, tau_in = C.COST["dt_delay"][0], C.COST["insp_delay"][0]
A0, An, _ = SI["true"]
an = fleet["anom"]
dlam = DC.window_events(An[an], A0[an], rp, 1)[0] - DC.window_events(An[an], An[an], rp, 1)[0]
cost_delay = lambda tau: dlam * tau * gu_ev[an] + (1 - np.exp(-cp["r_esc"] * tau)) * c_unpl[an]
res["detection"] = dict(cost_dt=float(cost_delay(tau_dt).mean()), cost_insp=float(cost_delay(tau_in).mean()),
                        value_per_anom=float((cost_delay(tau_in) - cost_delay(tau_dt)).mean()),
                        value_portfolio=float((cost_delay(tau_in) - cost_delay(tau_dt)).sum()),
                        A_anom_ratio=float((A0[an] / An[an]).mean()))

# ---- reactive power and curtailment trade-offs (10-year NPV per unit, portfolio medians)
H = YRS
dfac = DC.disc(H, C.COST["disc"][0])
par = fleet["parent"]


def annual_extra(scen, key):
    return np.array([st.extra[(SN[p], scen)][key] for p in par]) / valid_days[par] * 365.0


def scen_npv(scen):
    A_s = PL.emulate(Am, fleet, scen, -fleet["dbe_a"]) @ w
    dl = (dfac[:, None] * (DC.window_events(A_na, A_s, rp, H) - DC.window_events(A_na, A_na, rp, H))).sum(axis=0)
    wear = dl * gu_ev
    base_kvarh = annual_extra("base", "kvarh")
    kvarh = annual_extra(scen, "kvarh") - base_kvarh
    dE = annual_extra(scen, "kwh_lost") + annual_extra(scen, "dloss_kwh_day") + annual_extra(scen, "dloss_kwh_night") \
        - annual_extra("base", "kwh_lost") - annual_extra("base", "dloss_kwh_day") - annual_extra("base", "dloss_kwh_night")
    return dict(wear=wear, energy=dE * cp["price"] * dfac.sum(), kvarh=kvarh * dfac.sum(), kwh=dE * dfac.sum(),
                dlam_rel=float(np.median(A_s / A_na)))


RQ = {}
for s in ("pf95", "pf90", "qnight"):
    r_ = scen_npv(s)
    okq = r_["kvarh"] > 1
    kv = r_["kvarh"][okq].sum() / 1e3
    RQ[s] = dict(wear_eur_per_Mvarh=float(r_["wear"][okq].sum() / kv),          # portfolio aggregate
                 energy_eur_per_Mvarh=float(r_["energy"][okq].sum() / kv),
                 wear_share=float(r_["wear"][okq].sum() / (r_["wear"][okq].sum() + r_["energy"][okq].sum())),
                 wear_eur_per_Mvarh_unit_median=float(np.median(r_["wear"][okq] / r_["kvarh"][okq] * 1e3)),
                 wear_p90=float(np.quantile(r_["wear"][okq] / r_["kvarh"][okq] * 1e3, .9)),
                 A_mult_median=r_["dlam_rel"], wear_npv_unit=float(np.median(r_["wear"])),
                 wear_npv_unit_mean=float(r_["wear"][okq].mean()),
                 Mvarh_per_unit_yr_mean=float(r_["kvarh"][okq].mean() / dfac.sum() / 1e3),
                 Mvarh_per_unit_yr=float(np.median(r_["kvarh"][okq]) / dfac.sum() / 1e3))
res["reactive"] = RQ
CU = {}
for s in ("cap160", "cap142"):
    r_ = scen_npv(s)
    mwh = r_["kwh"].sum() / 1e3                     # discounted MWh not delivered (curtailment net of loss change)
    CU[s] = dict(MWh_lost_unit_yr=float(np.median(r_["kwh"]) / dfac.sum() / 1e3),
                 wear_saving_npv=float(-r_["wear"].sum()),
                 energy_cost_npv=float(r_["energy"].sum()),
                 wear_saving_eur_per_MWh=float(-r_["wear"].sum() / max(mwh, 1e-9)),
                 wear_share_of_energy_cost=float(-r_["wear"].sum() / max(r_["energy"].sum(), 1e-9)),
                 A_mult_median=r_["dlam_rel"])
res["curtail"] = CU

# ---- deductible and waiting-period design
DED = [0.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]
WAIT = [0.0, 2.0, 7.0]
dd = []
for wt in WAIT:
    for de in DED:
        sv = dict(sev, ded=de, wait=wt)
        elx = PL.expected_loss(lam_f * mbar, fleet["e_day"], sv)
        sx = simcap(lam_norm, sys_c, heat0, g, sv=sv, ny=60_000)
        cx = INS.capital(sx["ins"], pol["q"])
        pr = INS.premiums(elx["ins"], cx["scr"], pol["load"], pol["coc"])
        # owner's retained loss distribution per unit-year (simulate events of a median unit)
        dd.append(dict(ded=de, wait=wt, premium_mean=float(pr.mean()), pure_mean=float(elx["ins"].mean()),
                       retained_mean=float(elx["ret"].mean()), owner_total=float(pr.mean() + elx["ret"].mean()),
                       scr=cx["scr"], scr_over_mean=cx["scr"] / cx["mean"],
                       premium_top_decile=float(np.quantile(pr, .9)), premium_bottom_decile=float(np.quantile(pr, .1))))
res["deductible"] = dd

# ---- scenario capital (fleet-wide operating policies)
SC = {}
for s in ("pf90", "qnight", "amb2", "cap142"):
    lam_s = lam_norm * PL.policy_year(Af[s] / Af["base"] * A_na, rp, A_past=A_na) / PL.policy_year(A_na, rp, A_past=A_na)
    sx = simcap(lam_s, sys_c, heat0, g)
    cx = INS.capital(sx["ins"], pol["q"])
    SC[s] = dict(mean=cx["mean"], scr=cx["scr"], mean_rel=cx["mean"] / cap["mean"], scr_rel=cx["scr"] / cap["scr"])
# service policy at the twin-optimal budget
pick = np.argsort(-b_est)[:vs["B_dt"]]
A_after = SI["true"][1].copy()
A_after[pick] = SI["true"][2][pick]
lam_svc = lam_norm * PL.policy_year(A_after, rp, A_past=A_na) / lam_old
sx = simcap(lam_svc, sys_c, heat0, g)
cx = INS.capital(sx["ins"], pol["q"])
SC["service_dt"] = dict(mean=cx["mean"], scr=cx["scr"], mean_rel=cx["mean"] / cap["mean"], scr_rel=cx["scr"] / cap["scr"])
res["scenario_capital"] = SC

# ======================================================= 6. climate stress and accumulation
m_ins = el_f["per_event"]["ins"]
region_div = fleet["plant"] // (C.FLEET["n_plants"] // C.CLIMATE["n_regions_div"])
CLIM, CLIM_ARR = {}, {}
for name, lev in LEV.items():
    fac = CL.year_factors(Amech, w, par, LR, RC, lev, Dh, dTH)
    pH = CL.heat_prob(lev)
    path = CL.expected_path(Af["base"], A_na, fac, pH, rp, YRS, fac0, p0)          # (Y, n) expected events
    loss = mbar * (path * m_ins).sum(axis=1)                                      # expected insured loss per year
    out = dict(level=list(lev), p_H=pH, events_per_unit=path.mean(axis=1).round(5).tolist(),
               loss_path=loss.round(1).tolist(), loss_10yr=float(loss.sum()),
               heat_year_A_mult_median=float(np.median(fac[1] / fac[0])),
               heat_year_A_mult_p90=float(np.quantile(fac[1] / fac[0], .9)),
               heat_year_r_mult_median=float(np.median(fac[3] / fac[2])),
               chronic_A_mult_median=float(np.median(fac[0])))
    for yr in (0, YRS - 1):
        ln, lh = CL.year_lams(Af["base"], A_na, fac, pH, rp, yr, fac0, p0)
        gg = last_year_g(fac, pH, yr, lev)
        out[f"y{yr + 1}_heat_ratio_portfolio"] = float(lh.sum() / ln.sum())
        for tag, region in (("regional", np.zeros(n, int)), ("diversified", region_div)):
            sx = simcap(ln, sys_c, dict(p=pH, region=region, ratio=lh / ln, n_draw=NREG), gg)
            out[f"y{yr + 1}_{tag}"] = INS.capital(sx["ins"], pol["q"])
    CLIM[name] = out
    CLIM_ARR[name] = loss
today = np.array(CLIM["today"]["loss_path"])
for name in LEV:
    L_ = np.array(CLIM[name]["loss_path"])
    CLIM[name]["shortfall_path"] = (L_ - today).round(1).tolist()
    CLIM[name]["shortfall_10yr_pct"] = float((L_ - today).sum() / today.sum())
    CLIM[name]["shortfall_y10_pct"] = float(L_[-1] / today[-1] - 1)
    for yr in (1, YRS):
        r_, d_ = CLIM[name][f"y{yr}_regional"], CLIM[name][f"y{yr}_diversified"]
        CLIM[name][f"y{yr}_accumulation_ratio"] = r_["scr"] / d_["scr"]
res["climate"] = CLIM

# ======================================================= 7. comparators: what an insurer could do without the twin
import comparators as CMP
true = pi
coef = CMP.yield_fit(fleet["e_day"], pi)
T_age = np.ones(n)
T_yield = CMP.yield_tariff(fleet["e_day"], coef)
se_b, se_t = MON["boot"]["se_beta_median"], MON["boot"]["se_theta_median"]


def twin_tariff(rng_, fl=fleet):
    fh = dict(fl)
    fh["dth"] = fl["dth"] + rng_.normal(0.0, se_t, n)
    fh["dbe"] = fl["dbe"] + rng_.normal(0.0, se_b, n)
    fh["dbe_a"] = np.where(fl["anom"], np.maximum(fl["dbe_a"] + rng_.normal(0.0, se_b, n), 0.0), 0.0)
    Amh = PL.emulate(Am, fh, "base")
    Ah = Amh @ w
    Anah = PL.emulate(Am, fh, "base", -fh["dbe_a"]) @ w
    fach = CL.year_factors(Amh, w, par, LR, RC, LEV["today"], Dh, dTH)
    ln_, lh_ = CL.year_lams(Ah, Anah, fach, p0, rp, 0, fach, p0)
    return ((1 - p0) * ln_ + p0 * lh_) * mbar * m_ins


REP = 200
acc = {k: [] for k in ("twin", "experience5", "experience10")}
adv = {k: [] for k in ("age", "yield", "experience5")}
Zs = []
for r_ in range(REP):
    Tt = twin_tariff(rng)
    acc["twin"].append(CMP.metrics(Tt, true))
    Te5, Z5 = CMP.experience(lam_f * mbar, m_ins, fleet["plant"], 5, rng)
    Te10, _ = CMP.experience(lam_f * mbar, m_ins, fleet["plant"], 10, rng)
    acc["experience5"].append(CMP.metrics(Te5, true))
    acc["experience10"].append(CMP.metrics(Te10, true))
    Zs.append(Z5.mean())
    for k, T_ in (("age", T_age), ("yield", T_yield), ("experience5", Te5)):
        adv[k].append(CMP.adverse(T_, Tt, true))
avg = lambda L_: {kk: float(np.mean([d_[kk] for d_ in L_])) for kk in L_[0]}
COMP = dict(age=CMP.metrics(T_age, true), yield_=CMP.metrics(T_yield, true), yield_elasticity=float(coef[1]),
            twin=avg(acc["twin"]), experience5=avg(acc["experience5"]), experience10=avg(acc["experience10"]),
            credibility_Z_plant_5yr=float(np.mean(Zs)),
            adverse={k: avg(v) for k, v in adv.items()})
# unit-level credibility (Buhlmann, Poisson): k = E[lambda] / Var(lambda)
kbu = (lam_f * mbar).mean() / (lam_f * mbar).var()
COMP["credibility_unit"] = dict(k_years=float(kbu), Z_10yr=float(10 / (10 + kbu)), Z_20yr=float(20 / (20 + kbu)))
res["comparators"] = COMP

(OUT / "central.json").write_text(json.dumps(res, indent=1, default=float))
np.savez_compressed(OUT / "central_arrays.npz", A_f=Af["base"], A_na=A_na, lam_f=lam_f, pi=pi, prem_dt=prem_dt,
                    T_yield=CMP.rescale(T_yield, true), T_twin=CMP.rescale(twin_tariff(np.random.default_rng(7)), true),
                    T_exp5=CMP.rescale(CMP.experience(lam_f * mbar, m_ins, fleet["plant"], 5, np.random.default_rng(8))[0], true),
                    clim_today=CLIM_ARR["today"], clim_2C=CLIM_ARR["2C"], clim_4C=CLIM_ARR["4C"], plant=fleet["plant"],
                    prem_age=prem_age, loss_ins=sim["ins"], loss_ind=sim0["ins"], parent=fleet["parent"],
                    anom=fleet["anom"], e_day=fleet["e_day"], b_true=b_true, b_est=b_est,
                    cur_B=cur["B"], cur_dt=cur["dt"], cur_or=cur["oracle"], cur_rnd=cur["random"],
                    Nbp_cum=Nbp.sum(axis=1), q5=q5, dth=fleet["dth"], dbe=fleet["dbe"], dbe_a=fleet["dbe_a"],
                    A_pf90=Af["pf90"], A_qn=Af["qnight"], A_cap142=Af["cap142"], A_amb2=Af["amb2"])
print(json.dumps({k: v for k, v in res.items() if k in ("pricing", "climate", "comparators")}, indent=1, default=float)[:9000])
print("emulator:", {k: v for k, v in res["emulator_validation"].items() if k != "pairs"})
print("drivers:", res["measured"]["driver_regression"], "A range", res["measured"]["A_range"], res["measured"]["lam_ratio_max_min"])
