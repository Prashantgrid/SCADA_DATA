"""Stage 4: probabilistic sensitivity analysis over all uncertain inputs (Latin hypercube), with partial rank
correlation coefficients (PRCC) and given-data first-order indices, capital under parameter uncertainty, and a
conditional simulation assessment of the twin tariff: each draw is a 'true world'; the twin and GLM tariffs are built with
the central model only, experience rating sees claims simulated in the true world."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm, qmc, rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import climate as CL
import comparators as CMP
import config as C
import decisions as DC
import insurance as INS
import pipeline as PL
import reliability as RL
import scada

OUT = scada.ROOT / "out"
N_DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(C.SEED + 4)
TJ = json.loads((OUT / "thermal.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
st = PL.load_stress(OUT)
SN = st.SN
CA = np.load(OUT / "central_arrays.npz")
CJ = json.loads((OUT / "central.json").read_text())
feat = pd.DataFrame(MON["features"]).set_index("SN")
e_day = feat.loc[SN, "E_day_kWh"].values * getattr(st, "e_ratio", 1.0)   # annual mean daily energy
ANOM, QUNIT = MON["anomaly_unit"], MON["night_q"]["unit"]
healthy = [s for s in SN if s not in (ANOM, QUNIT)]
parents = [s for s in SN if s != ANOM]
theta = np.array([TJ["theta"][s] for s in SN])
beta = np.array([TJ["beta"][s] for s in SN])
fleet = PL.build_fleet(SN, theta, beta, e_day, parents, np.random.default_rng(C.SEED + 3),
                       n_units=C.FLEET["n_units"], n_plants=C.FLEET["n_plants"], site_sd=C.FLEET["site_sd"][0],
                       anom_share=C.FLEET["anom_share"][0], anom_dbeta=C.FLEET["anom_dbeta"][0], bw_from=healthy)
n = len(fleet["parent"])
par = fleet["parent"]
assert np.allclose(fleet["dth"], CA["dth"]), "fleet must match the central run"
u_anom = np.random.default_rng(C.SEED + 5).random(n)
mag_anom = np.random.default_rng(C.SEED + 6).uniform(*C.FLEET["anom_dbeta"][0], n)
beta_med = float(np.median(beta[[SN.index(s) for s in healthy]]))
se_beta, se_theta = MON["boot"]["se_beta_median"], MON["boot"]["se_theta_median"]
LEV = C.CLIMATE["levels"]
p0 = CL.heat_prob(LEV["today"])
SCN = ["base", "pf90", "qnight", "cap142", "dbeta", "dbeta2", "dbetam"] + CL.SCEN[1:]
pol = {k: C.POLICY[k][0] for k in C.POLICY}
H = C.RELIAB["horizon"][0]
dfac = DC.disc(H, C.COST["disc"][0])
valid_days = st.valid_days

# ---------------------------------------------------------------- sampling design
names = ["r_jh", "b1", "n_cm", "Ea_s", "Ea_a", "w_bond", "w_solder", "lam_bar", "rho_w", "psi", "kappa",
         "pd_scale", "dt_scale", "price", "svc_cost", "svc_eff", "r_esc", "sigma_z", "p_E", "k_E", "anom_share",
         "E_r", "D", "dT_H0", "cloud_amp", "sigma_win"]
U = qmc.LatinHypercube(d=len(names) + 1, seed=C.SEED).random(N_DRAWS)


def uni(u, lo, hi):
    return lo + (hi - lo) * u


draws = []
for i in range(N_DRAWS):
    u = dict(zip(names + ["_w3"], U[i]))
    gr = C.GRID_RJH
    x = dict(r_jh=gr[min(int(u["r_jh"] * len(gr)), len(gr) - 1)])
    for k in ("b1", "n_cm", "Ea_s", "Ea_a"):
        x[k] = uni(u[k], *C.MISSION[k][1][1:])
    a = np.array(C.MISSION["w"][0]) * C.MISSION["w"][1][1]
    gg = np.array([gamma.ppf(u["w_bond"], a[0]), gamma.ppf(u["w_solder"], a[1]), gamma.ppf(u["_w3"], a[2])])
    x["w"] = gg / gg.sum()
    x["w_bond"], x["w_solder"] = x["w"][0], x["w"][1]
    med, sl = C.RELIAB["lam_bar"][1][1:]
    x["lam_bar"] = float(np.exp(np.log(med) + sl * norm.ppf(u["lam_bar"])))
    for k in ("rho_w", "psi", "kappa"):
        x[k] = uni(u[k], *C.RELIAB[k][1][1:])
    x["pd_scale"] = uni(u["pd_scale"], *C.COST["pd"][1][1:])
    x["dt_scale"] = uni(u["dt_scale"], *C.COST["dt_mean"][1][1:])
    for k in ("price", "svc_cost", "svc_eff", "r_esc"):
        x[k] = uni(u[k], *C.COST[k][1][1:])
    for k in ("sigma_z", "p_E", "k_E"):
        x[k] = uni(u[k], *C.SYSTEMIC[k][1][1:])
    x["anom_share"] = uni(u["anom_share"], *C.FLEET["anom_share"][1][1:])
    for k in ("E_r", "D", "dT_H0"):
        x[k] = uni(u[k], *C.CLIMATE[k][1][1:])
    for k in ("cloud_amp", "sigma_win"):
        x[k] = uni(u[k], *C.SEASON[k][1][1:])
    draws.append(x)
eps_win = np.random.default_rng(C.SEED + 7).standard_normal((N_DRAWS, len(SN)))   # window-to-year errors

# ---------------------------------------------------------------- central model (what the twin-based insurer uses)
cp0 = PL.central_params()
st.amp = 1.0
Ac = np.array(CJ["measured"]["A"])
Am_c = st.A(cp0["mp"], cp0["r"], SCN)
LR_c = CL.log_ratio_curves(Am_c)
RC_c = CL.random_curves(st, C.CLIMATE["E_r"][0])
sev_c = PL.sev_params(cp0["cp"], pol)
m_ins_c = PL.expected_loss(np.ones(n), fleet["e_day"], sev_c)["per_event"]["ins"]
pi_c = CA["pi"]
coef_yield = CMP.yield_fit(fleet["e_day"], pi_c)
T_yield = CMP.yield_tariff(fleet["e_day"], coef_yield)
# further market-practice GLM plans fitted at the central model (no twin): cubic in log energy, and log energy plus
# the mean on-grid cabinet temperature that SCADA reports for each unit
import parametric as PM
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
assert list(TA["SN"]) == SN
Tm = np.nanmean(np.where(TA["mask"], TA["Tv"], np.nan), axis=0)
Fm = np.nanmean(np.where(TA["mask"], TA["F"], np.nan), axis=0)
le_c = np.log(fleet["e_day"])
coef_y3 = np.polyfit(le_c, np.log(pi_c), 3)
T_y3 = np.exp(np.polyval(coef_y3, le_c))
Tbar_c = Tm[par] + fleet["dth"] + (fleet["dbe"] + fleet["dbe_a"]) * Fm[par]
coef_pt = np.linalg.lstsq(np.column_stack([np.ones(n), le_c, Tbar_c]), np.log(pi_c), rcond=None)[0]
# frozen parametric design: tiers placed on the central model (identical to stage 7)
Amech_c = PL.emulate(Am_c, fleet, "base")
A_now_c = Amech_c @ cp0["w"]
A_na_c = PL.emulate(Am_c, fleet, "base", -fleet["dbe_a"]) @ cp0["w"]
fac0_c = CL.year_factors(Amech_c, cp0["w"], par, LR_c, RC_c, LEV["today"], C.CLIMATE["D"][0], C.CLIMATE["dT_H0"][0])
mbar_c = 1.0 + cp0["sp"]["p_E"] * (cp0["sp"]["k_E"] - 1.0)
EXC_c = PM.heat_excess(A_now_c, A_na_c, Amech_c, cp0["w"], par, LR_c, RC_c, fac0_c, p0, cp0["rp"], mbar_c, m_ins_c,
                       PM.X_DESIGN)
G_c = EXC_c.sum(axis=1) / pi_c.sum()
edges_c, pays_c = PM.design_tiers(PM.X_DESIGN, G_c)
fr_c, spar_c = PM.structures(PM.X_DESIGN, G_c, PM.X_EVAL)        # frozen structures (central model)
w_gen = fleet["e_day"] / fleet["e_day"].mean()


def today_lam(Am, w, fl, LR, RC, rp, D, dT):
    Amech = PL.emulate(Am, fl, "base")
    A_now = Amech @ w
    A_na = PL.emulate(Am, fl, "base", -fl["dbe_a"]) @ w
    fac = CL.year_factors(Amech, w, par, LR, RC, LEV["today"], D, dT)
    ln, lh = CL.year_lams(A_now, A_na, fac, p0, rp, 0, fac, p0)
    return ln, lh, A_now, A_na, Amech, fac


def annual_extra(scen, key):
    return np.array([st.extra[(SN[p], scen)][key] for p in par]) / valid_days[par] * 365.0


EX = {s: {k: annual_extra(s, k) for k in ("kvarh", "kwh_lost", "dloss_kwh_day", "dloss_kwh_night")}
      for s in ("base", "pf90", "qnight", "cap142")}

Y, LAMN, HRAT, SEVS, GTS = [], [], [], [], []
for i, x in enumerate(draws):
    mp = dict(b1=x["b1"], b2=C.MISSION["b2"][0], n_cm=x["n_cm"], Ea_s=x["Ea_s"], Ea_a=x["Ea_a"])
    rp = {k: x[k] for k in ("lam_bar", "rho_w", "psi", "kappa")}
    cp = dict(price=x["price"], pd_scale=x["pd_scale"], dt_scale=x["dt_scale"], svc_cost=x["svc_cost"],
              svc_eff=x["svc_eff"], r_esc=x["r_esc"])
    st.amp = x["cloud_amp"]
    Am = st.A(mp, x["r_jh"], SCN)
    # true annual stress of each measured unit differs from the reconstructed one (window-to-year error, NIST)
    ew = np.exp(x["sigma_win"] * eps_win[i])[:, None]
    Am = {sn: v * ew for sn, v in Am.items()}
    w = x["w"]
    fl = dict(fleet)
    anom = u_anom < x["anom_share"]
    fl["anom"], fl["dbe_a"] = anom, np.where(anom, mag_anom, 0.0)
    fl["beta_true"] = fleet["beta_true"] - fleet["dbe_a"] + fl["dbe_a"]
    LR, RC = CL.log_ratio_curves(Am), CL.random_curves(st, x["E_r"])
    ln, lh, A_now, A_na, Amech, fac0 = today_lam(Am, w, fl, LR, RC, rp, x["D"], x["dT_H0"])
    mbar = 1.0 + x["p_E"] * (x["k_E"] - 1.0)
    lam = ((1 - p0) * ln + p0 * lh) * mbar                       # includes the expected regime load
    sev = PL.sev_params(cp, pol)
    el = PL.expected_loss(lam, fl["e_day"], sev)
    pi = el["ins"]
    Ameas = Am["base"] @ w
    # capital (plug-in for this draw, today's climate)
    fac1 = CL.year_factors(Amech, w, par, LR, RC, (1.0, 1.0, 0.0), x["D"], x["dT_H0"])
    ln1, _ = CL.year_lams(A_now, A_na, fac1, p0, rp, 0, fac0, p0)
    gT = np.log(ln1 / ln)
    sysp = dict(sigma_z=x["sigma_z"], p_E=x["p_E"], k_E=x["k_E"])
    heat = dict(p=p0, region=np.zeros(n, int), ratio=lh / ln, n_draw=C.CLIMATE["n_regions_div"])
    sim = INS.portfolio_annual(ln, fl["e_day"], sev, sysp, 20_000, rng, g=gT, sigma_T=C.SYSTEMIC["sigma_T"][0], heat=heat)
    cap = INS.capital(sim["ins"], pol["q"])
    prem = INS.premiums(pi, cap["scr"], pol["load"], pol["coc"])
    # climate: ten-year shortfall of a today-priced portfolio and one-year capital at 2 degC
    m_ins = el["per_event"]["ins"]
    loss = {}
    for lv in ("today", "2C", "4C"):
        fac = CL.year_factors(Amech, w, par, LR, RC, LEV[lv], x["D"], x["dT_H0"])
        path = CL.expected_path(A_now, A_na, fac, CL.heat_prob(LEV[lv]), rp, H, fac0, p0)
        loss[lv] = mbar * (path * m_ins).sum()
        if lv == "2C":
            l2n, l2h = CL.year_lams(A_now, A_na, fac, CL.heat_prob(LEV[lv]), rp, 0, fac0, p0)
            s2 = INS.portfolio_annual(l2n, fl["e_day"], sev, sysp, 20_000, rng, g=gT, sigma_T=C.SYSTEMIC["sigma_T"][0],
                                      heat=dict(p=CL.heat_prob(LEV[lv]), region=np.zeros(n, int), ratio=l2h / l2n,
                                                n_draw=C.CLIMATE["n_regions_div"]))
            scr2 = INS.capital(s2["ins"], pol["q"])["scr"]
    # service / value of information
    gu_ev = el["per_event"]["gu"]
    c_unpl = C.COST["pd"][0][0] * x["pd_scale"] + C.COST["dt_mean"][0][0] * x["dt_scale"] * fl["e_day"] * x["price"]
    SI = DC.fleet_service_inputs(Am, fl, w, beta_med, x["svc_eff"], se_beta, rng)
    b_true = DC.service_benefit(*SI["true"], anom, gu_ev, c_unpl, rp, cp)
    b_est = DC.service_benefit(*SI["est"], SI["anom_hat"], gu_ev, c_unpl, rp, cp)
    vs = DC.voi_summary(DC.allocation_curves(b_true, b_est, x["svc_cost"], rng))

    # reactive power and curtailment (10-yr NPV, portfolio aggregate)
    def tradeoff(s):
        A_s = PL.emulate(Am, fl, s, -fl["dbe_a"]) @ w
        dl = (dfac[:, None] * (DC.window_events(A_na, A_s, rp, H) - DC.window_events(A_na, A_na, rp, H))).sum(axis=0)
        wear = dl * gu_ev
        kv = (EX[s]["kvarh"] - EX["base"]["kvarh"]) * dfac.sum()
        dE = sum(EX[s][k] - EX["base"][k] for k in ("kwh_lost", "dloss_kwh_day", "dloss_kwh_night")) * dfac.sum()
        return wear, kv, dE
    wr, kv, dE = tradeoff("pf90")
    ok = kv > 1
    pf_wear = float(wr[ok].sum() / kv[ok].sum() * 1e3)
    pf_share = float(np.sum(wr[ok]) / (np.sum(wr[ok]) + np.sum(dE[ok]) * x["price"]))
    wr, kv, dE = tradeoff("qnight")
    ok = kv > 1
    qn_share = float(np.sum(wr[ok]) / (np.sum(wr[ok]) + np.sum(dE[ok]) * x["price"]))
    wr, _, dE = tradeoff("cap142")
    cu_eur_mwh = float(-wr.sum() / max(dE.sum() / 1e3, 1e-9))

    # comparators in this true world: twin built on the central model (with estimation noise), energy GLM
    # with central elasticity, plant-level experience rating on claims simulated in the true world
    fh = dict(fl)
    fh["dth"] = fl["dth"] + rng.normal(0.0, se_theta, n)
    fh["dbe"] = fl["dbe"] + rng.normal(0.0, se_beta, n)
    fh["dbe_a"] = np.where(anom, np.maximum(fl["dbe_a"] + rng.normal(0.0, se_beta, n), 0.0), 0.0)
    lnc, lhc, *_ = today_lam(Am_c, cp0["w"], fh, LR_c, RC_c, cp0["rp"], C.CLIMATE["D"][0], C.CLIMATE["dT_H0"][0])
    T_twin = ((1 - p0) * lnc + p0 * lhc) * m_ins_c              # scale-free: tariffs are rescaled to the truth
    T_exp, _ = CMP.experience(lam, m_ins_c, fl["plant"], 5, rng)
    cm = {k: CMP.metrics(T, pi) for k, T in (("age", np.ones(n)), ("yield", T_yield), ("exp5", T_exp), ("twin", T_twin))}
    Tbar = Tm[par] + fl["dth"] + (fl["dbe"] + fl["dbe_a"]) * Fm[par]          # measured in this world (true cooling)
    T_pt = np.exp(coef_pt[0] + coef_pt[1] * le_c + coef_pt[2] * Tbar)
    r_tw = T_twin / T_twin.mean()
    cm["twin055"] = CMP.metrics(1.0 + 0.55 * (r_tw - 1.0), pi)
    cm["twin050"] = CMP.metrics(1.0 + 0.50 * (r_tw - 1.0), pi)
    cm["yield3"] = CMP.metrics(T_y3, pi)
    cm["prodtemp"] = CMP.metrics(T_pt, pi)
    # frozen parametric heat-trigger design evaluated in this world (class level known from pooled claims)
    EXf = PM.heat_excess(A_now, A_na, Amech, w, par, LR, RC, fac0, p0, rp, mbar, m_ins, PM.X_DESIGN)
    evm = np.isin(PM.X_DESIGN, PM.X_EVAL)
    EXd = EXf[evm]
    W_alloc = dict(limit=np.ones(n), generation=w_gen, dt=T_twin / T_twin.mean())
    des = PM.design_matrix(fr_c, pi.mean(), W_alloc)
    brp = {f"br_{k}": PM.basis_risk(EXd, v) for k, v in des.items()}
    brp.update({f"brp_{k}": PM.basis_risk(EXd, v, fl["plant"]) for k, v in des.items()})
    # same designs with the structures re-calibrated on this world's own curve (heat sensitivity known from claims)
    Gd = EXf.sum(axis=1) / pi.sum()
    desr = PM.design_matrix(PM.structures(PM.X_DESIGN, Gd, PM.X_EVAL)[0], pi.mean(), W_alloc)
    brp.update({f"brr_{k}": PM.basis_risk(EXd, v) for k, v in desr.items()})
    brp["heat_excess_4K_frac"] = float(EXd[list(PM.X_EVAL).index(4.0)].sum() / pi.sum())

    Y.append(dict(
        premium_p90_p10=float(np.quantile(prem, .9) / np.quantile(prem, .1)),
        rank_rho=float(spearmanr(pi, pi_c)[0]),
        pure_mean=float(pi.mean()), premium_mean=float(prem.mean()),
        scr_over_mean=cap["scr"] / cap["mean"],
        cross_subsidy=float(np.maximum(prem.mean() - prem, 0).sum() / prem.sum()),
        voi=vs["voi"], voi_per_unit=vs["voi"] / n,
        pf90_wear_eur_Mvarh=pf_wear, pf90_wear_share=pf_share, qn_wear_share=qn_share,
        curtail_wear_eur_MWh=cu_eur_mwh,
        A_meas_max_min=float(Ameas.max() / Ameas.min()),
        meas_rank_rho=float(spearmanr(Ameas, Ac)[0]),
        mis_age=cm["age"]["misalloc"], mis_yield=cm["yield"]["misalloc"], mis_exp5=cm["exp5"]["misalloc"],
        mis_twin=cm["twin"]["misalloc"], rho_twin=cm["twin"]["rho"], rho_yield=cm["yield"]["rho"],
        mis_twin055=cm["twin055"]["misalloc"], mis_twin050=cm["twin050"]["misalloc"],
        mis_yield3=cm["yield3"]["misalloc"], mis_prodtemp=cm["prodtemp"]["misalloc"], **brp,
        clim_short_2C=float(loss["2C"] / loss["today"] - 1), clim_short_4C=float(loss["4C"] / loss["today"] - 1),
        clim_scr_2C=float(scr2 / cap["scr"]),
    ))
    LAMN.append(ln)
    HRAT.append(lh / ln)
    GTS.append(gT)
    SEVS.append(dict(pd_scale=x["pd_scale"], dt_scale=x["dt_scale"], price=x["price"], k_E=x["k_E"],
                     sigma_z=x["sigma_z"], p_E=x["p_E"]))
    if i % 200 == 0:
        print(i, {k: round(v, 3) for k, v in Y[-1].items()}, flush=True)

X = pd.DataFrame([{k: v for k, v in x.items() if k in names} for x in draws])
Yd = pd.DataFrame(Y)


def prcc(X, y):
    R = np.column_stack([rankdata(X[c]) for c in X.columns])
    ry = rankdata(y)
    out = {}
    for j, c in enumerate(X.columns):
        Z = np.column_stack([np.ones(len(ry)), np.delete(R, j, axis=1)])
        ex = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        out[c] = float(np.corrcoef(ex, ey)[0, 1])
    return out


def first_order(X, y, bins=20):
    """Given-data first-order index S_i = Var(E[y|x_i]) / Var(y) by equal-count binning."""
    out = {}
    vy = np.var(y)
    for c in X.columns:
        q = pd.qcut(X[c].rank(method="first"), bins, labels=False)
        m = pd.Series(y).groupby(q).mean()
        cnt = pd.Series(y).groupby(q).size()
        out[c] = float(np.sum(cnt * (m - y.mean()) ** 2) / len(y) / vy)
    return out


keys = ["premium_p90_p10", "rank_rho", "pure_mean", "scr_over_mean", "voi_per_unit", "pf90_wear_eur_Mvarh",
        "pf90_wear_share", "qn_wear_share", "curtail_wear_eur_MWh", "A_meas_max_min", "meas_rank_rho",
        "mis_twin", "mis_twin055", "mis_twin050", "mis_yield", "clim_short_2C", "clim_short_4C", "clim_scr_2C", "mis_yield3", "mis_prodtemp",
        "br_stepped_dt", "br_stepped_limit"]
res = dict(n=N_DRAWS, summary={k: dict(p05=float(Yd[k].quantile(.05)), p50=float(Yd[k].median()),
                                       p95=float(Yd[k].quantile(.95)), mean=float(Yd[k].mean())) for k in Yd.columns},
           prcc={k: prcc(X, Yd[k].values) for k in keys},
           S1={k: first_order(X, Yd[k].values) for k in keys},
           twin_beats_yield_share=float((Yd.mis_twin < Yd.mis_yield).mean()),
           twin_beats_all_share=float(((Yd.mis_twin < Yd.mis_yield) & (Yd.mis_twin < Yd.mis_exp5)
                                       & (Yd.mis_twin < Yd.mis_age)).mean()),
           twin_beats_all6_share=float(((Yd.mis_twin < Yd.mis_yield) & (Yd.mis_twin < Yd.mis_exp5)
                                        & (Yd.mis_twin < Yd.mis_age) & (Yd.mis_twin < Yd.mis_yield3)
                                        & (Yd.mis_twin < Yd.mis_prodtemp)).mean()),
           twin_beats_yield3_share=float((Yd.mis_twin < Yd.mis_yield3).mean()),
           twin_beats_prodtemp_share=float((Yd.mis_twin < Yd.mis_prodtemp).mean()),
           parametric_design=dict(tier_edges_K=edges_c, tier_payout_frac=pays_c, eval_grid=PM.X_EVAL.tolist(),
                                  structures=spar_c),
           parametric_beat_shares={f"{s}_dt_vs_{a}": float((Yd[f"br_{s}_dt"] < Yd[f"br_{s}_{a}"]).mean())
                                   for s in ("binary", "linear", "stepped") for a in ("limit", "generation")},
           dt_stepped_beats_best_market_share=float((Yd.br_stepped_dt < Yd[[f"br_{s}_{a}" for s in
                                                    ("binary", "linear", "stepped") for a in ("limit", "generation")]]
                                                     .min(axis=1)).mean()))

# ---------------------------------------------------------------- capital with parameter uncertainty
sevd = {k: np.array([s[k] for s in SEVS]) for k in SEVS[0]}
sp0 = cp0["sp"]
sysp_c = dict(sigma_z=sp0["sigma_z"], p_E=sp0["p_E"], k_E=sp0["k_E"])
simP = INS.portfolio_annual(np.array(LAMN), fleet["e_day"], sev_c, sysp_c, 200_000, rng, draws=sevd, g=np.array(GTS),
                            sigma_T=C.SYSTEMIC["sigma_T"][0],
                            heat=dict(p=p0, region=np.zeros(n, int), ratio=np.array(HRAT), n_draw=C.CLIMATE["n_regions_div"]))
capP = INS.capital(simP["ins"], pol["q"])
capC = CJ["pricing"]["capital"]
res["capital_predictive"] = dict(predictive=capP, plugin=capC, scr_ratio=capP["scr"] / capC["scr"],
                                 mean_ratio=capP["mean"] / capC["mean"])
(OUT / "psa.json").write_text(json.dumps(res, indent=1, default=float))
X.assign(**Yd).to_csv(OUT / "psa_draws.csv", index=False)
np.savez_compressed(OUT / "psa_arrays.npz", loss_pred=simP["ins"], mis_age=Yd.mis_age.values,
                    mis_yield=Yd.mis_yield.values, mis_exp5=Yd.mis_exp5.values, mis_twin=Yd.mis_twin.values,
                    mis_yield3=Yd.mis_yield3.values, mis_prodtemp=Yd.mis_prodtemp.values,
                    **{c: Yd[c].values for c in Yd.columns if c.startswith("br")})
print(json.dumps(res["summary"], indent=1)[:4000])
print(json.dumps(res["capital_predictive"], indent=1))
print("twin beats yield:", res["twin_beats_yield_share"], "beats all:", res["twin_beats_all_share"])
for k in keys:
    top = sorted(res["prcc"][k].items(), key=lambda t: -abs(t[1]))[:4]
    print(k, [(a, round(b, 2)) for a, b in top])
