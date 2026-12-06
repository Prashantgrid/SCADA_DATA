"""Stage 5: calibration on the plant's own O&M log (companion study BASE-PV).

The plant's disturbance log (data/site/Data_Gangguan.xlsx; 40 entries, export 14 Jul 2026) records one inverter
failure in the window January 2024 - 14 July 2026: a breaker (MCCB) fault of inverter 4 that began on 14 June 2026
and was still open after 29.4 days. BASE-PV's 30 inverter-event days, 3.49% mean plant production reduction and
18.64 MWh describe this event. The observable the model can reproduce is therefore

    one failure of the 18 inverters in the window (Poisson process with the virtual-age intensity), whose
    downtime is at least 29.4 days (right-censored),

with likelihood  L = exp(-Lambda) * lambda_tot(t_event) * S_D(29.4),  where Lambda is the expected number of failures
of the 18 units over the window (with the expected serial-defect load), lambda_tot the fleet intensity at the event
date and S_D the survival function of the downtime mixture. Normalised likelihoods over the 2,000 PSA draws are
importance weights for site-calibrated distributions. As a consequence check, the production lost during the event
is compared with one unit's output (inverter-equivalent outage days).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import insurance as INS
import reliability as RL
import scada

OUT = scada.ROOT / "out"
S = C.SITE
CJ = json.loads((OUT / "central.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
A = np.array(CJ["measured"]["A"])
SN = CJ["measured"]["SN"]
feat = pd.DataFrame(MON["features"]).set_index("SN")
AJ = json.loads((OUT / "annual.json").read_text())
e_day = feat.loc[SN, "E_day_kWh"].values * np.array([AJ["energy_ratio"][s] for s in SN])
share = e_day / e_day.sum()
d = pd.read_csv(OUT / "psa_draws.csv")
cls = np.array(C.RELIAB["cls_p"][0])
dtm = np.array(C.COST["dt_mean"][0])
cv = C.COST["dt_cv"][0]
t0, t1, te = S["t_start"], S["t_end"], S["t_event"]
xc = S["downtime_censored_days"]

# ---------------------------------------------------------------- the log itself (reported for transparency)
log = pd.read_excel(scada.ROOT / "data" / "site" / "Data_Gangguan.xlsx")
log.columns = ["status", "start", "end", "dur_h", "desc"]
inv = log[log.desc.str.contains("nverter", case=False)]
log_summary = dict(entries=int(len(log)), by_status=log.status.value_counts().to_dict(),
                   inverter_events=[dict(start=str(r.start), end=str(r.end), hours=float(r.dur_h), text=r.desc)
                                    for r in inv.itertuples()],
                   internal_events=[dict(start=str(r.start), hours=float(r.dur_h), text=r.desc)
                                    for r in log[log.status == "Gangguan Dalam"].itertuples()])


K_FAIL = SN.index(S["failed_sn"])          # the operator identified the failed unit (inverter 4 = ES2230160780)


def fleet_terms(r):
    """Expected failures of the 18 units over the window, the fleet intensity at the event date (primary likelihood:
    failure count, timing and censored downtime only) and the identified unit's intensity (sensitivity only)."""
    lam_r, eta = RL.calibrate(r["lam_bar"], r["rho_w"], r["kappa"], C.RELIAB["horizon"][0])
    m = 1 + r["p_E"] * (r["k_E"] - 1)
    Lam = RL.expected_events(t0, t1, A, r["psi"], lam_r, eta, r["kappa"], None).sum() * m
    h = 1e-3
    lam_u = RL.expected_events(te, te + h, A, r["psi"], lam_r, eta, r["kappa"], None) / h * m
    return Lam, float(lam_u.sum()), float(lam_u[K_FAIL])


def surv_downtime(x, dt_scale):
    m, s = INS.ln_par(dtm * dt_scale, cv)
    return float(cls @ (1 - norm.cdf((np.log(x) - m) / s)))


cen = dict(lam_bar=C.RELIAB["lam_bar"][0], rho_w=C.RELIAB["rho_w"][0], kappa=C.RELIAB["kappa"][0],
           psi=C.RELIAB["psi"][0], p_E=C.SYSTEMIC["p_E"][0], k_E=C.SYSTEMIC["k_E"][0])
Lam_c, lte_c, _ = fleet_terms(cen)
S_c = surv_downtime(xc, 1.0)

L = np.zeros(len(d))
L_id = np.zeros(len(d))
LAM = np.zeros(len(d))
SD = np.zeros(len(d))
for i, r in d.iterrows():
    Lam, lte, lte_id = fleet_terms(r)
    SD[i] = surv_downtime(xc, r["dt_scale"])
    LAM[i] = Lam
    L[i] = np.exp(-Lam) * lte * SD[i]
    L_id[i] = np.exp(-Lam) * lte_id * SD[i]
w = L / L.sum()
ess = float(1.0 / np.sum(w ** 2))
w_id = L_id / L_id.sum()                    # sensitivity: failure assigned to the identified unit


def wq(x, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return [float(x[o][min(np.searchsorted(cw, qq), len(x) - 1)]) for qq in q]


# consequence check against the identified failed unit's own output
share_fail = float(share[K_FAIL])
eday_fail = float(e_day[K_FAIL])
red, red_lo, red_hi = S["reduction"]
cols = ["lam_bar", "psi", "dt_scale", "pure_mean", "premium_mean", "scr_over_mean", "premium_p90_p10", "rank_rho", "mis_twin",
        "mis_yield", "clim_short_2C", "voi_per_unit", "pf90_wear_share", "qn_wear_share", "curtail_wear_eur_MWh"]
summ = {c: dict(prior=np.quantile(d[c].values, [0.05, 0.5, 0.95]).tolist(), site=wq(d[c].values, [0.05, 0.5, 0.95]))
        for c in cols}
best = (d.mis_twin.values < np.minimum.reduce([d.mis_yield.values, d.mis_exp5.values, d.mis_age.values])).astype(float)
res = dict(
    site=S, log=log_summary,
    observed=dict(failures=S["n_failures"], downtime_days_at_least=xc, window_years=t1 - t0,
                  failures_per_inverter_year=S["n_failures"] / (S["n_units"] * (t1 - t0)),
                  share_of_unit_output_lost=red / share_fail,
                  share_of_unit_output_lost_ci=[red_lo / share_fail, red_hi / share_fail],
                  energy_share_of_unit=S["energy_mwh"] * 1e3 / (eday_fail * S["event_days"])),
    central=dict(expected_failures=Lam_c, p_exactly_one=float(Lam_c * np.exp(-Lam_c)),
                 p_at_least_one=float(1 - np.exp(-Lam_c)), p_downtime_ge_obs=S_c,
                 mean_downtime_days=float(cls @ dtm)),
    prior=dict(expected_failures=np.quantile(LAM, [0.05, 0.5, 0.95]).tolist(),
               p_downtime_ge_obs=np.quantile(SD, [0.05, 0.5, 0.95]).tolist()),
    posterior=dict(ess=ess, summary=summ, twin_best=dict(prior=float(best.mean()), site=float((w * best).sum())),
                   expected_failures=wq(LAM, [0.05, 0.5, 0.95])),
)
# ---- observed-event severity check (Section 5.4): the logged event against the loss model of an average failing unit
import pipeline as PL
cp0 = PL.central_params()
sev = PL.sev_params(cp0["cp"], cp0["pol"])
mom = INS.event_moments(sev["pd"], sev["dt_mean"], sev["dt_cv"], sev["cls_p"], sev["ded"], sev["wait"],
                        np.array([eday_fail]), sev["price"], sev["limit"], sev["bi_period"])
ind_days = float(mom["ins_bi"][0] / (eday_fail * sev["price"]))           # expected indemnified BI days per failure
obs_days = min(xc, sev["bi_period"]) - sev["wait"]                       # indemnified days of the event so far
res["severity_check"] = dict(
    event_days=S["event_days"], energy_mwh=S["energy_mwh"], eday_fail_kwh=eday_fail,
    share_energy=S["energy_mwh"] * 1e3 / (eday_fail * S["event_days"]),
    share_reduction=[red / share_fail, red_lo / share_fail, red_hi / share_fail],
    measured_value_eur=S["energy_mwh"] * 1e3 * sev["price"],
    full_loss_value_eur=S["event_days"] * eday_fail * sev["price"],
    bi_indemnified_days_so_far=obs_days,
    bi_model_full_loss_eur=obs_days * eday_fail * sev["price"],
    bi_measured_share_eur=obs_days * eday_fail * sev["price"] * S["energy_mwh"] * 1e3 / (eday_fail * S["event_days"]),
    expected_bi_per_failure_eur=float(mom["ins_bi"][0]), expected_pd_per_failure_eur=float(mom["ins_pd"]),
    expected_indemnified_days_per_failure=ind_days, mean_downtime_days=float(cls @ dtm),
    basepv=dict(gross_mwh=239.60, background_mwh=27.63, incremental_mwh=211.98, inverter_mwh=18.64,
                plr_pct_per_yr=1.37, plr_ci=[0.11, 2.61]))

# ---- the failed unit (Section 8.1): where the logged failure sits in the twin's ranking, what the twin saw before it,
# and how many failures a test of the ranking would need
fsn = S["failed_sn"]
k_f = SN.index(fsn)
lam_m = np.array(CJ["measured"]["lam"])
cus = MON["cusum"]
alarm = pd.Timestamp(cus["start_date"]) + pd.Timedelta(days=int(cus["alarm_day"][fsn]))
dsc = scada.load()
dsc["Time"] = pd.to_datetime(dsc["Time"])
dsc["week"] = (dsc["Time"] - dsc["Time"].min()).dt.days // 7
dsc["dT"] = dsc["T"] - dsc.groupby("Time")["T"].transform("median")      # cabinet temperature above the fleet median
uf = dsc[dsc.SN == fsn]
bins = [(-1.0, 1.0), (75.0, 125.0), (125.0, 175.0)]                      # apparent power [kVA]
w0, w1 = int(dsc.week.min()), int(dsc.week.max())
excess = {f"{lo:g}-{hi:g}kVA": [float(uf[(uf.week == w) & (uf.S > lo) & (uf.S <= hi)].dT.median()) for w in (w0, w1)]
          for lo, hi in bins}
# AC side: per-week slope of each phase voltage (minus the fleet median) on output current, first vs last week
onl = dsc[dsc.P > 20].copy()
onl["I"] = onl[["Iac1(A)", "Iac2(A)", "Iac3(A)"]].mean(axis=1)
chg = {}
for ph in (1, 2, 3):
    onl["dU"] = onl[f"Uac{ph}(V)"] - onl.groupby("Time")[f"Uac{ph}(V)"].transform("median")
    sl = {}
    for (sn_, wk), g in onl[onl.week.isin([w0, w1])].groupby(["SN", "week"]):
        sl[(sn_, wk)] = np.polyfit(g["I"], g["dU"], 1)[0] * 1e3            # mV/A = milliohm
    chg[ph] = {sn_: sl[(sn_, w1)] - sl[(sn_, w0)] for sn_ in SN if (sn_, w0) in sl and (sn_, w1) in sl}
ac = {f"phase{ph}": dict(change_mohm=float(c_[fsn]),
                          fleet_range_mohm=[float(min(v for s_, v in c_.items() if s_ != fsn)),
                                            float(max(v for s_, v in c_.items() if s_ != fsn))])
      for ph, c_ in chg.items()}
# power of a test of the ranking: failures spread over the 18 units with intensities proportional to the DT
# intensities (H1) vs equal intensities (H0); Neyman-Pearson likelihood-ratio test at 5%
rng_p = np.random.default_rng(C.SEED + 55)
p1, p0 = lam_m / lam_m.sum(), np.full(len(lam_m), 1.0 / len(lam_m))
llr = np.log(p1 / p0)
pw = {}
for N in (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100):
    crit = np.quantile(rng_p.multinomial(N, p0, size=20000) @ llr, 0.95)
    pw[N] = float(np.mean(rng_p.multinomial(N, p1, size=20000) @ llr > crit))
n80 = min(N for N, v in pw.items() if v >= 0.8)
res["failed_unit"] = dict(
    sn=fsn, cause="burnt terminal at the output breaker (operator)", event_date=S["event_date"],
    A=float(A[k_f]), A_rank=int((A > A[k_f]).sum() + 1), lam=float(lam_m[k_f]), lam_rank=int((lam_m > lam_m[k_f]).sum() + 1),
    lam_over_mean=float(lam_m[k_f] / lam_m.mean()), e_day_rank=int((e_day > e_day[k_f]).sum() + 1),
    e_day_kwh=float(e_day[k_f]), cusum_alarm=str(alarm.date()),
    days_alarm_to_failure=int((pd.Timestamp(S["event_date"]) - alarm).days),
    excess_T_first_last_week=excess, ac_slope_change=ac,
    error_codes_nonzero=int((uf["Error"] != 0).sum()))
# sensitivity of the condition spread to the mechanism weights (Section 8.1): field reports name capacitors, fans and
# communication parts more often than power modules, so shift the weight to non-cycling wear
from scipy.stats import spearmanr
Am = np.array(AJ["A_mech_annual"], float)
A_w = {}
for wv in ((0.30, 0.20, 0.50), (0.15, 0.15, 0.70), (0.10, 0.10, 0.80), (0.0, 0.0, 1.0)):
    a_ = Am @ np.array(wv)
    A_w[",".join(f"{x:.2f}" for x in wv)] = dict(max_over_min=float(a_.max() / a_.min()),
                                                 rank_rho=float(spearmanr(a_, Am @ np.array(C.MISSION["w"][0]))[0]))
res["weights_check"] = A_w
# sensitivity of the site weighting: the failure assigned to the identified unit instead of the fleet
o_ = np.argsort(d["psi"].values)
cw_ = np.cumsum(w_id[o_])
res["site_weighting_identified_unit"] = dict(
    ess=float(1.0 / np.sum(w_id ** 2)),
    psi_median=float(d["psi"].values[o_][min(np.searchsorted(cw_, 0.5), len(d) - 1)]),
    psi_median_fleet_weighting=float(d["psi"].values[o_][min(np.searchsorted(np.cumsum(w[o_]), 0.5), len(d) - 1)]))
# condition ranking with the data available on the alarm date, and before the drift began (first two weeks)
import pickle
import mission
MP = pickle.load(open(OUT / "mission_profiles.pkl", "rb"))
assert MP["SN"] == SN
pm = dict(b1=C.MISSION["b1"][0], b2=C.MISSION["b2"][0], n_cm=C.MISSION["n_cm"][0], Ea_s=C.MISSION["Ea_s"][0],
          Ea_a=C.MISSION["Ea_a"][0])
r0_ = C.MISSION["r_jh"][0]
Dd_ = np.stack([mission.damage(dict(cyc={kk: (v.astype(float) if kk != "day" else v.astype(int))
                                         for kk, v in MP["cyc"][(s_, "base", r0_)].items()},
                                    hist=MP["hist"][(s_, "base")].astype(float)), pm, MP["n_days"]) for s_ in SN])


def A_upto(last_day):
    m_ = MP["valid"].copy()
    m_[:, last_day + 1:] = False
    with np.errstate(invalid="ignore"):
        r_ = (Dd_ * m_[:, None, :]).sum(axis=2) / m_.sum(axis=1)[:, None]
    a_ = (r_ / np.nanmedian(r_, axis=0)) @ np.array(C.MISSION["w"][0])
    ok_ = ~np.isnan(a_)
    o2 = np.argsort(-np.nan_to_num(a_, nan=-1.0))
    return dict(last_day=str((pd.Timestamp(cus["start_date"]) + pd.Timedelta(days=last_day)).date()),
                units=int(ok_.sum()), A=float(a_[k_f]), rank=int((a_[ok_] > a_[k_f]).sum() + 1),
                next=[SN[o2[1]] if o2[0] == k_f else SN[o2[0]], float(a_[o2[1]] if o2[0] == k_f else a_[o2[0]])])


res["failed_unit"]["ranking_at_alarm"] = A_upto(int(cus["alarm_day"][fsn]))
res["failed_unit"]["ranking_first_two_weeks"] = A_upto(13)
res["ranking_test_power"] = dict(power_by_failures=pw, failures_for_80pct=n80,
                                 fleet_failures_per_year=float(lam_m.sum()),
                                 years_at_this_plant=float(n80 / lam_m.sum()))
(OUT / "site.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k not in ("posterior", "log")}, indent=1, default=str))
print("log:", log_summary["by_status"], log_summary["inverter_events"])
print("ESS", round(ess), "twin best", res["posterior"]["twin_best"], "expected failures post", res["posterior"]["expected_failures"])
for c in cols:
    print(f"{c:16s} prior {np.round(summ[c]['prior'], 4)}  site {np.round(summ[c]['site'], 4)}")
