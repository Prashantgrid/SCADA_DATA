"""Stage 6: robustness checks reported in the paper (no new model outputs).

1. Monte Carlo standard error of the one-year 99.5% loss capital K = VaR_99.5 - mean (bootstrap over simulated years).
2. Brown-Proschan renewal probability decoupled from the replacement share of claims: 10-year failures for
   p_renew in {0, 0.1, 0.3, 0.5} relative to minimal repair (pricing uses the minimal-repair expectation).
3. Lifetime load: energy counters give each unit's lifetime-average daily energy; compare it with the measured period
   and rescale acceleration with the fitted energy elasticity to test the ranking.
4. Night reactive-power uplift: nights alternate between two levels, so the 95% interval uses two-night block means.
5. Misspecification test of the tariff comparison: true risk that is NOT driven by the twin's thermal mechanism
   (age only, energy throughput, a threshold law, an attenuated thermal link, hidden batch frailty). The twin tariff
   is kept as built; the energy GLM is refitted to each truth (its upper bound); experience rating is simulated
   from each truth. Only the allocation of a fixed total is compared.
6. Rolling-origin validation of the twin: fit on all days up to an origin, predict the next six days.
7. Cooling-fan law of Wang et al. (IEEE J. Photovolt. 16(4), 2026): lifetime = A RH^n exp(Ea/kT), Ea = 0.86 eV,
   n = -3.06. (a) The non-cycling activation energy set to 0.86 eV. (b) The full temperature-humidity law applied to
   each unit's annual cabinet-temperature histogram at a common absolute humidity, where a warmer cabinet has a
   lower relative humidity (Magnus formula).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import insurance as INS
import reliability as RL
import scada

OUT = scada.ROOT / "out"
rng = np.random.default_rng(C.SEED + 9)
res = {}

# 1. Monte Carlo error of the capital
CA = np.load(OUT / "central_arrays.npz")
PA = np.load(OUT / "psa_arrays.npz")
for tag, L in (("central", CA["loss_ins"]), ("predictive", PA["loss_pred"])):
    ks = []
    for _ in range(300):
        x = L[rng.integers(0, len(L), len(L))]
        ks.append(np.quantile(x, 0.995) - x.mean())
    K = float(np.quantile(L, 0.995) - L.mean())
    res[f"K_{tag}"] = dict(K=K, se=float(np.std(ks)), se_rel=float(np.std(ks) / K), n_years=int(len(L)))

# 2. renewal probability sensitivity (portfolio units, central parameters, common random numbers)
rp = {k: C.RELIAB[k][0] for k in ("lam_bar", "rho_w", "psi", "kappa")}
sp = {k: C.SYSTEMIC[k][0] for k in ("sigma_z", "p_E", "k_E")}
lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
A_na = CA["A_na"]
YRS, NS, t0 = C.RELIAB["horizon"][0], 400, C.RELIAB["t0"][0]
q5 = pd.qcut(A_na, 5, labels=False)
base = None
bp = {}
for p in (0.0, 0.10, 0.30, 0.50):
    r_ = np.random.default_rng(C.SEED + 10)
    N, _ = RL.simulate_bp(A_na, t0, YRS, rp["psi"], lam_r, eta, rp["kappa"], p, NS, r_)
    tot = N.sum(axis=1)
    if base is None:
        base = tot
    bp[str(p)] = dict(total=float(tot.mean() / base.mean() - 1),
                      top_quintile=float(tot[:, q5 == 4].mean() / base[:, q5 == 4].mean() - 1),
                      bottom_quintile=float(tot[:, q5 == 0].mean() / base[:, q5 == 0].mean() - 1))
res["renewal_sensitivity_vs_minimal_repair"] = bp

# 3. lifetime load from the energy counters
MON = json.loads((OUT / "monitor.json").read_text())
AJ = json.loads((OUT / "annual.json").read_text())
f = pd.DataFrame(MON["features"]).set_index("SN")
f["A"] = pd.Series(AJ["A_annual"])
age_plant = (pd.Timestamp(MON["cusum"]["start_date"]) + pd.Timedelta(days=18) - pd.Timestamp("2022-10-15")).days / 365.25
f["E_life_day"] = f.E_life_MWh * 1e3 / (age_plant * 365.25)
f["ratio"] = f.E_life_day / f.E_day_kWh
late = f.age_est_yr < 0.8 * age_plant                     # replaced or later-installed unit (short counter history)
k = ~late
ela = 1.54                                                 # fitted energy elasticity of log A (Section 5.3)
A_life = f.A * f.ratio ** ela
off = f[k].ratio.sub(1).abs().sort_values(ascending=False)
res["lifetime_load"] = dict(
    plant_age_yr=age_plant, late_units=list(f.index[late]),
    rho_E_measured_vs_lifetime=float(spearmanr(f.E_day_kWh[k], f.E_life_day[k])[0]),
    n_within_15pct=int((off < 0.15).sum()), n_units=int(k.sum()),
    largest_deviation={s: float(f.ratio[s]) for s in off.index[:2]},
    rho_A_vs_lifetime_adjusted=float(spearmanr(f.A[k], A_life[k])[0]),
    rho_A_vs_lifetime_adjusted_excl_largest=float(spearmanr(f.A[k].drop(off.index[0]), A_life[k].drop(off.index[0]))[0]),
    A_lifetime_adjusted={s: float(v) for s, v in A_life.items()},
)

# 4. night uplift: alternating nights -> two-night blocks
MA = np.load(OUT / "monitor_arrays.npz", allow_pickle=True)
v = np.asarray(MA["up_vals"], float)
nb = len(v) // 2
blocks = v[:2 * nb].reshape(nb, 2).mean(axis=1)
se = blocks.std(ddof=1) / np.sqrt(nb)
res["night_uplift"] = dict(n_nights=int(len(v)), mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                           odd_mean=float(v[0::2].mean()), even_mean=float(v[1::2].mean()),
                           ci95_two_night_blocks=[float(blocks.mean() - 2.31 * se), float(blocks.mean() + 2.31 * se)])
# 7. cooling-fan temperature-humidity law (Wang et al. 2026)
import pipeline as PL
import mission
sta = PL.AnnualStress(OUT / "mission_profiles.pkl", OUT / "annual_profiles.pkl")
pc = PL.central_params()
SNa = sta.SN if hasattr(sta, "SN") else list(AJ["A_annual"].keys())
A0 = sta.A(pc["mp"], pc["r"], ["base"])["base"]
mp_f = dict(pc["mp"]); mp_f["Ea_a"] = 0.86 / 8.617333e-5
A1 = sta.A(mp_f, pc["r"], ["base"])["base"]
c0, c1 = A0 @ pc["w"], A1 @ pc["w"]
Tk = mission.TMID + mission.K0
psat = np.exp(17.62 * mission.TMID / (243.12 + mission.TMID))           # Magnus, relative units
rate_th = np.exp(-mp_f["Ea_a"] / Tk)                                    # temperature part only
rate_rh = rate_th * psat ** (-3.06)
H = np.array([sta.hist_base(s) for s in SNa])
fan_T = H @ rate_th
fan_TRH = H @ rate_rh
fan_T, fan_TRH = fan_T / np.median(fan_T), fan_TRH / np.median(fan_TRH)
Tmean = (H @ mission.TMID) / H.sum(axis=1)
slope_T = float(np.polyfit(Tmean, np.log(fan_T), 1)[0])
slope_TRH = float(np.polyfit(Tmean, np.log(fan_TRH), 1)[0])
res["fan_law"] = dict(
    Ea_eV=0.86, n_rh=-3.06,
    noncycling_Ea086=dict(rho_combined=float(spearmanr(c0, c1)[0]),
                          max_abs_change=float(np.max(np.abs(c1 / c0 - 1))),
                          range_central=[float(c0.min()), float(c0.max())], range_fan=[float(c1.min()), float(c1.max())],
                          noncycling_range_central=[float(A0[:, 2].min()), float(A0[:, 2].max())],
                          noncycling_range_fan=[float(A1[:, 2].min()), float(A1[:, 2].max())]),
    per_kelvin_cabinet=dict(temperature_only=float(np.exp(slope_T) - 1), temperature_and_humidity=float(np.exp(slope_TRH) - 1)),
    rho_fanTRH_vs_combined=float(spearmanr(fan_TRH, c0)[0]),
    rho_fanT_vs_combined=float(spearmanr(fan_T, c0)[0]),
)

# 5. misspecification test
import comparators as CMP
CJ = json.loads((OUT / "central.json").read_text())
mbar = CJ["pricing"]["mbar"]
pi, lam_f, A_na, e_day, plant = CA["pi"], CA["lam_f"], CA["A_na"], CA["e_day"], CA["plant"]
m_ins = pi / (lam_f * mbar)                                   # insured loss per event of each unit (BI depends on energy)
T_twin = CA["T_twin"]
lam_age = np.full(len(pi), lam_f.mean())
truths = {
    "model (central)": lambda r_: lam_f,
    "age only (no stress effect)": lambda r_: lam_age,
    "energy throughput, elasticity 1": lambda r_: lam_age * e_day / e_day.mean(),
    "threshold: x3 above A = 1.3": lambda r_: lam_age * np.where(A_na > 1.3, 3.0, 1.0),
    "attenuated thermal link, A^0.3": lambda r_: lam_age * A_na ** 0.3,
    "model x hidden batch frailty (sd 0.5)": lambda r_: lam_f * np.exp(0.5 * r_.standard_normal(len(pi)) - 0.125),
    "cooling-fan T-RH law (Wang et al.)": lambda r_: lam_age * fan_TRH[CA["parent"]] / fan_TRH[CA["parent"]].mean(),
    "half model, half fan T-RH law": lambda r_: 0.5 * lam_f + 0.5 * lam_age * fan_TRH[CA["parent"]] / fan_TRH[CA["parent"]].mean(),
}
mis = {}
for name, f in truths.items():
    acc = {k: [] for k in ("twin", "twin_half", "yield", "age", "experience5")}
    for _ in range(200):
        lam_t = f(rng)
        true = lam_t * mbar * m_ins
        coef = CMP.yield_fit(e_day, true)
        acc["twin"].append(CMP.metrics(T_twin, true)["misalloc"])
        Tn = T_twin / T_twin.mean()
        acc["twin_half"].append(CMP.metrics(0.5 * Tn + 0.5, true)["misalloc"])   # credibility weight 0.5 on the twin
        acc["yield"].append(CMP.metrics(CMP.yield_tariff(e_day, coef), true)["misalloc"])
        acc["age"].append(CMP.metrics(np.ones(len(pi)), true)["misalloc"])
        acc["experience5"].append(CMP.metrics(CMP.experience(lam_t * mbar, m_ins, plant, 5, rng)[0], true)["misalloc"])
    mis[name] = {k: float(np.mean(v)) for k, v in acc.items()}
res["misspecification"] = mis

# 6. rolling-origin validation of the twin
import thermal
TJ = json.loads((OUT / "thermal.json").read_text())
d = scada.load()
Tp = scada.panel(d, "T")
idx = Tp.index
P = scada.panel(d, "P", idx)
St = scada.panel(d, "Status", idx)
SNt = list(Tp.columns)
Tv = Tp.values
on = St.isin(scada.ON_GRID).values & (P.fillna(0).values > 2)
L, _ = scada.loss_panel(d, idx, np.array(TJ["loss_model"]["c"]))
mask = ~np.isnan(Tv) & on
days = np.array((idx.normalize() - idx.normalize().min()).days, float)
F = thermal.lowpass(L, TJ["tau_min"])
keep_u = np.array([s != MON["anomaly_unit"] for s in SNt])
ro = []
for d0 in (8, 14, 20, 26):
    train, test = mask & (days <= d0)[:, None], mask & ((days > d0) & (days <= d0 + 6))[:, None]
    _, th_, be_ = thermal.fit_als(Tv, F, train)
    ev = thermal.evaluate(Tv, F, th_, be_, test)
    _, th0, _ = thermal.fit_als(Tv, np.zeros_like(F), train)
    ev0 = thermal.evaluate(Tv, np.zeros_like(F), th0, np.zeros_like(be_), test)
    e1, e0 = ev["err"][:, keep_u], ev0["err"][:, keep_u]
    ro.append(dict(origin_day=d0, rmse_all=ev["rmse"], rmse_excl_flagged=float(np.sqrt(np.nanmean(e1 ** 2))),
                   naive_excl_flagged=float(np.sqrt(np.nanmean(e0 ** 2))),
                   flagged_unit_rmse=float(ev["rmse_units"][SNt.index(MON["anomaly_unit"])])))
res["rolling_origin"] = ro

(OUT / "checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k_: v_ for k_, v_ in res.items() if k_ not in ("lifetime_load",)}, indent=1))
print(json.dumps({k_: v_ for k_, v_ in res["lifetime_load"].items() if k_ != "A_lifetime_adjusted"}, indent=1))
