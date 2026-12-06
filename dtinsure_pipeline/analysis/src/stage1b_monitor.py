"""Stage 1b: condition monitoring (drift, CUSUM), reactive-power-at-night uplift, and unit feature table."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor
import scada
import thermal

OUT = scada.ROOT / "out"
A = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
TJ = json.loads((OUT / "thermal.json").read_text())
Tv, F, mask, SN = A["Tv"], A["F"], A["mask"], list(A["SN"])
idx = pd.to_datetime(A["time"].astype("datetime64[m]"))
days = np.array((idx.normalize() - idx.normalize().min()).days, float)
K = len(SN)

# ---------------- weekly re-estimation (drift)
TH, BE, wk = monitor.weekly_params(Tv, F, mask, days)
slope = {}
for k, s in enumerate(SN):
    ok = ~np.isnan(BE[:, k])
    slope[s] = float(np.polyfit(np.arange(len(wk))[ok], BE[ok, k], 1)[0]) if ok.sum() >= 3 else np.nan

# ---------------- sampling uncertainty of (theta, beta): day-block bootstrap of the twin fit
rng = np.random.default_rng(20260930)
ud_all = np.unique(days)
BB = 100
TH_b, BE_b = np.zeros((BB, K)), np.zeros((BB, K))
for b in range(BB):
    pick = rng.choice(ud_all, len(ud_all))
    w_day = np.bincount(pick.astype(int), minlength=int(ud_all.max()) + 1)[days.astype(int)]
    # replicate weights by duplicating rows is expensive; use weighted masks via repetition count 0/1/2...
    rows = np.repeat(np.arange(len(days)), w_day)
    _, thb, beb = thermal.fit_als(Tv[rows], F[rows], mask[rows], iters=20)
    TH_b[b], BE_b[b] = thb, beb
se_beta = BE_b.std(axis=0, ddof=1)
se_theta = TH_b.std(axis=0, ddof=1)

# ---------------- CUSUM on daily residuals against a reference twin (first 14 days)
REF_DAYS = 14
ref = mask & (days < REF_DAYS)[:, None]
_, th_r, be_r = thermal.fit_als(Tv, F, ref)
ud, R = monitor.daily_residuals(Tv, F, th_r, be_r, mask, days)
sd_ref = float(np.nanstd(R[ud < REF_DAYS], ddof=1))
Z = R / sd_ref
alarms, paths = {}, np.zeros_like(Z)
for k, s in enumerate(SN):
    z = Z[:, k].copy()
    z[ud < REF_DAYS] = np.nan                       # monitor only after the reference period
    p, a = monitor.cusum(z, k=0.5, h=5.0)
    paths[:, k] = p
    alarms[s] = None if a is None else int(ud[a])

# ---------------- reactive power at night: empirical uplift
d = scada.load()
T = scada.panel(d, "T")
Q = scada.panel(d, "Q", T.index)
qunit = TJ.get("q_unit", "ES2230160788")
up = monitor.dawn_dusk_uplift(T, Q, qunit)
upq = up[up.qshare > 0.9]
S_night = float(np.nanmedian(np.abs(Q[qunit].values[np.abs(Q[qunit].values) > 50])))
c = np.array(TJ["loss_model"]["c"])
Pl_night = float(thermal.loss_model(S_night, c))
k_q = SN.index(qunit)
night_T = T[qunit][(Q[qunit].abs() > 50).values]

# ---------------- unit feature table
P = scada.panel(d, "P", T.index)
St = scada.panel(d, "Status", T.index)
on = St.isin(scada.ON_GRID) & (P > 2)
daily_E = d.groupby(["SN", "date"]).Eday.max().groupby("SN").median()
lifeE = d.groupby("SN").Etot.max()
feat = pd.DataFrame({
    "E_day_kWh": daily_E,
    "P99_kW": P.where(on).quantile(0.99),
    "limited_share": (St.where(on) == 513).sum() / on.sum(),
    "T_on_mean": T.where(on).mean(),
    "T_max": T.max(),
    "theta": pd.Series(TJ["theta"]), "beta": pd.Series(TJ["beta"]),
    "holdout_rmse": pd.Series(TJ["holdout"]["rmse_units"]),
    "beta_slope_wk": pd.Series(slope),
    "E_life_MWh": lifeE / 1e3,
})
feat["age_est_yr"] = feat.E_life_MWh * 1e3 / feat.E_day_kWh / 365.25

res = dict(
    weekly=dict(start_day=wk.tolist(), theta={s: np.round(TH[:, k], 3).tolist() for k, s in enumerate(SN)},
                beta={s: np.round(BE[:, k], 3).tolist() for k, s in enumerate(SN)},
                beta_fleet_median=np.round(np.nanmedian(BE, axis=1), 3).tolist(), beta_slope=slope),
    cusum=dict(ref_days=REF_DAYS, sd_daily_resid=sd_ref, k=0.5, h=5.0, alarm_day=alarms,
               start_date=str(idx.normalize().min().date())),
    night_q=dict(unit=qunit, n_nights=int(len(upq)), uplift_mean=float(upq.uplift.mean()),
                 uplift_sd=float(upq.uplift.std(ddof=1)),
                 uplift_ci95=[float(upq.uplift.mean() - 1.96 * upq.uplift.std(ddof=1) / np.sqrt(len(upq))),
                              float(upq.uplift.mean() + 1.96 * upq.uplift.std(ddof=1) / np.sqrt(len(upq)))],
                 uplift_paired_mean=float(upq.uplift_paired.mean()), uplift_paired_sd=float(upq.uplift_paired.std(ddof=1)),
                 dawn_excess_mean=float(upq.dawn.mean()), dusk_offset_mean=float(upq.dusk.mean()),
                 S_night_kVA=S_night, Ploss_night_kW=Pl_night,
                 R_night_K_per_kW=float(upq.uplift.mean() / Pl_night),
                 twin_pred_day_beta=float(TJ["beta"][qunit] * Pl_night),
                 twin_pred_median_beta=float(TJ["beta_median"] * Pl_night),
                 night_T_mean=float(night_T.mean()), night_hours_per_day=float((Q[qunit].abs() > 50).sum() / 60 / up.shape[0])),
    features=feat.round(4).reset_index(names="SN").to_dict(orient="list"),
    boot=dict(B=BB, se_beta=dict(zip(SN, np.round(se_beta, 4).tolist())), se_theta=dict(zip(SN, np.round(se_theta, 4).tolist())),
              se_beta_median=float(np.median(se_beta)), se_theta_median=float(np.median(se_theta))),
    anomaly_unit=SN[int(np.nanargmax([slope[s] if s != qunit else -np.inf for s in SN]))],
)
(OUT / "monitor.json").write_text(json.dumps(res, indent=1, default=float))
np.savez_compressed(OUT / "monitor_arrays.npz", ud=ud, R=R, Z=Z, cusum=paths, TH=TH, BE=BE, wk=wk, SN=np.array(SN),
                    up_dates=upq.index.values.astype("datetime64[D]").astype(np.int64), up_vals=upq.uplift.values)
print(json.dumps({k: v for k, v in res.items() if k not in ("features", "weekly")}, indent=1, default=float))
print("beta slope", {k: round(v, 3) for k, v in sorted(slope.items(), key=lambda x: -x[1])[:4]})
print(feat.round(2).to_string())
