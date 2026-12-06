"""Stage 2b: reconstruct a full year of mission profiles for the 18 Bali units from the measured days.

Each month re-weights the measured days to the month's clearness distribution (sunshine normals), warps them to the
month's sunrise and sunset, scales active power by the ratio of clear-sky plane-of-array potentials and shifts the
ambient by the monthly temperature normal (seasonal.py; tested on four NIST years in stage 1c). The annual profile
of each unit is stored as weighted rainflow cycles and an operating-temperature histogram for every r_jh value, so
the PSA can evaluate damage for any mechanism parameters. Scenarios with an ambient shift x are exact level shifts
of the annual profile; operating-policy scenarios keep their window ratio to the base case (pipeline.AnnualStress).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import mission
import scada
import seasonal
import thermal

OUT = scada.ROOT / "out"
S = C.SEASON
LAT, LON, TZ = S["lat"], S["lon"], S["tz"]

d = scada.load()
T = scada.panel(d, "T")
SN = list(T.columns)
t0 = T.index.min().normalize()
n_days = (T.index.max().normalize() - t0).days + 1
full_idx = pd.date_range(t0, periods=n_days * 1440, freq="1min")
TJ = json.loads((OUT / "thermal.json").read_text())
c_loss = np.array(TJ["loss_model"]["c"])
tau = TJ["tau_min"]
beta = np.array([TJ["beta"][s] for s in SN])
L, qop = scada.loss_panel(d, T.index, c_loss)
Tm = T.reindex(full_idx).values
Pm = scada.panel(d, "P", T.index).reindex(full_idx).values
Lm = pd.DataFrame(L, index=T.index).reindex(full_idx).fillna(0.0).values
Qop = pd.DataFrame(qop, index=T.index).reindex(full_idx).fillna(False).values.astype(bool)
dates = pd.date_range(t0, periods=n_days, freq="D")
valid = np.zeros((len(SN), n_days), bool)
for k in range(len(SN)):
    valid[k] = ~np.isnan(Tm[:, k].reshape(n_days, 1440)).all(axis=1)
full = np.zeros(n_days, bool)
full[1:-1] = True                                    # first and last day are partial records

# ------------------------------------------------------------------ clearness of the measured days (fleet proxy)
on = d[d.Status == 512]
ref = on.groupby("SN").Pdc.quantile(0.995)
g = (on.Pdc / on.SN.map(ref)).groupby(on.Time).median().reindex(full_idx).fillna(0.0).values.reshape(n_days, 1440)
env = np.nanpercentile(g[full], 95, axis=0)
k_raw = g.sum(axis=1) / env.sum()

# ------------------------------------------------------------------ monthly climatology
a_, b_ = S["angstrom"]
sun_dates = list(dates) + [pd.Timestamp("2026-01-01") + pd.Timedelta(days=float(x)) for x in seasonal.MID_DOY]
ST = seasonal.sun_times(pd.DatetimeIndex(sun_dates).normalize(), LAT, LON, TZ)
mids = [(pd.Timestamp("2026-01-01") + pd.Timedelta(days=float(x))).normalize() for x in seasonal.MID_DOY]
N_m = np.array([(ST[m][1] - ST[m][0]) / 60.0 for m in mids])
sig = np.array(S["sun_hours"]) / N_m
kc_m = (a_ + b_ * sig) / (a_ + b_)
t_m = np.array(S["t_mean"])
wmon = np.bincount(dates[full].month - 1, minlength=12).astype(float)
wmon /= wmon.sum()
kc_win, t_win = float(wmon @ kc_m), float(wmon @ t_m)
k_day = np.clip(k_raw * kc_win / k_raw[full].mean(), 0.02, 0.98)
mu_w, nu = seasonal.beta_fit(k_day[full])


def month_weights(amp):
    """(12, n_days) clearness weights (zero on partial days) and effective sample sizes."""
    W = np.zeros((12, n_days))
    ess = np.zeros(12)
    for m in range(12):
        w, e = seasonal.clearness_weights(k_day[full], kc_win + amp * (kc_m[m] - kc_win), mu_w, nu)
        W[m, full] = w
        ess[m] = e
    return W, ess


W, ess = month_weights(S["cloud_amp"][0])
POA = {}


def poa(date):
    key = pd.Timestamp(date).strftime("%m-%d")
    if key not in POA:
        POA[key] = seasonal.clear_poa_profile(pd.Timestamp(date), LAT, LON, TZ, S["surfaces"])
    return POA[key]


poa_m = [poa(m) for m in mids]
loss_fn = lambda Pv: np.where(np.asarray(Pv) > 0, thermal.loss_model(np.asarray(Pv), c_loss), 0.0)
GRID = C.GRID_RJH
P_ON = 2.0


def annual_profile(k, Wm, amp_tag=""):
    """Weighted annual cycles per r and annual histogram of unit k; also annual and window energy [kWh/day]."""
    dsel = np.where(full & valid[k])[0]
    Td = Tm[:, k].reshape(n_days, 1440)[dsel]
    Ld = Lm[:, k].reshape(n_days, 1440)[dsel]
    Pd = np.nan_to_num(Pm[:, k]).reshape(n_days, 1440)[dsel]
    Od = Qop[:, k].reshape(n_days, 1440)[dsel]
    sr_w = np.array([ST[dates[i]][0] for i in dsel])
    ss_w = np.array([ST[dates[i]][1] for i in dsel])
    poa_w = [poa(dates[i]) for i in dsel]
    p_cap = float(np.nanmax(Pm[:, k]))
    cyc = {r: [] for r in GRID}
    H = np.zeros(len(mission.TMID))
    e_year = 0.0
    for m in range(12):
        wd = Wm[m, dsel]
        wd = wd / wd.sum() * seasonal.DAYS_IN_MONTH[m]

        def scale_fn(src, i, pm=poa_m[m]):
            pw = np.interp(src, np.arange(1440), poa_w[i])
            return np.where(pw > 20, np.clip(pm / np.maximum(pw, 1e-6), 0, 3), 1.0)

        T2, L2, P2, op2 = seasonal.month_series(Td, Ld, Pd, dsel, sr_w, ss_w, ST[mids[m]][0], ST[mids[m]][1], scale_fn,
                                                t_m[m] - t_win, beta[k], tau, loss_fn, p_cap, P_ON, op_extra=Od)
        e_year += float((P2.reshape(len(dsel), 1440).clip(0).sum(axis=1) / 60.0) @ wd)
        day_index = np.repeat(np.arange(len(dsel)), 1440)
        for r in GRID:
            pr = mission.profile(T2, L2, op2 & ~np.isnan(T2), day_index, len(dsel), r, thr=C.MISSION["thr"][0])
            c = pr["cyc"]
            if len(c["n"]):
                cyc[r].append(np.column_stack([c["dT"], c["Tmin"], c["Tmax"], c["n"] * wd[c["day"]]]))
            if r == GRID[0]:
                H += wd @ pr["hist"]
    out = {r: (np.vstack(cyc[r]).astype(np.float32) if cyc[r] else np.zeros((0, 4), np.float32)) for r in GRID}
    e_win = float(Pd.clip(0).sum() / 60.0 / len(dsel))
    return out, H.astype(np.float32), e_year / 365.25, e_win


cyc, hist, e_year, e_win = {}, {}, {}, {}
for k, s in enumerate(SN):
    cyc_k, H, ey, ew = annual_profile(k, W)
    for r in GRID:
        cyc[(s, r)] = cyc_k[r]
    hist[s] = H
    e_year[s], e_win[s] = ey, ew
    print(s, "annual/window energy %.3f" % (ey / ew), "cycles(r=5) %d" % len(cyc_k[5.0]), flush=True)

# sensitivity: cloud seasonality amplitude 0.5 and 1.5 (central r only, stored for the PSA interpolation)
alt = {}
for amp in (0.5, 1.5):
    Wa, _ = month_weights(amp)
    for k, s in enumerate(SN):
        ck, Hk, _, _ = annual_profile(k, Wa)
        alt[(amp, s)] = (ck[C.MISSION["r_jh"][0]], Hk)
    print("amp", amp, "done", flush=True)

with open(OUT / "annual_profiles.pkl", "wb") as f:
    pickle.dump(dict(SN=SN, grid=GRID, cyc=cyc, hist=hist, alt=alt, e_year=e_year, e_win=e_win), f)

# ------------------------------------------------------------------ window vs annual acceleration (central parameters)
import pipeline as PL

stw = PL.Stress(OUT / "mission_profiles.pkl")
sta = PL.AnnualStress(OUT / "mission_profiles.pkl", OUT / "annual_profiles.pkl")
pc = PL.central_params()
w = pc["w"]
Aw = stw.A(pc["mp"], pc["r"], ["base"])["base"]
Aa = sta.A(pc["mp"], pc["r"], ["base"])["base"]
from scipy.stats import spearmanr

comb_w, comb_a = Aw @ w, Aa @ w
rate_w, rate_a = stw.rates(pc["mp"], pc["r"], "base"), sta.rates(pc["mp"], pc["r"], "base")
res = dict(
    site=dict(lat=LAT, lon=LON, surfaces=S["surfaces"]),
    climatology=dict(kc_month=kc_m.round(4).tolist(), t_month=t_m.tolist(), kc_window=kc_win, t_window=t_win,
                     day_length=N_m.round(3).tolist(), sun_fraction=sig.round(4).tolist(),
                     corr_sun_rain_days=float(np.corrcoef(S["sun_hours"], S["rain_days"])[0, 1])),
    k_day=dict(mean=float(k_day[full].mean()), min=float(k_day[full].min()), max=float(k_day[full].max()),
               beta_mu=mu_w, beta_nu=nu),
    ess=dict(zip(range(1, 13), ess.round(2).tolist())),
    scale=[float(poa_m[m].sum() / np.mean([poa(x).sum() for x in dates[full]])) for m in range(12)],
    energy_ratio={s: e_year[s] / e_win[s] for s in SN},
    A_window={s: float(v) for s, v in zip(SN, comb_w)}, A_annual={s: float(v) for s, v in zip(SN, comb_a)},
    A_mech_window=Aw.round(4).tolist(), A_mech_annual=Aa.round(4).tolist(),
    rank_rho=float(spearmanr(comb_w, comb_a)[0]),
    max_abs_log_change=float(np.abs(np.log(comb_a / comb_w)).max()),
    median_abs_log_change=float(np.median(np.abs(np.log(comb_a / comb_w)))),
    level_annual_over_window=dict(zip(mission.MECH, (np.median(rate_a, axis=0) / np.median(rate_w, axis=0)).round(4)
                                      .tolist())),
)
(OUT / "annual.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("A_mech_window", "A_mech_annual")}, indent=1))
