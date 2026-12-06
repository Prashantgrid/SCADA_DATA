"""Stage 1c: external test on four years of NIST data (two PV Powered PVP260kW inverters, Canopy and Ground arrays).

Questions, each answered with the same models as for the Bali fleet:
  1. Does the twin structure hold with a measured ambient, and are its parameters stable across seasons?
  2. Does the sensor-free common driver recover the measured ambient?
  3. How well does one 36-day window represent a year of damage, in absolute terms and between units?
  4. Does the seasonal reconstruction (seasonal.py), fed only with monthly climatology, recover the true year?
  5. Are relative stresses between the two units persistent from year to year?
Inputs: NIST one-minute archives (nist.py). Outputs: out/nist.json, out/nist_arrays.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import mission
import nist
import scada
import seasonal
import thermal

OUT = scada.ROOT / "out"
U = ["Canopy", "Ground"]
LAT, LON, TZ = 39.1352, -77.2149, -5
SURF = {"Canopy": [(5.0, 90.0, 0.5), (5.0, 270.0, 0.5)], "Ground": [(20.0, 180.0, 1.0)]}
YEARS = [2015, 2016, 2017, 2018]
WIN = ("2016-04-29", "2016-06-03")          # same calendar window as the Bali measurements
TJ = json.loads((OUT / "thermal.json").read_text())
c_ref = np.array(TJ["loss_model"]["c"])
L_FULL_REF = float(thermal.loss_model(200.0, c_ref))

idx = pd.date_range("2015-01-01", "2018-12-31 23:59", freq="1min")
n_days_all = len(idx) // 1440
ws = nist.load("WS_1").reindex(idx)
Ta = ws.AirTemp_C_Avg.values.astype(float)
Ta[(Ta < -35) | (Ta > 50)] = np.nan
GHI = ws.Pyrh1_Wm2_Avg.values.astype(float)

D = {}
for u in U:
    d = nist.load(u).reindex(idx)
    R = nist.RATED_KW[u]
    P = d.InvPAC_kW_Avg.values.astype(float)
    Pdc = d.InvPDC_kW_Avg.values.astype(float)
    T = d.RTD_C_Avg_10.values.astype(float)
    G = d.SEWSPOAIrrad_Wm2_Avg.values.astype(float)
    bad = (P > 1.05 * R) | (P < -5) | (Pdc > 1.3 * R)
    P[bad] = np.nan
    Pdc[bad] = np.nan
    T[(T < -35) | (T > 90)] = np.nan
    on = np.nan_to_num(P) > 0.01 * R
    L = np.where(on, np.clip(Pdc - P, 0, 0.25 * R), 0.0)
    L[on & np.isnan(Pdc)] = np.nan
    D[u] = dict(P=P, Pdc=Pdc, T=T, G=G, L=L, on=on, R=R)

# ------------------------------------------------------------------ valid days
def valid_days(u):
    x = D[u]
    T = x["T"].reshape(-1, 1440)
    P = x["P"].reshape(-1, 1440)
    L = x["L"].reshape(-1, 1440)
    G = np.nan_to_num(x["G"]).reshape(-1, 1440)
    ta = Ta.reshape(-1, 1440)
    sunny = G > 300
    outage = (sunny.sum(1) > 60) & (((np.nan_to_num(P) < 0.02 * x["R"]) & sunny).sum(1) > 0.5 * sunny.sum(1))
    ok = (np.isnan(T).mean(1) < 0.03) & (np.isnan(ta).mean(1) < 0.03) & \
         (np.isnan(np.where(G > 50, P, 0)).mean(1) < 0.03) & (np.isnan(L).mean(1) < 0.03) & ~outage
    return ok


VD = {u: valid_days(u) for u in U}
days = pd.date_range("2015-01-01", periods=n_days_all, freq="D")

# ------------------------------------------------------------------ loss model per unit (L vs P)
LC = {}
for u in U:
    x = D[u]
    m = x["on"] & ~np.isnan(x["L"]) & ~np.isnan(x["P"])
    A = np.column_stack([np.ones(m.sum()), x["P"][m], x["P"][m] ** 2])
    LC[u] = np.linalg.lstsq(A, x["L"][m], rcond=None)[0]
loss_fn = {u: (lambda P, c=LC[u]: np.where(np.asarray(P) > 0, c[0] + c[1] * P + c[2] * np.asarray(P) ** 2, 0.0))
           for u in U}
r_n = {u: C.MISSION["r_jh"][0] * L_FULL_REF / float(loss_fn[u](nist.RATED_KW[u])) for u in U}

# ------------------------------------------------------------------ 1. twin with measured ambient (window fit)
w0, w1 = (idx >= WIN[0]) & (idx < pd.Timestamp(WIN[1]) + pd.Timedelta(days=1)), None
wmask_day = (days >= WIN[0]) & (days <= WIN[1])


def design(u, tau):
    x = D[u]
    FL = thermal.lowpass(np.nan_to_num(x["L"])[:, None], tau)[:, 0]
    FG = thermal.lowpass(np.clip(np.nan_to_num(x["G"]), 0, None)[:, None] / 1000.0, tau)[:, 0]
    return FL, FG


def ok_min(u):
    vd = np.repeat(VD[u], 1440)
    return vd & ~np.isnan(D[u]["T"]) & ~np.isnan(Ta)


twin = {}
for u in U:
    y = D[u]["T"] - Ta
    okm = ok_min(u)
    best, scores = None, {}
    win_days = np.where(wmask_day & VD[u])[0]
    folds = np.array_split(win_days, 4)
    for tau in (5, 15, 30, 45, 60, 90):
        FL, FG = design(u, tau)
        se, n = 0.0, 0
        for fd in folds:
            dd = np.repeat(np.arange(n_days_all), 1440)
            test = np.isin(dd, fd) & okm
            train = w0 & okm & ~test
            X = np.column_stack([np.ones(train.sum()), FL[train], FG[train]])
            b = np.linalg.lstsq(X, y[train], rcond=None)[0]
            e = y[test] - np.column_stack([np.ones(test.sum()), FL[test], FG[test]]) @ b
            se += (e ** 2).sum()
            n += len(e)
        scores[tau] = float(np.sqrt(se / n))
    tau = min(scores, key=scores.get)
    FL, FG = design(u, tau)
    tr = w0 & okm
    X = np.column_stack([np.ones(tr.sum()), FL[tr], FG[tr]])
    b = np.linalg.lstsq(X, y[tr], rcond=None)[0]
    pred = b[0] + b[1] * FL + b[2] * FG
    err = y - pred
    mon = pd.Series(err[okm], index=idx[okm])
    rm = mon.groupby(mon.index.month).apply(lambda e: float(np.sqrt((e ** 2).mean())))
    bias_m = mon.groupby(mon.index.month).mean()
    # monthly refits (all years): seasonal stability of beta and theta
    refit = []
    for (yy, mm), g in pd.Series(np.arange(len(idx))[okm], index=idx[okm]).groupby([idx[okm].year, idx[okm].month]):
        ii = g.values
        if len(ii) < 20 * 1440:
            continue
        Xm = np.column_stack([np.ones(len(ii)), FL[ii], FG[ii]])
        bm = np.linalg.lstsq(Xm, y[ii], rcond=None)[0]
        refit.append((yy, mm, *bm))
    refit = pd.DataFrame(refit, columns=["year", "month", "theta", "beta", "gamma"])
    twin[u] = dict(tau=tau, cv_rmse=scores, theta=float(b[0]), beta=float(b[1]), gamma=float(b[2]),
                   rmse_window=float(np.sqrt(np.mean(err[tr] ** 2))),
                   rmse_out_by_month={int(k): round(v, 3) for k, v in rm.items()},
                   bias_out_by_month={int(k): round(float(v), 3) for k, v in bias_m.items()},
                   rmse_out_all=float(np.sqrt(np.mean(err[okm & ~w0] ** 2))),
                   beta_monthly=dict(median=float(refit.beta.median()), p10=float(refit.beta.quantile(0.1)),
                                     p90=float(refit.beta.quantile(0.9)),
                                     by_month=refit.groupby("month").beta.median().round(3).to_dict()),
                   n_month_fits=int(len(refit)))
    print(u, "tau", tau, "beta %.3f gamma %.2f" % (b[1], b[2]), "rmse win %.2f out %.2f" %
          (twin[u]["rmse_window"], twin[u]["rmse_out_all"]), "beta monthly p10-p90 %.3f-%.3f" %
          (twin[u]["beta_monthly"]["p10"], twin[u]["beta_monthly"]["p90"]))

# ------------------------------------------------------------------ 2. sensor-free common driver (window)
tau_j = TJ["tau_min"]
Tv = np.column_stack([D[u]["T"] for u in U])
Lv = np.column_stack([np.nan_to_num(D[u]["L"]) for u in U])
F = thermal.lowpass(Lv, tau_j)
mask = np.column_stack([ok_min(u) & D[u]["on"] for u in U]) & w0[:, None]
al, th, be = thermal.fit_als(np.nan_to_num(Tv), F, mask)
loo = thermal.common_driver_loo(np.nan_to_num(Tv), F, th, be, mask)
drv = {}
for k, u in enumerate(U):
    m = mask[:, k] & ~np.isnan(loo[:, k]) & ~np.isnan(Ta)
    a, t = loo[m, k], Ta[m]
    off = (a - t).mean()
    drv[u] = dict(corr=float(np.corrcoef(a, t)[0, 1]), rmse_after_offset=float(np.sqrt(np.mean((a - off - t) ** 2))),
                  offset=float(off))
    pred = loo[:, k] + th[k] + be[k] * F[:, k]
    e = (Tv[:, k] - pred)[m]
    drv[u]["sensor_free_rmse"] = float(np.sqrt(np.mean(e ** 2)))
print("sensor-free driver:", drv)

# ------------------------------------------------------------------ 3. daily damage of the measured years
p0 = dict(b1=C.MISSION["b1"][0], b2=C.MISSION["b2"][0], n_cm=C.MISSION["n_cm"][0], Ea_s=C.MISSION["Ea_s"][0],
          Ea_a=C.MISSION["Ea_a"][0])
w = np.array(C.MISSION["w"][0])
DD = {}
for u in U:
    x = D[u]
    Tm = np.where(np.repeat(VD[u], 1440), x["T"], np.nan)
    Dm, _ = seasonal.day_damage(Tm, np.nan_to_num(x["L"]), x["on"] & ~np.isnan(Tm), n_days_all, r_n[u], p0,
                                C.MISSION["thr"][0])
    DD[u] = np.where(VD[u][None, :], Dm, np.nan)


def rate(u, sel):
    s = sel & VD[u]
    return np.nanmean(DD[u][:, s], axis=1), int(s.sum())


def rel(rc, rg):
    """log ratio Canopy/Ground of the combined acceleration (mechanisms normalised by the two-unit geometric mean)."""
    ref = np.sqrt(rc * rg)
    return float(np.log((rc / ref) @ w) - np.log((rg / ref) @ w)), np.log(rc / rg)


year_of = days.year.values
annual = {}
for y in YEARS:
    sel = year_of == y
    rc, nc = rate("Canopy", sel)
    rg, ng = rate("Ground", sel)
    if min(nc, ng) < 250:
        continue
    lr, lrm = rel(rc, rg)
    annual[y] = dict(rate={"Canopy": rc, "Ground": rg}, n={"Canopy": nc, "Ground": ng}, logratio=lr, logratio_mech=lrm)
print("annual log ratio C/G:", {y: round(v["logratio"], 3) for y, v in annual.items()})

# ------------------------------------------------------------------ 4. rolling 36-day windows vs their year
rows = []
for s0 in range(0, n_days_all - 36, 7):
    sel = np.zeros(n_days_all, bool)
    sel[s0:s0 + 36] = True
    y = int(year_of[s0])
    if y not in annual:
        continue
    rc, nc = rate("Canopy", sel)
    rg, ng = rate("Ground", sel)
    if min(nc, ng) < 30:
        continue
    lr, lrm = rel(rc, rg)
    sf_c = rc / annual[y]["rate"]["Canopy"]
    sf_g = rg / annual[y]["rate"]["Ground"]
    rows.append(dict(start=str(days[s0].date()), month=int(days[s0 + 18].month), year=y,
                     err_rel=lr - annual[y]["logratio"], sign_ok=bool(np.sign(lr) == np.sign(annual[y]["logratio"])),
                     **{f"sf_{m}_{u[0]}": float(v) for u, sfv in (("C", sf_c), ("G", sf_g))
                        for m, v in zip(mission.MECH, sfv)}))
WR = pd.DataFrame(rows)
print("windows:", len(WR), "median |rel err| %.3f, p90 %.3f, sign ok %.2f" %
      (WR.err_rel.abs().median(), WR.err_rel.abs().quantile(0.9), WR.sign_ok.mean()))

# ------------------------------------------------------------------ 5. seasonal reconstruction test
# climatology from the other years: monthly mean ambient and mean daily relative clearness (GHI / clear-sky GHI)
loc = __import__("pvlib").location.Location(LAT, LON)
tz_idx = idx.tz_localize("Etc/GMT+5")
cs = loc.get_clearsky(tz_idx, model="ineichen")["ghi"].values
ghi_d = np.nansum(np.clip(GHI, 0, None).reshape(-1, 1440), axis=1)
cs_d = cs.reshape(-1, 1440).sum(axis=1)
kc_day = np.clip(ghi_d / np.maximum(cs_d, 1), 0, 1.2)
kc_day[np.isnan(GHI.reshape(-1, 1440)).mean(1) > 0.05] = np.nan
ta_day = np.nanmean(Ta.reshape(-1, 1440), axis=1)
month_of = days.month.values


def climatology(exclude_year):
    sel = year_of != exclude_year
    kc = np.array([np.nanmean(kc_day[sel & (month_of == m)]) for m in range(1, 13)])
    ta = np.array([np.nanmean(ta_day[sel & (month_of == m)]) for m in range(1, 13)])
    return kc, ta


ST = seasonal.sun_times(days, LAT, LON, TZ)
POA_cache = {}


def poa(u, date):
    key = (u, pd.Timestamp(date).strftime("%m-%d"))
    if key not in POA_cache:
        POA_cache[key] = seasonal.clear_poa_profile(pd.Timestamp(date), LAT, LON, TZ, SURF[u])
    return POA_cache[key]


def reconstruct(u, s0, target_year, kc_clim, ta_clim):
    """Annual damage (3,) of unit u reconstructed from the 36-day window starting at day s0."""
    x = D[u]
    dsel = np.arange(s0, s0 + 36)
    dsel = dsel[VD[u][dsel]]
    T = x["T"].reshape(-1, 1440)[dsel]
    L = np.nan_to_num(x["L"]).reshape(-1, 1440)[dsel]
    P = np.nan_to_num(x["P"]).reshape(-1, 1440)[dsel]
    # clearness of the window days from the unit's power relative to the window clear envelope (as in Bali)
    env = np.nanpercentile(P, 95, axis=0)
    k_raw = P.sum(1) / max(env.sum(), 1e-9)
    win_m = np.array([days[i].month for i in dsel])
    kc_win = np.mean(kc_clim[win_m - 1])
    k = np.clip(k_raw * kc_win / k_raw.mean(), 0.02, 0.98)
    mu_w, nu = seasonal.beta_fit(k)
    ta_win = np.mean(ta_clim[win_m - 1])
    sr_w = np.array([ST[days[i]][0] for i in dsel])
    ss_w = np.array([ST[days[i]][1] for i in dsel])
    poa_w = [poa(u, days[i]) for i in dsel]
    tot = np.zeros(3)
    ess = []
    for m in range(12):
        mid = pd.Timestamp(f"{target_year}-01-01") + pd.Timedelta(days=float(seasonal.MID_DOY[m]))
        sr_m, ss_m = ST[mid.normalize()]
        poa_m = poa(u, mid)

        def scale_fn(src, i, poa_m=poa_m):
            pw = np.interp(src, np.arange(1440), poa_w[i])
            return np.where(pw > 20, np.clip(poa_m / np.maximum(pw, 1e-6), 0, 3), 1.0)

        wts, e = seasonal.clearness_weights(k, kc_clim[m], mu_w, nu)
        ess.append(e)
        T2, L2, P2, op2 = seasonal.month_series(T, L, P, dsel, sr_w, ss_w, sr_m, ss_m, scale_fn,
                                                ta_clim[m] - ta_win, twin[u]["beta"], twin[u]["tau"], loss_fn[u],
                                                1.0 * x["R"], 0.01 * x["R"])
        Dm, _ = seasonal.day_damage(T2, L2, op2 & ~np.isnan(T2), len(dsel), r_n[u], p0, C.MISSION["thr"][0])
        tot += seasonal.DAYS_IN_MONTH[m] * (Dm * wts[None, :]).sum(axis=1)
    return tot, float(np.min(ess))


rec_rows = []
for ty in (2016, 2017):
    kc_clim, ta_clim = climatology(ty)
    starts = [s for s in range(0, n_days_all - 36, 14) if year_of[s] == ty and year_of[s + 35] == ty]
    for s0 in starts:
        if min(VD[u][s0:s0 + 36].sum() for u in U) < 30:
            continue
        out = {}
        for u in U:
            rec, ess = reconstruct(u, s0, ty, kc_clim, ta_clim)
            win_rate, _ = rate(u, (np.arange(n_days_all) >= s0) & (np.arange(n_days_all) < s0 + 36))
            true = annual[ty]["rate"][u] * 365.25
            out[u] = dict(rec=rec, win=win_rate * 365.25, true=true, ess=ess)
        lr_true = annual[ty]["logratio"]
        lr_win, _ = rel(out["Canopy"]["win"], out["Ground"]["win"])
        lr_rec, _ = rel(out["Canopy"]["rec"], out["Ground"]["rec"])
        row = dict(year=ty, start=str(days[s0].date()), month=int(days[s0 + 18].month),
                   err_rel_win=lr_win - lr_true, err_rel_rec=lr_rec - lr_true,
                   ess_min=min(out[u]["ess"] for u in U))
        for u in U:
            for j, mname in enumerate(mission.MECH):
                row[f"abs_win_{mname}_{u[0]}"] = float(np.log(out[u]["win"][j] / out[u]["true"][j]))
                row[f"abs_rec_{mname}_{u[0]}"] = float(np.log(out[u]["rec"][j] / out[u]["true"][j]))
        rec_rows.append(row)
        print(row["start"], "rel err win %.3f rec %.3f" % (row["err_rel_win"], row["err_rel_rec"]),
              "abs bond C win %.2f rec %.2f" % (row["abs_win_bond_C"], row["abs_rec_bond_C"]), flush=True)
RR = pd.DataFrame(rec_rows)


def summ(col):
    v = RR[col].abs()
    return dict(median=float(v.median()), p90=float(v.quantile(0.9)))


abs_cols = [c for c in RR.columns if c.startswith("abs_")]
recon = dict(
    n_windows=int(len(RR)),
    rel=dict(win=summ("err_rel_win"), rec=summ("err_rel_rec")),
    abs={m: dict(win=dict(median=float(RR[[f"abs_win_{m}_C", f"abs_win_{m}_G"]].abs().stack().median()),
                          p90=float(RR[[f"abs_win_{m}_C", f"abs_win_{m}_G"]].abs().stack().quantile(0.9))),
                 rec=dict(median=float(RR[[f"abs_rec_{m}_C", f"abs_rec_{m}_G"]].abs().stack().median()),
                          p90=float(RR[[f"abs_rec_{m}_C", f"abs_rec_{m}_G"]].abs().stack().quantile(0.9))))
         for m in mission.MECH},
    spring_window={c: float(RR.loc[RR.start.str[5:7].isin(["04", "05"]), c].mean()) for c in
                 ["err_rel_win", "err_rel_rec"] + abs_cols},
    ess_min=float(RR.ess_min.min()),
)
print(json.dumps(recon, indent=1))

# ------------------------------------------------------------------ 6. inverter temperature faults
faults = {}
for u in U:
    d = nist.load(u).reindex(idx)
    tf = np.nan_to_num(d.InvTempFault_Max.values) > 0
    fd = np.unique(np.where(tf)[0] // 1440)
    faults[u] = [dict(date=str(days[i].date()), ta_max=float(np.nanmax(Ta.reshape(-1, 1440)[i])),
                      t_int_max=float(np.nanmax(D[u]["T"].reshape(-1, 1440)[i]))) for i in fd]
ta_max_all = np.nanmax(Ta.reshape(-1, 1440), axis=1)

res = dict(
    units=U, window=WIN, r_n=r_n, loss_coef={u: LC[u].tolist() for u in U},
    valid_days={u: int(VD[u].sum()) for u in U}, n_days=n_days_all,
    twin=twin, driver=drv,
    annual={str(y): dict(logratio=v["logratio"], logratio_mech=v["logratio_mech"].tolist(), n=v["n"]) for y, v in
            annual.items()},
    windows=dict(n=int(len(WR)), rel_abs_median=float(WR.err_rel.abs().median()),
                 rel_abs_p90=float(WR.err_rel.abs().quantile(0.9)), sign_ok=float(WR.sign_ok.mean()),
                 sf_by_month={m: {c: float(WR.loc[WR.month == m, c].median()) for c in WR.columns if c.startswith("sf_")}
                              for m in range(1, 13)}),
    recon=recon, temp_faults=faults,
    ta_max_pctl_of_fault_days={u: [float((ta_max_all <= f["ta_max"]).mean()) for f in faults[u]] for u in U},
)
(OUT / "nist.json").write_text(json.dumps(res, indent=1, default=float))
WR.to_csv(OUT / "nist_windows.csv", index=False)
RR.to_csv(OUT / "nist_recon.csv", index=False)
np.savez_compressed(OUT / "nist_arrays.npz", DD_C=DD["Canopy"], DD_G=DD["Ground"], VD_C=VD["Canopy"],
                    VD_G=VD["Ground"], kc_day=kc_day, ta_day=ta_day)
print("done nist")
