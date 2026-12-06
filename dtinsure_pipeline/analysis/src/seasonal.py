"""Seasonal reconstruction of a full year of mission profiles from a short measurement window.

Information used (the same at NIST, where the method is tested, and in Bali, where it is applied):
  * the measured window: one-minute internal temperature, loss power and active power of each unit;
  * monthly climatology: mean ambient temperature and mean relative clearness (daily energy over clear-sky energy);
  * astronomy: day length and clear-sky plane-of-array potential for each month (pvlib).
Month m is built from all measured days, each (i) re-weighted so that the distribution of daily clearness matches the
month (importance weights between two Beta densities with the window's concentration), (ii) time-warped from its own
sunrise/sunset to the month's, (iii) scaled in active power by the ratio of clear-sky potentials, and (iv) shifted in
temperature by the monthly ambient anomaly. Temperatures follow the twin as a delta model:
    T'(t) = T(phi(t)) + dTa_m + beta * [F_tau(L')(t) - F_tau(L o phi)(t)],
so the measured dynamics, cloud transients and residuals of each day are kept. The month's damage is the weighted
mean daily damage times the number of days in the month.
"""
import numpy as np
import pandas as pd
import pvlib
from scipy.stats import beta as beta_dist

import mission
import thermal

DAYS_IN_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MID_DOY = np.cumsum(DAYS_IN_MONTH) - DAYS_IN_MONTH / 2


def sun_times(dates, lat, lon, tz_hours):
    """Sunrise and sunset in local standard minutes of day for each date (geometric, refraction-corrected)."""
    dates = pd.DatetimeIndex(dates).normalize()
    t = pd.date_range(dates.min(), dates.max() + pd.Timedelta(days=1), freq="1min", tz=f"Etc/GMT{-tz_hours:+d}")
    sp = pvlib.solarposition.get_solarposition(t, lat, lon, method="nrel_numpy")
    up = (sp["apparent_elevation"] > -0.833).values
    day = t.tz_localize(None).normalize()
    m = (t.hour * 60 + t.minute).values
    out = {}
    for dd in dates:
        sel = (day == dd)
        mm = m[sel][up[sel]]
        out[dd] = (float(mm.min()), float(mm.max())) if len(mm) else (360.0, 1080.0)
    return out


def sun_times_doy(doy, lat, lon, tz_hours, year=2026):
    d = pd.Timestamp(f"{year}-01-01") + pd.Timedelta(days=float(doy) - 1)
    return sun_times([d.normalize()], lat, lon, tz_hours)[d.normalize()]


def clear_poa_profile(date, lat, lon, tz_hours, surfaces):
    """Clear-sky plane-of-array irradiance [W/m2] per minute of a local standard day; surfaces = [(tilt, azimuth, share)]."""
    t = pd.date_range(pd.Timestamp(date).normalize(), periods=1440, freq="1min", tz=f"Etc/GMT{-tz_hours:+d}")
    loc = pvlib.location.Location(lat, lon)
    cs = loc.get_clearsky(t, model="ineichen")
    sp = loc.get_solarposition(t)
    poa = np.zeros(1440)
    for tilt, az, sh in surfaces:
        tot = pvlib.irradiance.get_total_irradiance(tilt, az, sp["apparent_zenith"], sp["azimuth"], cs["dni"],
                                                     cs["ghi"], cs["dhi"])
        poa += sh * np.nan_to_num(tot["poa_global"].values)
    return poa


def warp_source(sr_w, ss_w, sr_m, ss_m):
    """Source minute (in the measured day) for every target minute: piecewise-linear map of night, day, night."""
    tgt = np.arange(1440, dtype=float)
    return np.interp(tgt, [0.0, sr_m, ss_m, 1439.0], [0.0, sr_w, ss_w, 1439.0])


def beta_fit(k):
    """Mean and concentration of a Beta fit (method of moments) to daily clearness values."""
    k = np.clip(np.asarray(k, float), 0.02, 0.98)
    mu, var = k.mean(), k.var()
    nu = max(mu * (1 - mu) / max(var, 1e-6) - 1.0, 2.0)
    return float(mu), float(nu)


def clearness_weights(k_days, mu_target, mu_win, nu):
    """Importance weights that move the window's daily-clearness distribution to a month with mean mu_target."""
    k = np.clip(np.asarray(k_days, float), 0.02, 0.98)
    mu_t = float(np.clip(mu_target, 0.05, 0.95))
    f_t = beta_dist.pdf(k, mu_t * nu, (1 - mu_t) * nu)
    f_w = beta_dist.pdf(k, mu_win * nu, (1 - mu_win) * nu)
    w = f_t / np.maximum(f_w, 1e-12)
    w = np.minimum(w, 8.0 * w.mean())          # cap single-day leverage
    w /= w.sum()
    return w, float(1.0 / (w ** 2).sum())       # weights and effective sample size


def month_series(T, L, P, days, sr_win, ss_win, sr_m, ss_m, scale_fn, dTa, beta, tau, loss_fn, p_cap, p_on,
                 op_extra=None, extra=None):
    """Reconstructed one-minute series (T', L', P', op') of one unit for one target month.

    T, L, P: (n_days, 1440) measured day matrices (NaN allowed in T); sr/ss_win: per measured day; sr/ss_m: target.
    scale_fn(src_minutes, day) -> clear-sky potential ratio for the target minutes. loss_fn(P) -> modelled loss.
    op_extra: optional (n_days, 1440) boolean mask of operation without export (e.g. night reactive power); its
    losses are kept (warped) and its minutes count as operating. extra: optional (n_days, 1440) series that is
    warped and returned (e.g. an anomaly component).
    """
    nd = T.shape[0]
    Tw = np.full((nd, 1440), np.nan)
    Lw = np.zeros((nd, 1440))
    Pw = np.zeros((nd, 1440))
    P2 = np.zeros((nd, 1440))
    x = np.arange(1440)
    for i in range(nd):
        src = warp_source(sr_win[i], ss_win[i], sr_m, ss_m)
        ti = T[i]
        ok = ~np.isnan(ti)
        if ok.sum() > 10:
            Tw[i] = np.interp(src, x[ok], ti[ok])
        Pw[i] = np.interp(src, x, np.nan_to_num(P[i]))
        Lw[i] = np.interp(src, x, np.nan_to_num(L[i]))
        s = scale_fn(src, i)
        P2[i] = np.minimum(Pw[i] * s, p_cap)
    on_w = Pw > p_on
    on2 = P2 > p_on
    L2 = np.where(on2, np.clip(Lw + loss_fn(P2) - loss_fn(Pw), 0.0, None), 0.0)
    L2 = np.where(on2 & ~on_w, loss_fn(P2), L2)
    Lw_d = np.where(on_w, Lw, 0.0)
    dF = thermal.lowpass(L2.reshape(-1, 1), tau)[:, 0] - thermal.lowpass(Lw_d.reshape(-1, 1), tau)[:, 0]
    T2 = mission.fill_gaps(Tw.reshape(-1)) + dTa + beta * dF
    T2 = np.where(np.isnan(Tw.reshape(-1)), np.nan, T2)
    op = on2
    if op_extra is not None:
        ox = np.zeros((nd, 1440), bool)
        for i in range(nd):
            src = warp_source(sr_win[i], ss_win[i], sr_m, ss_m)
            ox[i] = op_extra[i][np.clip(np.rint(src).astype(int), 0, 1439)]
        ox &= ~on2
        L2 = np.where(ox, Lw, L2)              # losses of non-export operation are kept (they heat the unit)
        op = on2 | ox
    if extra is not None:
        ex = np.stack([np.interp(warp_source(sr_win[i], ss_win[i], sr_m, ss_m), x, extra[i]) for i in range(nd)])
        return T2, L2.reshape(-1), P2.reshape(-1), op.reshape(-1), ex.reshape(-1)
    return T2, L2.reshape(-1), P2.reshape(-1), op.reshape(-1)


def day_damage(Tint, L, op, n_days, r, p, thr=2.0):
    """Daily damage per mechanism (3, n_days) of a reconstructed or measured series of n_days * 1440 minutes."""
    day_index = np.repeat(np.arange(n_days), 1440)
    prof = mission.profile(Tint, L, op, day_index, n_days, r, thr=thr)
    return mission.damage(prof, p, n_days), prof
