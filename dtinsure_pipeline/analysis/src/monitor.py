"""Condition monitoring with the thermal twin: parameter drift, CUSUM alarms, and operating-mode checks."""
import numpy as np
import pandas as pd

import thermal


def weekly_params(Tv, F, mask, days, week_len=7, min_days=4):
    """Re-estimate (theta_k, beta_k) on consecutive blocks of `week_len` days.
    Returns (weeks x units) arrays; blocks with fewer than `min_days` days of data are dropped."""
    ud = np.unique(days)
    blocks = [ud[i:i + week_len] for i in range(0, len(ud), week_len)]
    blocks = [b for b in blocks if len(b) >= min_days]
    TH, BE, starts = [], [], []
    for b in blocks:
        m = mask & np.isin(days, b)[:, None]
        _, th, be = thermal.fit_als(Tv, F, m, iters=25)
        ok = m.sum(axis=0) > 600          # >= 10 h of on-grid minutes in the block
        th[~ok] = np.nan
        be[~ok] = np.nan
        TH.append(th); BE.append(be); starts.append(b[0])
    return np.array(TH), np.array(BE), np.array(starts)


def daily_residuals(Tv, F, th, be, mask, days):
    """Daily mean residual of each unit w.r.t. a twin fitted on a reference period (leave-one-out driver)."""
    ev = thermal.evaluate(Tv, F, th, be, mask)
    err = ev["err"]
    ud = np.unique(days)
    R = np.full((len(ud), Tv.shape[1]), np.nan)
    for i, dd in enumerate(ud):
        rows = days == dd
        with np.errstate(all="ignore"):
            R[i] = np.nanmean(err[rows], axis=0)
    return ud, R


def cusum(z, k=0.5, h=5.0):
    """One-sided upper tabular CUSUM on standardised values z (Page, 1954). Returns path and first alarm index."""
    s, path, alarm = 0.0, [], None
    for i, zi in enumerate(z):
        if np.isnan(zi):
            path.append(s)
            continue
        s = max(0.0, s + zi - k)
        path.append(s)
        if alarm is None and s > h:
            alarm = i
    return np.array(path), alarm


def dawn_dusk_uplift(T, Q, unit, qthr=50.0, dawn=(5 * 60 + 50, 6 * 60 + 15), dusk=(17 * 60 + 30, 18 * 60 + 10)):
    """Night-time temperature uplift of a unit that supplies reactive power at night.
    Peers switch off at night and the logger stops, so the comparison uses the minutes around wake-up
    (dawn) and shut-down (dusk): uplift_d = [T_unit - median(T_peers)]_dawn(d+1) - [ ... ]_dusk(d)."""
    peers = [c for c in T.columns if c != unit]
    diff = T[unit] - T[peers].median(axis=1)
    t = T.index
    mins = t.hour * 60 + t.minute
    date = t.normalize()
    qk = Q[unit].abs() > qthr
    df = pd.DataFrame({"diff": diff.values, "q": qk.values, "m": mins, "date": date})
    dn = df[(df.m >= dawn[0]) & (df.m < dawn[1])].groupby("date").agg(dawn=("diff", "mean"))
    dk = df[(df.m >= dusk[0]) & (df.m < dusk[1])].groupby("date").agg(dusk=("diff", "mean"))
    nightq = df[(df.m >= 20 * 60) | (df.m < 5 * 60)].groupby("date").q.mean()
    dk.index = dk.index + pd.Timedelta(days=1)           # dusk of day d precedes dawn of day d+1
    nq = nightq.copy()
    nq.index = nq.index                                    # q share for the night ending on this date (00-05h part)
    out = dn.join(dk, how="inner").join(nq.rename("qshare"), how="left").dropna()
    out["uplift_paired"] = out.dawn - out.dusk
    # dusk offsets are noisy (clouds at shut-down); subtract their mean rather than the same-day value
    out["uplift"] = out.dawn - out.dusk.mean()
    return out
