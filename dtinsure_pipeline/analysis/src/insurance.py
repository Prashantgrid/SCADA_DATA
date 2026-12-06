"""Loss model, policy terms, premiums and one-year capital.

Per failure event of class c (minor / major / replacement):
  property damage X ~ LN(mean pd_c, cv_pd), downtime D ~ LN(mean dt_c, cv_dt) [days],
  insured loss  = min((X - ded)^+, limit - ded) + (min(D, I) - wait)^+ * E_day,k * price
                  (per-occurrence deductible and limit, BI waiting period and indemnity period I)
  ground-up     = X + D * E_day,k * price,     retained = ground-up - insured.
E_day,k is the unit's measured daily energy, so business interruption is unit specific.
Premium: P_k = (1 + load) * pi_k + coc * SCR * pi_k / sum(pi), pi_k = Lambda_k * E[insured | event, k],
SCR = VaR_q(annual portfolio loss) - E[annual portfolio loss] (one-year, Solvency II-style).
"""
import numpy as np
from scipy.stats import norm

CV_PD = 0.35


def ln_par(mean, cv):
    s2 = np.log1p(cv ** 2)
    return np.log(mean) - s2 / 2, np.sqrt(s2)


def excess_mean(mean, cv, w):
    """E[(Y - w)^+] for lognormal Y with given mean and coefficient of variation."""
    mean = np.asarray(mean, float)
    if np.all(np.asarray(w) <= 0):
        return mean - np.asarray(w)
    mu, s = ln_par(mean, cv)
    w = np.maximum(w, 1e-12)
    d1 = (mu + s ** 2 - np.log(w)) / s
    return mean * norm.cdf(d1) - w * norm.cdf(d1 - s)


def event_moments(pd, dt_mean, dt_cv, cls_p, ded, wait, e_day, price, limit=np.inf, bi_period=np.inf):
    """Expected insured / ground-up / retained loss per event for each unit (arrays over units)."""
    pd, dt_mean, cls_p = map(np.asarray, (pd, dt_mean, cls_p))
    e_day = np.atleast_1d(e_day)
    lim = (lambda m, cv, x: excess_mean(m, cv, x) if np.isfinite(x) else 0.0)
    ins_pd = sum(cls_p[c] * (excess_mean(pd[c], CV_PD, ded) - lim(pd[c], CV_PD, limit)) for c in range(3))
    gu_pd = float(cls_p @ pd)
    ex_dt = sum(cls_p[c] * (excess_mean(dt_mean[c], dt_cv, wait) - lim(dt_mean[c], dt_cv, bi_period)) for c in range(3))
    mean_dt = float(cls_p @ dt_mean)
    ins = ins_pd + ex_dt * e_day * price
    gu = gu_pd + mean_dt * e_day * price
    return dict(ins=ins, gu=gu, ret=gu - ins, ins_pd=ins_pd, ins_bi=ex_dt * e_day * price)


def sample_events(n, cls_p, pd, dt_mean, dt_cv, ded, wait, e_day_ev, price, rng, pd_scale=1.0, dt_scale=1.0,
                  limit=np.inf, bi_period=np.inf):
    c = rng.choice(3, n, p=cls_p)
    mu, s = ln_par(np.asarray(pd)[c] * pd_scale, CV_PD)
    X = np.exp(mu + s * rng.standard_normal(n))
    mu, s = ln_par(np.asarray(dt_mean)[c] * dt_scale, dt_cv)
    D = np.exp(mu + s * rng.standard_normal(n))
    ins = np.minimum(np.maximum(X - ded, 0), max(limit - ded, 0)) + \
        np.maximum(np.minimum(D, bi_period) - wait, 0) * e_day_ev * price
    gu = X + D * e_day_ev * price
    return ins, gu, c


def systemic_multipliers(n_years, sigma_z, p_E, k_E, rng):
    z = np.exp(sigma_z * rng.standard_normal(n_years) - sigma_z ** 2 / 2)
    reg = rng.random(n_years) < p_E
    return z * np.where(reg, k_E, 1.0), reg


def portfolio_annual(Lam, e_day, sev, sysp, n_years, rng, g=None, sigma_T=0.0, draws=None, heat=None):
    """Simulate annual insured (and ground-up) portfolio losses.

    Lam: (n_units,) expected events per unit in the policy year, or (n_draws, n_units) with `draws` giving
         per-draw severity/price scalings (predictive distribution with parameter uncertainty).
    g:   (n_units,) or (n_draws, n_units) d log Lambda / dT for inter-annual ambient anomalies.
    heat: optional regional heat seasons, dict(p=annual probability, region=(n_units,) region ids,
          ratio=(n_units,) or (n_draws, n_units) Lambda_heat / Lambda_normal). Each region has its own heat
          indicator per year; one region = a regional (undiversified) portfolio.
    """
    Lam = np.atleast_2d(Lam)
    nd, n = Lam.shape
    j = rng.integers(0, nd, n_years) if nd > 1 else np.zeros(n_years, int)
    if draws is not None and all(k in draws for k in ("sigma_z", "p_E", "k_E")):
        # systemic parameters uncertain as well: one parameter vector per simulated year
        sz, pe, ke = (np.asarray(draws[k])[j] for k in ("sigma_z", "p_E", "k_E"))
        reg = rng.random(n_years) < pe
        mult = np.exp(sz * rng.standard_normal(n_years) - sz ** 2 / 2) * np.where(reg, ke, 1.0)
    else:
        mult, reg = systemic_multipliers(n_years, sysp["sigma_z"], sysp["p_E"], sysp["k_E"], rng)
    dT = rng.normal(0.0, sigma_T, n_years) if sigma_T > 0 else np.zeros(n_years)
    if g is None:
        tot = Lam.sum(axis=1)[j] * mult
    else:
        # sum_k Lam_k exp(g_k dT) tabulated on a dT grid per draw, then interpolated
        G = np.atleast_2d(g)
        grid = np.linspace(-5 * sigma_T - 1e-9, 5 * sigma_T + 1e-9, 81)
        tab = np.stack([(Lam[a][None, :] * np.exp(G[a % G.shape[0]][None, :] * grid[:, None])).sum(axis=1)
                        for a in range(nd)])
        tt = np.empty(n_years)
        for a in range(nd):
            sel = j == a
            tt[sel] = np.interp(dT[sel], grid, tab[a])
        tot = tt * mult
    if heat is not None:
        reg_id = np.asarray(heat["region"])
        R = np.atleast_2d(heat["ratio"])
        nr = int(reg_id.max()) + 1
        # extra expected events in a heat year, per draw and region
        extra = np.stack([np.bincount(reg_id, Lam[a] * (R[a % R.shape[0]] - 1.0), minlength=nr) for a in range(nd)])
        U = rng.random((n_years, max(nr, heat.get("n_draw", nr))))   # fixed width -> common random numbers
        H = U[:, :nr] < heat["p"]
        tot = tot + (H * extra[j]).sum(axis=1) * mult
    N = rng.poisson(tot)
    yr = np.repeat(np.arange(n_years), N)
    jj = j[yr]
    # unit of each event (probability proportional to its intensity in that draw)
    cum = np.cumsum(Lam, axis=1)
    cum /= cum[:, -1:]
    u = rng.random(len(yr))
    unit = np.empty(len(yr), int)
    for a in np.unique(jj):
        sel = jj == a
        unit[sel] = np.searchsorted(cum[a], u[sel])
    unit = np.minimum(unit, n - 1)
    ps = 1.0 if draws is None else np.asarray(draws["pd_scale"])[jj]
    ds = 1.0 if draws is None else np.asarray(draws["dt_scale"])[jj]
    pr = sev["price"] if draws is None else np.asarray(draws["price"])[jj]
    ins, gu, _ = sample_events(len(yr), sev["cls_p"], sev["pd"], sev["dt_mean"], sev["dt_cv"], sev["ded"],
                               sev["wait"], np.asarray(e_day)[unit], pr, rng, ps, ds,
                               sev.get("limit", np.inf), sev.get("bi_period", np.inf))
    Lins = np.bincount(yr, ins, minlength=n_years)
    Lgu = np.bincount(yr, gu, minlength=n_years)
    return dict(ins=Lins, gu=Lgu, N=N, reg=reg)


def capital(L, q=0.995):
    var = float(np.quantile(L, q))
    return dict(mean=float(L.mean()), var=var, scr=var - float(L.mean()),
                tvar=float(L[L >= var].mean()))


def premiums(pi, scr, load, coc):
    pi = np.asarray(pi, float)
    return (1 + load) * pi + coc * scr * pi / pi.sum()
