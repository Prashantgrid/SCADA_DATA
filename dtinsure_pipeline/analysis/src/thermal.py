"""Thermal digital twin identified from SCADA without an ambient sensor.

Two-way fixed-effects model on the 1-min panel of internal temperature:
    T_{k,t} = a_t + theta_k + beta_k * (F_tau * Ploss_k)(t) + e_{k,t},
where a_t (common site driver: ambient + irradiance on the enclosures) is estimated from the
fleet itself, theta_k is a unit offset (mounting, airflow), beta_k [K/kW] an effective thermal
resistance to the loss power, and F_tau a first-order low-pass filter (time constant tau).
Estimated by alternating least squares on on-grid minutes; tau selected by time-blocked CV.
"""
import numpy as np


def lowpass(X, tau, reset=None):
    """First-order filter along axis 0 (minutes). X: (n_t, n_units)."""
    from scipy.signal import lfilter
    a = np.exp(-1.0 / tau)
    return lfilter([1 - a], [1.0, -a], np.asarray(X, float), axis=0)   # y_i = a y_{i-1} + (1-a) x_i, y_{-1}=0


def fit_als(Tv, F, mask, iters=40):
    K = Tv.shape[1]
    th = np.zeros(K)
    be = np.full(K, 3.0)
    al = None
    for _ in range(iters):
        R = np.where(mask, Tv - th[None, :] - be[None, :] * F, np.nan)
        cnt = mask.sum(axis=1)
        al = np.where(cnt > 0, np.nansum(R, axis=1) / np.maximum(cnt, 1), np.nan)
        for k in range(K):
            m = mask[:, k] & ~np.isnan(al)
            A = np.column_stack([np.ones(m.sum()), F[m, k]])
            th[k], be[k] = np.linalg.lstsq(A, Tv[m, k] - al[m], rcond=None)[0]
        shift = th.mean()
        th -= shift
    return al, th, be


def common_driver_loo(Tv, F, th, be, mask):
    """Leave-one-unit-out common driver a_t^(-k) (so a unit never predicts itself)."""
    R = np.where(mask, Tv - th[None, :] - be[None, :] * F, 0.0)
    cnt = mask.sum(axis=1, keepdims=True)
    tot = R.sum(axis=1, keepdims=True)
    loo = (tot - R) / np.maximum(cnt - mask, 1)
    loo[(cnt - mask) == 0] = np.nan
    return loo


def evaluate(Tv, F, th, be, mask):
    a = common_driver_loo(Tv, F, th, be, mask)
    pred = a + th[None, :] + be[None, :] * F
    err = np.where(mask, Tv - pred, np.nan)
    rmse_u = np.sqrt(np.nanmean(err ** 2, axis=0))
    bias_u = np.nanmean(err, axis=0)
    return dict(rmse=float(np.sqrt(np.nanmean(err ** 2))), mae=float(np.nanmean(np.abs(err))),
                rmse_units=rmse_u, bias_units=bias_u, err=err, pred=pred)


def select_tau(Tv, L, mask, days, taus=(5, 15, 30, 45, 60, 90), n_folds=4):
    """Time-blocked cross-validation over days."""
    ud = np.unique(days[~np.isnan(days)])
    folds = np.array_split(ud, n_folds)
    scores = {}
    for tau in taus:
        F = lowpass(L, tau)
        se, n = 0.0, 0
        for fd in folds:
            test = np.isin(days, fd)[:, None] & mask
            train = mask & ~test
            _, th, be = fit_als(Tv, F, train, iters=25)
            ev = evaluate(Tv, F, th, be, test)
            e = ev["err"][test]
            se += np.nansum(e ** 2)
            n += np.isfinite(e).sum()
        scores[tau] = float(np.sqrt(se / n))
    best = min(scores, key=scores.get)
    return best, scores


def loss_model(S, c):
    """Converter loss power [kW] as a function of apparent power S [kVA] (fleet fit)."""
    return c[0] + c[1] * S + c[2] * S ** 2


def fit_loss_model(S, Ploss):
    A = np.column_stack([np.ones_like(S), S, S ** 2])
    c = np.linalg.lstsq(A, Ploss, rcond=None)[0]
    r2 = 1 - np.var(Ploss - A @ c) / np.var(Ploss)
    return c, float(r2)
