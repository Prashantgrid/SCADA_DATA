"""Benchmark tariffs an insurer could use without the twin, and metrics to compare them with the truth.

age-only   : one rate for all units of the same age (the matched benchmark of the main text);
yield      : usage-based rating on measured daily energy, log-linear with the best-fitting elasticity
             (an upper bound on what production data alone can do);
experience : plant-level Buhlmann-Straub credibility on simulated claim counts (Poisson assumption for the
             within-plant variance), i.e. standard experience rating after `years` of claims;
twin       : the model with the twin's sampling noise in (theta, beta) and in anomaly sizes.
All tariffs are rescaled to the true total expected loss, so only the allocation across units is compared.
"""
import numpy as np
from scipy.stats import spearmanr


def rescale(T, true):
    return T * true.sum() / T.sum()


def metrics(T, true):
    T = rescale(np.asarray(T, float), true)
    rel = T / true - 1
    return dict(misalloc=float(np.abs(T - true).sum() / (2 * true.sum())), mape=float(np.mean(np.abs(rel))),
                rho=(float(spearmanr(T, true)[0]) if np.ptp(T)>1e-14 and np.ptp(true)>1e-14 else float("nan")), share25=float(np.mean(np.abs(rel) > 0.25)))


def adverse(T, T_twin, true, margin=0.05):
    """Loss ratio of the units that stay with tariff T when a twin-priced competitor undercuts by > margin."""
    T, Tt = rescale(T, true), rescale(T_twin, true)
    stay = ~(Tt < (1 - margin) * T)
    return dict(share_leaving=float(1 - stay.mean()), loss_ratio_stayers=float(true[stay].sum() / T[stay].sum()))


def yield_fit(e_day, pi):
    b, a = np.polyfit(np.log(e_day), np.log(pi), 1)
    return a, b


def yield_tariff(e_day, coef):
    a, b = coef
    return np.exp(a + b * np.log(e_day))


def experience(Lam_true, sev_unit, plant, years, rng):
    """Plant-level Buhlmann-Straub credibility premium from `years` of simulated claim counts."""
    N = rng.poisson(Lam_true * years)
    P = int(plant.max()) + 1
    m_p = np.bincount(plant, minlength=P) * float(years)
    N_p = np.bincount(plant, N, minlength=P)
    X_p = N_p / m_p
    m = m_p.sum()
    Xb = N.sum() / m
    a = (np.sum(m_p * (X_p - Xb) ** 2) - (P - 1) * Xb) / (m - np.sum(m_p ** 2) / m)
    a = max(a, 0.0)
    Z = m_p / (m_p + Xb / a) if a > 0 else np.zeros(P)
    f = Z * X_p + (1 - Z) * Xb
    return f[plant] * sev_unit, Z
