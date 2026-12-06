"""Climate stress on the twin-derived temperature response: warming levels and regional heat seasons.

A shift of the ambient driver by x K shifts internal and junction temperatures by x (delta model, Eq. 5), so each
unit's mechanism damage ratio rho_m(x) = D_m(x)/D_m(0) comes from full rainflow runs at x in GRID (stage 2).
Stress-independent failures follow a handbook-style Arrhenius factor (MIL-HDBK-217F pi_T) over the unit's measured
operating-temperature histogram, pi(x) = sum h exp(-E_r/(T+x)) / sum h exp(-E_r/T).
A climate level (c, f, dI) has a chronic shift c, heat-season probability f * p_H0, and heat seasons dT_H0 + dI
above today's normal (config.CLIMATE). In a heat year the season lasts D days; multipliers are averaged over the year.
"""
import numpy as np

import config as C
import mission
import reliability as RL

GRID = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
SCEN = ["base", "amb1", "amb2", "amb4", "amb6", "amb8", "amb10", "amb12"]


def log_ratio_curves(Am):
    """(n_measured, 3 mechanisms, len(GRID)) log damage ratios."""
    return np.stack([np.log(Am[s] / Am["base"]) for s in SCEN], axis=-1)


def random_curves(st, E_r):
    """(n_measured, len(GRID)) Arrhenius factor of stress-independent failures over operating minutes."""
    TM = mission.TMID + mission.K0
    H = np.array([st.hist_base(s) for s in st.SN])
    base = H @ np.exp(-E_r / TM)
    return np.stack([(H @ np.exp(-E_r / (TM + x))) / base for x in GRID], axis=-1)


def _interp_rows(M, x):
    """Linear interpolation along the last axis at scalar x (linear extrapolation beyond the grid)."""
    i = np.clip(np.searchsorted(GRID, x) - 1, 0, len(GRID) - 2)
    t = (x - GRID[i]) / (GRID[i + 1] - GRID[i])
    return M[..., i] + t * (M[..., i + 1] - M[..., i])


def unit_multipliers(Amech, parent, LR, RC, x):
    """Combined acceleration multiplier rho_j(x) and random-failure factor pi_j(x) for fleet units.
    Amech: (n, 3) unit mechanism factors (already weighted later); LR, RC from the measured parents."""
    lr = _interp_rows(LR, x)[parent]                      # (n, 3)
    rc = _interp_rows(RC, x)[parent]                      # (n,)
    return lr, rc


def year_factors(Amech, w, parent, LR, RC, level, D, dT_H0):
    """Normal-year and heat-year multipliers (a_n, a_h, r_n, r_h), each (n,), for a climate level."""
    c, f, dI = level
    A0 = Amech @ w
    lr_n, rc_n = unit_multipliers(Amech, parent, LR, RC, c)
    # AR6 intensity changes refer to the extreme itself and already include the mean warming c: the heat season
    # sits dT_H0 + dI above today's normal (and never below the shifted normal)
    lr_h, rc_h = unit_multipliers(Amech, parent, LR, RC, max(dT_H0 + dI, c))
    a_n = (Amech * np.exp(lr_n)) @ w / A0
    a_hot = (Amech * np.exp(lr_h)) @ w / A0
    s = D / 365.0
    a_h = (1 - s) * a_n + s * a_hot
    r_h = (1 - s) * rc_n + s * rc_h
    return a_n, a_h, rc_n, r_h


def heat_prob(level):
    return min(C.CLIMATE["p_H0"][0] * level[1], 1.0)


def expected_path(A, A_past, fac, p_H, rp, years, fac_past=None, p_past=None):
    """Expected events per policy year with climate (mean-field over heat years). fac = (a_n, a_h, r_n, r_h)."""
    lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
    a_n, a_h, r_n, r_h = fac
    a_e = (1 - p_H) * a_n + p_H * a_h
    r_e = (1 - p_H) * r_n + p_H * r_h
    if fac_past is None:
        a_past = 1.0
    else:
        a_past = (1 - p_past) * fac_past[0] + p_past * fac_past[1]
    return RL.events_path(A, A_past, np.tile(a_e, (years, 1)), np.tile(r_e, (years, 1)), rp["psi"], lam_r, eta,
                          rp["kappa"], C.RELIAB["t0"][0], a_past)


def year_lams(A, A_past, fac, p_H, rp, year, fac_past=None, p_past=None):
    """Expected events in policy year `year` if it is a normal year / a heat year (history at expected climate)."""
    lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
    a_n, a_h, r_n, r_h = fac
    a_e = (1 - p_H) * a_n + p_H * a_h
    r_e = (1 - p_H) * r_n + p_H * r_h
    a_past = 1.0 if fac_past is None else (1 - p_past) * fac_past[0] + p_past * fac_past[1]
    out = []
    for a_y, r_y in ((a_n, r_n), (a_h, r_h)):
        ap = np.vstack([np.tile(a_e, (year, 1)), a_y[None, :]])
        rpth = np.vstack([np.tile(r_e, (year, 1)), r_y[None, :]])
        out.append(RL.events_path(A, A_past, ap, rpth, rp["psi"], lam_r, eta, rp["kappa"], C.RELIAB["t0"][0],
                                  a_past)[-1])
    return out[0], out[1]
