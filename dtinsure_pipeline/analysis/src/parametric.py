"""Parametric heat-cover design with the digital twin (Sections 3.4, 7.7 and 8.5 of the manuscript).

Index x: 42-day regional ambient anomaly [K], observed independently of the insured (weather station or satellite).
The twin maps x to each unit's excess expected insured loss: the heat-wave policy year plus the damage carried into
the renewal year, relative to a normal year. Tier edges are placed where the portfolio curve (excess loss as a
fraction of the annual expected insured loss) crosses fixed levels; each tier pays the mean of the curve inside it.
Basis risk B = sum |pay - excess| / sum excess over a grid of index values (per unit or aggregated per plant).
"""
import numpy as np

import climate as CL
import config as C
import reliability as RL

LEVELS = (0.01, 0.02, 0.03, 0.04)
X_DESIGN = np.round(np.arange(0.0, 8.0001, 0.25), 2)    # grid used to place the tiers
X_EVAL = np.round(np.arange(2.0, 8.0001, 0.5), 2)       # index values at which basis risk is evaluated
D_INDEX = 42.0                                          # days of the index window (contract definition)


def heat_excess(A_now, A_na, Amech, w, par, LR, RC, fac0, p0, rp, mbar, m_ins, xs, D=D_INDEX):
    """Excess expected insured loss [EUR] of each unit, (len(xs), n), for a heat wave of x K over D days."""
    lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
    a_e = (1 - p0) * fac0[0] + p0 * fac0[1]
    r_e = (1 - p0) * fac0[2] + p0 * fac0[3]
    out = []
    for x in xs:
        fac = CL.year_factors(Amech, w, par, LR, RC, (0.0, 1.0, 0.0), D, x)
        ln, lh = CL.year_lams(A_now, A_na, fac, p0, rp, 0, fac0, p0)
        ph = RL.events_path(A_now, A_na, np.vstack([fac[1], a_e]), np.vstack([fac[3], r_e]), rp["psi"], lam_r, eta,
                            rp["kappa"], C.RELIAB["t0"][0], a_e)[1]
        pn = RL.events_path(A_now, A_na, np.vstack([fac[0], a_e]), np.vstack([fac[2], r_e]), rp["psi"], lam_r, eta,
                            rp["kappa"], C.RELIAB["t0"][0], a_e)[1]
        out.append(((lh - ln) + (ph - pn)) * mbar * m_ins)
    return np.array(out)


def design_tiers(xs, G, levels=LEVELS):
    """Tier edges where the portfolio curve G(x) crosses `levels`; payout = mean of G inside each tier."""
    xs = np.asarray(xs)
    edges = [float(np.interp(l, G, xs)) for l in levels] + [float(xs[-1])]
    pays = []
    for j in range(len(levels)):
        inb = (xs >= edges[j]) & ((xs < edges[j + 1]) if j < len(levels) - 1 else (xs <= edges[j + 1]))
        # a tier of zero width (curve does not reach the next level inside the grid) is never paid; give it the edge value
        pays.append(float(np.asarray(G)[inb].mean()) if inb.any() else float(np.interp(edges[j], xs, G)))
    return edges[:-1], pays


def tier_of(x, edges, pays):
    """Payout fraction of the tier containing each index value (0 below the first edge)."""
    x = np.atleast_1d(x)
    k = np.searchsorted(np.asarray(edges), x, side="right") - 1
    return np.where(k >= 0, np.asarray(pays)[np.clip(k, 0, len(pays) - 1)], 0.0)


def basis_risk(exc, pay, plant=None):
    """sum |pay - exc| / sum exc over all index values (rows) and units (columns), optionally per plant."""
    if plant is not None:
        P = int(plant.max()) + 1
        exc = np.stack([np.bincount(plant, r, minlength=P) for r in exc])
        pay = np.stack([np.bincount(plant, r, minlength=P) for r in pay])
    return float(np.abs(pay - exc).sum() / exc.sum())


# ---------------------------------------------------------------- market-practice payout structures
# Structures of parametric covers in the market: binary (one strike, fixed payout), linear between a strike and an
# exit, and stepped (stair-stepped tiers); payouts are shares of the policy limit (equal per inverter, all units share
# the same sum insured) or scale with expected generation (energy-shortfall covers). Every structure is calibrated to
# the same portfolio expected-loss curve G(x), so the comparison isolates structure and allocation.
STRIKE_BINARY = 4.0          # K, the assumed 1-in-10-year regional heat season
EXIT = 8.0                   # K


def structures(xs, G, x_eval=None):
    """Payout fractions (of the annual expected insured loss) at x_eval for the four structures."""
    xs, G = np.asarray(xs), np.asarray(G)
    x_eval = xs if x_eval is None else np.asarray(x_eval)
    out = {}
    m = xs >= STRIKE_BINARY
    out["binary"] = np.where(x_eval >= STRIKE_BINARY, float(G[m].mean()), 0.0)
    s = float(np.interp(LEVELS[0], G, xs))
    m = (xs >= s) & (xs <= EXIT)
    den = float(np.sum((xs[m] - s) ** 2))
    # if G never reaches the first level inside the grid, the strike sits at the exit and the linear cover pays nothing
    k = float(np.sum((xs[m] - s) * G[m]) / den) if den > 0 else 0.0
    out["linear"] = k * np.clip(np.minimum(x_eval, EXIT) - s, 0.0, None)
    edges, pays = design_tiers(xs, G)
    out["stepped"] = tier_of(x_eval, edges, pays)
    out["curve"] = np.interp(x_eval, xs, G)
    params = dict(binary=dict(strike=STRIKE_BINARY, payout=float(G[xs >= STRIKE_BINARY].mean())),
                  linear=dict(strike=s, exit=EXIT, tick_per_K=k), stepped=dict(edges=edges, payouts=pays))
    return out, params


def design_matrix(fracs, level, weights):
    """Payout matrices for every structure x allocation; weights: dict name -> (n,) with mean one."""
    return {f"{s}_{a}": f[:, None] * level * w[None, :] for s, f in fracs.items() for a, w in weights.items()}
