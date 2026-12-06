"""Mission profiles -> relative damage rates -> acceleration factors.

Temperatures
  T_int : measured internal (cabinet) temperature; night gaps (logger asleep) are linearly interpolated.
  T_j   : semiconductor junction proxy, T_j = T_int + r_jh * P_loss (r_jh folds the semiconductor share of the
          converter loss and the junction-to-cabinet thermal resistance; uncertain, see config.PRIORS).

Mechanisms (per-cycle damage from rainflow counting of T_j, ASTM E1049):
  bond wire  : CIPS08 (Bayerer et al. 2008)  N_f ∝ ΔT^b1 exp(b2 / T_min[K]); the heating time t_on is outside the
               model's calibration range for all field cycles, so it is held fixed and cancels in ratios.
  solder     : Coffin-Manson-Arrhenius (Norris-Landzberg) N_f ∝ ΔT^-n exp(Ea_s / (k T_max[K])).
  activated  : thermally activated ageing of capacitors, fans and control electronics during operating minutes,
               rate ∝ exp(-Ea/(k T_int[K])).
Only damage *ratios* are used: A_{k,m} = D_{k,m} / D_{ref,m}, with D_ref the fleet median of the measured units
under measured operation, so absolute constants cancel.
"""
import numpy as np
import rainflow

import thermal

K0 = 273.15
MECH = ("bond", "solder", "arrh")


def fill_gaps(x):
    """Linear interpolation over NaN runs (night logger gaps); edges held constant."""
    x = np.asarray(x, float).copy()
    n = np.isnan(x)
    if n.all():
        return x
    i = np.arange(len(x))
    x[n] = np.interp(i[n], i[~n], x[~n])
    return x


def cycles(Tj, day_index, thr=2.0):
    """Rainflow cycles of a temperature series. Returns dict of arrays (dT, Tmin, Tmax, count, day)."""
    out = [(r, m, c, s) for r, m, c, s, _ in rainflow.extract_cycles(Tj) if r >= thr]
    if not out:
        z = np.zeros(0)
        return dict(dT=z, Tmin=z, Tmax=z, n=z, day=z.astype(int))
    r, m, c, s = map(np.array, zip(*out))
    return dict(dT=r, Tmin=m - r / 2, Tmax=m + r / 2, n=c, day=day_index[s.astype(int)])


def temp_hist(Tint, op, day_index, n_days, edges):
    """Operating-minute histogram of T_int per day (for fast Arrhenius sums)."""
    H = np.zeros((n_days, len(edges) - 1))
    t = Tint[op]
    dd = day_index[op]
    b = np.clip(np.digitize(t, edges) - 1, 0, len(edges) - 2)
    np.add.at(H, (dd, b), 1.0)
    return H


EDGES = np.arange(-30.0, 110.01, 0.25)
TMID = 0.5 * (EDGES[1:] + EDGES[:-1])


def profile(Tint, Ploss, op, day_index, n_days, r_jh, thr=2.0):
    """Stress summary of one unit under one scenario: cycles of T_j and the operating-temperature histogram."""
    Ti = fill_gaps(Tint)
    Tj = Ti + r_jh * Ploss
    return dict(cyc=cycles(Tj, day_index, thr), hist=temp_hist(Ti, op & ~np.isnan(Ti), day_index, n_days, EDGES))


def damage(prof, p, n_days):
    """Daily relative damage per mechanism (arbitrary but mechanism-consistent units). p: parameter dict."""
    c = prof["cyc"]
    D = np.zeros((3, n_days))
    if len(c["n"]):
        db = c["n"] * c["dT"] ** p["b1"] * np.exp(-p["b2"] / (c["Tmin"] + K0))   # b1 = |CIPS08 exponent|
        ds = c["n"] * c["dT"] ** p["n_cm"] * np.exp(-p["Ea_s"] / (c["Tmax"] + K0))
        np.add.at(D[0], c["day"], db)
        np.add.at(D[1], c["day"], ds)
    D[2] = prof["hist"] @ np.exp(-p["Ea_a"] / (TMID + K0))
    return D


# ---------------------------------------------------------------- scenario transforms of the measured panel
def transform(sc, T, P, Q, L, qop, beta, tau, c_loss, R_night, hour, S_max=215.0):
    """Counterfactual (T_int, P_loss, operating mask, extras) for one unit.

    The twin is used as a *delta model* on top of the measurement, so measured dynamics and noise are kept:
        T' = T + beta * F_tau(dL_day) + R_night * F_tau(dL_night) + dT_amb (+ d_beta * F_tau(L'_day) + d_theta).
    sc keys (all optional): pf, cap_kw, qnight_kvar (>=0; 0 removes night reactive power), amb, dbeta, dtheta,
    detrend (array subtracted from T, e.g. an estimated anomaly component).
    """
    Pn = np.nan_to_num(P)
    Qn = np.nan_to_num(Q)
    S = np.sqrt(Pn ** 2 + Qn ** 2)
    Pn2, Qn2 = Pn.copy(), Qn.copy()
    extra = dict(kvarh=0.0, kwh_lost=0.0)
    day = Pn > 2
    if sc.get("cap_kw") is not None:
        Pn2 = np.minimum(Pn2, sc["cap_kw"])
    if sc.get("pf") is not None:
        qd = np.where(day, Pn2 * np.tan(np.arccos(sc["pf"])), Qn2)
        S2 = np.sqrt(Pn2 ** 2 + qd ** 2)
        over = day & (S2 > S_max)              # apparent-power limit: active power reduced (reactive priority)
        Pn2 = np.where(over, np.sqrt(np.maximum(S_max ** 2 - qd ** 2, 0)), Pn2)
        Qn2 = qd
    if sc.get("qnight_kvar") is not None:
        h0, h1 = sc.get("qnight_hours", (18.4, 6.07))
        night = ((hour >= h0) | (hour < h1)) & ~day
        Qn2 = np.where(~day, 0.0, Qn2)
        Qn2 = np.where(night, sc["qnight_kvar"], Qn2)
    extra["kwh_lost"] = float((Pn - Pn2).clip(0).sum() / 60)
    extra["kvarh"] = float(np.abs(Qn2).sum() / 60)
    extra["kvarh_night"] = float(np.abs(Qn2[~day]).sum() / 60)
    extra["kwh"] = float(Pn2.sum() / 60)
    S2 = np.sqrt(Pn2 ** 2 + Qn2 ** 2)
    day2 = Pn2 > 2
    qop2 = (~day2) & (S2 > 20)
    # loss change: keep the unit's measured loss residual, change the modelled part
    L2 = np.where(day2, L + thermal.loss_model(S2, c_loss) - thermal.loss_model(S, c_loss), 0.0)
    L2 = np.where(qop2, thermal.loss_model(S2, c_loss), L2)
    L2 = np.clip(L2, 0, None)
    dL = L2 - L
    extra["dloss_kwh_day"] = float((dL * day2).sum() / 60)     # extra conversion losses while exporting
    extra["dloss_kwh_night"] = float((dL * ~day2).sum() / 60)  # losses drawn from the grid at night
    dT = beta * thermal.lowpass((dL * day2)[:, None], tau)[:, 0] \
        + R_night * thermal.lowpass((dL * ~day2)[:, None], tau)[:, 0]
    T2 = fill_gaps(T) + dT + sc.get("amb", 0.0) + sc.get("dtheta", 0.0)
    if sc.get("dbeta"):
        T2 = T2 + sc["dbeta"] * thermal.lowpass((L2 * day2)[:, None], tau)[:, 0]
    if sc.get("detrend") is not None:
        T2 = T2 - sc["detrend"]
    return T2, L2, day2 | qop2, extra
