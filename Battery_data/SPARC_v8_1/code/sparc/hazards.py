"""Failure rates of the four causes (Section III and Appendix A of the manuscript).

Cause order everywhere: 0 battery, 1 PCS, 2 controls, 3 BOS.  Rates are per year.

Severity tier.  The score zeta (Appendix A) is turned into a claim-size distribution by the expected-tier
mixture: a unit's claim size has the pmf (1 - frac zeta) pmf[floor zeta] + frac zeta pmf[ceil zeta] (tier
capped at 3).  This is the expectation of the reproducible floor/ceil rounding of Appendix A; it is
deterministic and smooth in zeta, so small experiments do not depend on one random draw.
"""
from dataclasses import dataclass
import numpy as np

from .params import Params, PERIOD_YEARS


@dataclass
class PeriodRates:
    h: np.ndarray        # (4, S) cause rates per year, after the cap
    p_f: np.ndarray      # (S,)  failure probability of a section in the period, Eq. (pf)
    p_u: np.ndarray      # (S,)  claim probability of one unit, Eq. (punit)
    w: np.ndarray        # (4, S) cause weights, Eq. (weights)
    tier_w: np.ndarray   # (S, 4) weights of severity tiers 0..3 (expected-tier mixture)
    zeta: np.ndarray     # (S,)  severity score


def base_rate(a, hp):
    """Age-based rate h_c0(a) = alpha + beta exp(-a/theta) + delta a, Eq. (base_hazard). Returns (4, ...)."""
    a = np.asarray(a, dtype=float)
    al, be, th, de = (np.asarray(x, dtype=float).reshape((4,) + (1,) * a.ndim) for x in (hp.alpha, hp.beta, hp.theta, hp.delta))
    return al + be * np.exp(-a[None] / th) + de * a[None]


def severity_score(Hk, Tmax, lp):
    a, h0, hn, hc = lp.zeta_h
    b, t0, tn, tc = lp.zeta_T
    z = a * np.clip((Hk - h0) / hn, 0, hc) + b * np.clip((Tmax - t0) / tn, 0, tc)
    return np.clip(z, 0.0, lp.zeta_max)


def tier_weights(zeta):
    """(S, 4) weights: 1 - frac on floor(zeta), frac on the next tier (tier capped at 3)."""
    zeta = np.asarray(zeta, dtype=float)
    fl = np.minimum(np.floor(zeta), 3).astype(int)
    fr = np.where(fl >= 3, 0.0, zeta - fl)
    W = np.zeros(zeta.shape + (4,))
    idx = np.arange(zeta.size)
    W.reshape(-1, 4)[idx, fl.ravel()] += 1.0 - fr.ravel()
    W.reshape(-1, 4)[idx, np.minimum(fl + 1, 3).ravel()] += fr.ravel()
    return W


def tier_weights_from_int(tier):
    """(S, 4) one-hot weights for integer tiers (used in tests)."""
    tier = np.asarray(tier, dtype=int)
    W = np.zeros(tier.shape + (4,))
    W.reshape(-1, 4)[np.arange(tier.size), tier.ravel()] = 1.0
    return W


def humidity_factor(T_hum, hp):
    """Site humidity factor of the controls rate, 1 + 0.15 min(T_hum / 720 h, 2) (Appendix A)."""
    return 1.0 + hp.hum_coef * min(T_hum / hp.hum_norm_h, hp.hum_cap)


def _finish(h, hp, Hk, Tmax, lp):
    S_tot = h.sum(axis=0)
    scale = np.where(S_tot > hp.rate_cap, hp.rate_cap / np.maximum(S_tot, 1e-300), 1.0)
    h = h * scale[None]
    S_tot = h.sum(axis=0)
    p_f = 1.0 - np.exp(-PERIOD_YEARS * S_tot)
    n = lp.units_per_section
    p_u = 1.0 - (1.0 - p_f) ** (1.0 / n)
    w = h / S_tot[None]
    zeta = severity_score(Hk, Tmax, lp)
    return PeriodRates(h, p_f, p_u, w, tier_weights(zeta), zeta)


def condition_rates(a, Hb, Hp, Href_b, Href_p, T_hum, T_heat, T_max, m, params: Params,
                    Hbar_b=None, Hbar_p=None, Href_g=None):
    """Condition model, Eqs. (hazard) and (hazard_cb).

    a: (S,) plant ages at the start of the period, or (4, S) ages per cause (battery and PCS ages restart
    when they are renewed); Hb, Hp: (S,) condition at the start of the period;
    Href_*: reference path at the battery / PCS age (scalars or (S,)); Href_g: reference of the controls/BOS
    factor g at plant age (default max(Href_b, Href_p)); T_hum scalar (site); T_heat, T_max: (S,); m: (4, S)."""
    hp, lp = params.hazard, params.loss
    a = np.asarray(a, dtype=float)
    if a.ndim == 2:      # per-cause ages (4, S): renewed batteries / converters restart their age-based rate
        h0 = np.stack([base_rate(a[c], hp)[c] for c in range(4)])
    else:
        h0 = base_rate(a, hp)
    Hbar_b = Hb.mean() if Hbar_b is None else Hbar_b
    Hbar_p = Hp.mean() if Hbar_p is None else Hbar_p
    lo, hi = hp.cond_clip
    mb = np.clip(np.exp(hp.g_abs[0] * (Hb - Href_b) + hp.g_rel[0] * (Hb - Hbar_b)), lo, hi)
    mp = np.clip(np.exp(hp.g_abs[1] * (Hp - Href_p) + hp.g_rel[1] * (Hp - Hbar_p)), lo, hi)
    Hk = np.maximum(Hb, Hp)
    Href_g = np.maximum(Href_b, Href_p) if Href_g is None else Href_g   # controls/BOS: plant-age reference
    g = np.clip(np.exp(hp.g_coef * (Hk - Href_g)), *hp.g_clip)
    hum = humidity_factor(T_hum, hp)
    heat = 1.0 + hp.heat_coef * np.minimum(T_heat / hp.heat_norm_h, hp.heat_cap)
    h = np.empty_like(h0)
    h[0] = h0[0] * mb * m[0]
    h[1] = h0[1] * mp * m[1]
    h[2] = h0[2] * hum * g * m[2]
    h[3] = h0[3] * heat * np.sqrt(g) * m[3]
    return _finish(h, hp, Hk, T_max, lp)


def reference_rates(a, Href_b, Href_p, Tmax_ref, T_hum, params: Params, kappa=1.0, effective_age=False):
    """Age model (kappa = 1) and class model (kappa = kappa_s).

    Condition, defect, maintenance and section-exposure factors equal one.  The site humidity factor of the
    controls rate is kept, because relative humidity is common site data that the age model knows.  The
    severity tier is evaluated at the reference state (reference path and reference-run peak temperature).
    """
    hp, lp = params.hazard, params.loss
    a = np.asarray(a, dtype=float)
    h = kappa * base_rate(a, hp)
    if effective_age:    # effective-age class model: battery and PCS age kappa times faster, h0(kappa a)
        h[:2] = base_rate(kappa * a, hp)[:2]
    h[2] = h[2] * humidity_factor(T_hum, hp)
    Hk = np.full(a.shape, max(Href_b, Href_p))
    Tm = np.full(a.shape, Tmax_ref)
    return _finish(h, hp, Hk, Tm, lp)


def rates_from_h(h, tier_w, params: Params):
    """PeriodRates from given cause rates h (4, S) and severity-tier weights (S, 4): rate cap, Eq. (pf),
    Eq. (punit) and the cause weights, as in the condition model (used by the fleet-fitted tariffs)."""
    hp, lp = params.hazard, params.loss
    h = np.asarray(h, dtype=float)
    S_tot = h.sum(axis=0)
    scale = np.where(S_tot > hp.rate_cap, hp.rate_cap / np.maximum(S_tot, 1e-300), 1.0)
    h = h * scale[None]
    S_tot = h.sum(axis=0)
    p_f = 1.0 - np.exp(-PERIOD_YEARS * S_tot)
    p_u = 1.0 - (1.0 - p_f) ** (1.0 / lp.units_per_section)
    return PeriodRates(h, p_f, p_u, h / S_tot[None], np.asarray(tier_w, dtype=float),
                       np.full(h.shape[1], np.nan))
