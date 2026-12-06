"""Decision layer: budgeted condition-based cooling service (value of information), and helpers for
multi-year expected-event windows used by the reactive-power and curtailment trade-offs."""
import numpy as np

import config as C
import pipeline
import reliability


def window_events(A_before, A_after, rp, years):
    """Expected events in policy years y = 0..years-1 (ages t0+y .. t0+y+1) when the stress changes from
    A_before (before inception) to A_after (from inception on). Returns (years, n_units)."""
    lam_r, eta = reliability.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
    t0, k, psi = C.RELIAB["t0"][0], rp["kappa"], rp["psi"]
    out = []
    for y in range(years):
        a0, a1 = t0 + y, t0 + y + 1
        v0 = A_before * t0 + A_after * y
        v1 = v0 + A_after
        out.append(lam_r + (1 - psi) * (reliability.Hw(a1, eta, k) - reliability.Hw(a0, eta, k))
                   + psi * (reliability.Hw(v1, eta, k) - reliability.Hw(v0, eta, k)))
    return np.array(out)


def disc(n, r):
    return (1 + r) ** -np.arange(n)


def service_benefit(A0, A_na, A_s, anom, gu_event, c_unpl, rp, cp):
    """Expected discounted failure-cost reduction from servicing each unit now.
    Without service an anomaly persists until the next inspection (mean insp_delay) and may escalate into an
    unplanned minor failure at rate r_esc; the structural part of the thermal resistance stays."""
    ny = C.COST["svc_years"][0]
    d = disc(ny, C.COST["disc"][0])
    tau = C.COST["insp_delay"][0]
    struct = (d[:, None] * (window_events(A_na, A_na, rp, ny) - window_events(A_na, A_s, rp, ny))).sum(axis=0)
    anom_wear = (window_events(A_na, A0, rp, 1)[0] - window_events(A_na, A_na, rp, 1)[0]) * tau
    esc = anom * (1 - np.exp(-cp["r_esc"] * tau)) * c_unpl
    return (struct + anom_wear) * gu_event + esc


def allocation_curves(b_true, b_est, cost, rng, n_random=200):
    """Cumulative net value of servicing B units (B = 0..n) when ranking by the twin's estimate,
    at random (no condition information), and with perfect information."""
    n = len(b_true)
    B = np.arange(n + 1)
    dt = np.concatenate([[0], np.cumsum(b_true[np.argsort(-b_est)])])
    orc = np.concatenate([[0], np.cumsum(np.sort(b_true)[::-1])])
    rnd = B * b_true.mean()
    return dict(B=B, dt=dt - B * cost, oracle=orc - B * cost, random=rnd - B * cost)


def voi_summary(cur):
    i_dt, i_or = int(np.argmax(cur["dt"])), int(np.argmax(cur["oracle"]))
    best_rnd = max(0.0, float(cur["random"][-1]))            # random: all-or-nothing is optimal (constant mean)
    return dict(B_dt=i_dt, net_dt=float(cur["dt"][i_dt]), B_oracle=i_or, net_oracle=float(cur["oracle"][i_or]),
                net_random=best_rnd, voi=float(cur["dt"][i_dt]) - best_rnd,
                vopi=float(cur["oracle"][i_or]) - best_rnd)


def fleet_service_inputs(Am, fleet, w, beta_med, svc_eff, se_beta, rng):
    """True and twin-estimated acceleration factors before/after service for every fleet unit."""
    beta_par = fleet["beta_true"] - fleet["dbe"] - fleet["dbe_a"]
    e_true = np.maximum(beta_par + fleet["dbe"] - beta_med, 0.0)
    A0 = pipeline.emulate(Am, fleet, "base") @ w
    A_na = pipeline.emulate(Am, fleet, "base", -fleet["dbe_a"]) @ w
    A_s = pipeline.emulate(Am, fleet, "base", -(fleet["dbe_a"] + svc_eff * e_true)) @ w
    # twin estimates: beta with sampling error; anomalies flagged by the drift monitor with estimated size
    eps = rng.normal(0.0, se_beta, len(e_true))
    e_hat = np.maximum(beta_par + fleet["dbe"] + eps - beta_med, 0.0)
    da_hat = np.where(fleet["anom"], np.maximum(fleet["dbe_a"] + rng.normal(0.0, se_beta, len(e_true)), 0.0), 0.0)
    f_hat = dict(fleet)
    f_hat["dbe"] = fleet["dbe"] + eps
    f_hat["dbe_a"] = da_hat
    A0h = pipeline.emulate(Am, f_hat, "base") @ w
    A_nah = pipeline.emulate(Am, f_hat, "base", -da_hat) @ w
    A_sh = pipeline.emulate(Am, f_hat, "base", -(da_hat + svc_eff * e_hat)) @ w
    return dict(true=(A0, A_na, A_s), est=(A0h, A_nah, A_sh), anom_hat=da_hat > 0)
