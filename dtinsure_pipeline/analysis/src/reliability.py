"""Failure intensity on a physical (virtual-age) scale and recurrent-event simulation with repair.

Intensity of unit k at calendar age t (years), with v_k its virtual age (equivalent years at reference stress):
    lambda_k(t) = lam_r + (1 - psi) h_w(t) + psi * A_k(t) h_w(v_k(t)),     dv_k/dt = A_k(t),
where h_w is a Weibull wear-out intensity (shape kappa, scale eta), lam_r a stress-independent random-failure
rate and psi the thermally driven share of wear-out. A_k = 1 reproduces the reference unit exactly, so the
thermal term is an accelerated-failure-time (virtual-age) model rather than a proportional-hazards index.

Calibration converts the class average lam_bar to lam_ref = lam_bar/class_to_ref.
For the reference unit over ages 0..H under minimal repair, with wear-out share rho_w:
    lam_r = (1 - rho_w) lam_ref,   H_w(H) = (H/eta)^kappa = rho_w lam_ref H.

Repair (Brown-Proschan): each failure is a replacement (perfect repair, renewal of calendar and virtual age)
with probability p_rep and a minimal repair otherwise; events are simulated as a discrete-time Bernoulli
process on a monthly grid (at most one event per unit-month; probability of two ~1e-4 at these rates).
"""
import numpy as np


def calibrate(lam_bar, rho_w, kappa, H=10.0):
    """Convert the average-unit class rate to the fixed reference-unit calibration."""
    import config as _C
    lam_bar = lam_bar / _C.RELIAB["class_to_ref"][0]
    lam_r = (1.0 - rho_w) * lam_bar
    eta = H / (rho_w * lam_bar * H) ** (1.0 / kappa)
    return lam_r, eta


def Hw(t, eta, kappa):
    return (np.maximum(t, 0.0) / eta) ** kappa


def expected_events(t0, t1, A, psi, lam_r, eta, kappa, A_past=None):
    """Expected failures in [t0, t1] under minimal repair; stress A from t0 on, A_past (default A) before."""
    Ap = A if A_past is None else A_past
    v0 = Ap * t0
    v1 = v0 + A * (t1 - t0)
    return lam_r * (t1 - t0) + (1 - psi) * (Hw(t1, eta, kappa) - Hw(t0, eta, kappa)) \
        + psi * (Hw(v1, eta, kappa) - Hw(v0, eta, kappa))


def simulate_bp(A, t0, years, psi, lam_r, eta, kappa, p_rep, n_sims, rng, year_mult=None, A_year=None,
                steps_per_year=12):
    """Brown-Proschan recurrent failures for units with acceleration A (n_units,).

    year_mult: (n_sims, years) common multiplier on the intensity (systemic frailty / serial-defect regime).
    A_year: optional (n_sims, years, n_units) acceleration per simulated year (e.g. ambient anomalies).
    Returns event counts (n_sims, years, n_units) and replacement counts (same shape).
    """
    n = len(A)
    dt = 1.0 / steps_per_year
    age = np.full((n_sims, n), float(t0))
    vage = np.broadcast_to(A * t0, (n_sims, n)).astype(float).copy()
    N = np.zeros((n_sims, years, n), np.int32)
    R = np.zeros((n_sims, years, n), np.int32)
    for y in range(years):
        Ay = A[None, :] if A_year is None else A_year[:, y, :]
        m = 1.0 if year_mult is None else year_mult[:, y][:, None]
        for _ in range(steps_per_year):
            v1 = vage + Ay * dt
            a1 = age + dt
            dL = lam_r * dt + (1 - psi) * (Hw(a1, eta, kappa) - Hw(age, eta, kappa)) \
                + psi * (Hw(v1, eta, kappa) - Hw(vage, eta, kappa))
            ev = rng.random((n_sims, n)) < 1.0 - np.exp(-m * dL)
            rep = ev & (rng.random((n_sims, n)) < p_rep)
            N[:, y, :] += ev
            R[:, y, :] += rep
            age = np.where(rep, 0.0, a1)
            vage = np.where(rep, 0.0, v1)
    return N, R


def events_path(A, A_past, a_path, r_path, psi, lam_r, eta, kappa, t0, a_past=1.0):
    """Expected events in policy years y = 0..Y-1 (ages t0+y .. t0+y+1) under minimal repair when the stress
    acceleration is multiplied by a_path[y] (e.g. climate) and the stress-independent rate by r_path[y].
    A: acceleration from inception on; A_past (with multiplier a_past) before inception. Returns (Y, n_units)."""
    a_path, r_path = np.atleast_2d(a_path), np.atleast_2d(r_path)
    v = A_past * a_past * t0
    out = []
    for y in range(a_path.shape[0]):
        a0, a1 = t0 + y, t0 + y + 1
        v1 = v + A * a_path[y]
        out.append(lam_r * r_path[y] + (1 - psi) * (Hw(a1, eta, kappa) - Hw(a0, eta, kappa))
                   + psi * (Hw(v1, eta, kappa) - Hw(v, eta, kappa)))
        v = v1
    return np.array(out)
