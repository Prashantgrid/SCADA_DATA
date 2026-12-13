"""Tests of the loss layer: FFT mean, discrete CVaR, Proposition 1, and the shock quadrature."""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sparc.params import Params, PERIOD_YEARS, v6_params           # noqa: E402
from sparc.loss import (make_grid, make_severity, make_shock, section_cf, log_coeffs, mix_over_shock,   # noqa: E402
                        aggregate_direct, risk_from_pmf, analytic_el, cvar_discrete, premium, Grid)
from sparc.hazards import (base_rate, reference_rates, condition_rates, tier_weights,   # noqa: E402
                           tier_weights_from_int)

P = v6_params()
SEV = make_severity(P)
SHOCK = make_shock(P)
N_UNITS = P.loss.units_per_section
RNG = np.random.default_rng(7)
S = P.plant.n_sections


def _rates_from_h(h, tier=None):
    """p_f, p_u, w for given cause rates (4, S) per year, after the cap."""
    Stot = h.sum(axis=0)
    cap = P.hazard.rate_cap
    h = h * np.where(Stot > cap, cap / Stot, 1.0)[None]
    Stot = h.sum(axis=0)
    p_f = 1 - np.exp(-PERIOD_YEARS * Stot)
    p_u = 1 - (1 - p_f) ** (1 / N_UNITS)
    return p_u, h / Stot[None]


def _dist(p_u, w, tw, shock=SHOCK):
    cf = section_cf(w, tw, SEV)
    return mix_over_shock(log_coeffs(p_u, cf, N_UNITS, shock.z.max()), shock, SEV.grid.n)


# ----------------------------------------------------------------------------------- FFT mean = analytic EL
@pytest.mark.parametrize("age", [0.0, 3.0, 7.5])
def test_fft_mean_equals_analytic_expected_loss(age):
    rates = reference_rates(np.full(S, age), 0.3, 0.06, 36.0, 1000.0, P)
    pmf = _dist(rates.p_u, rates.w, rates.tier_w)
    el_fft = float(np.sum(SEV.grid.x * pmf))
    el_an = analytic_el(rates.p_u, rates.w, rates.tier_w, SEV, N_UNITS, SHOCK.mean)
    assert abs(pmf.sum() - 1) < 1e-12
    assert el_fft == pytest.approx(el_an, rel=1e-9)


def test_fft_mean_with_heterogeneous_sections_and_tiers():
    h = base_rate(np.full(S, 2.0), P.hazard) * RNG.uniform(0.3, 6.0, size=(4, S))
    tw = tier_weights(RNG.uniform(0, 3, size=S))          # fractional scores: mixed tiers
    p_u, w = _rates_from_h(h)
    pmf = _dist(p_u, w, tw)
    el_an = analytic_el(p_u, w, tw, SEV, N_UNITS, SHOCK.mean)
    assert float(np.sum(SEV.grid.x * pmf)) == pytest.approx(el_an, rel=1e-9)


def test_severity_discretisation_preserves_means():
    num = (SEV.pmf * SEV.grid.x).sum(axis=-1)
    np.testing.assert_allclose(num, SEV.mean, rtol=1e-10)
    np.testing.assert_allclose(SEV.pmf.sum(axis=-1), 1.0, atol=1e-12)


def test_series_equals_direct_product():
    rates = reference_rates(np.full(S, 0.0), 0.03, 0.03, 30.0, 1000.0, P, kappa=3.0)
    cf = section_cf(rates.w, rates.tier_w, SEV)
    sh = make_shock(P, 60)
    a = mix_over_shock(log_coeffs(rates.p_u, cf, N_UNITS, sh.z.max()), sh, SEV.grid.n)
    b = aggregate_direct(rates.p_u, cf, N_UNITS, sh, SEV.grid.n)
    assert np.max(np.abs(a - b)) < 1e-13


# ----------------------------------------------------------------------------------- CVaR formula
def test_cvar_continuous_limit_uniform():
    """Uniform on {0..999}: VaR_0.995 = 994, CVaR = mean of the top 0.5 % = (995+...+999)/5 = 997 with the
    mass-at-VaR correction; here F(VaR) = 0.995 exactly, so the correction vanishes."""
    x = np.arange(1000.0)
    pmf = np.full(1000, 1e-3)
    var, cvar = cvar_discrete(x, pmf, 0.995)
    assert var == 994.0
    assert cvar == pytest.approx(np.mean(x[995:]), rel=1e-12)


def test_cvar_mass_at_var_correction():
    """Two-point loss: 0 w.p. 0.99, 100 w.p. 0.01. VaR_0.995 = 100 and CVaR = 100 (an atom at the quantile).
    Three-point: 0 (0.99), 50 (0.007), 200 (0.003): VaR = 50; CVaR = (200*0.003 + 50*(0.997-0.995))/0.005 = 140."""
    var, cvar = cvar_discrete(np.array([0.0, 100.0]), np.array([0.99, 0.01]), 0.995)
    assert var == 100.0 and cvar == pytest.approx(100.0)
    var, cvar = cvar_discrete(np.array([0.0, 50.0, 200.0]), np.array([0.99, 0.007, 0.003]), 0.995)
    assert var == 50.0
    assert cvar == pytest.approx(140.0)


def test_cvar_equals_integral_of_var():
    """CVaR_a = (1-a)^-1 int_a^1 VaR_u du (Acerbi-Tasche) on a geometric pmf."""
    x = np.arange(400.0)
    pmf = 0.05 * 0.95 ** x
    pmf /= pmf.sum()
    a = 0.995
    _, cvar = cvar_discrete(x, pmf, a)
    us = np.linspace(a, 1, 200001)[:-1] + (1 - a) / 400000
    F = np.cumsum(pmf)
    vars_ = x[np.searchsorted(F, us)]
    assert cvar == pytest.approx(vars_.mean(), rel=2e-4)


def test_premium_formula():
    lp = P.loss
    assert premium(10.0, 100.0, lp) == pytest.approx(1.12 * 10 + 0.30 * 90)


# ----------------------------------------------------------------------------------- Proposition 1
def _ordered_pair(k):
    h = base_rate(np.full(S, 4.0), P.hazard) * RNG.uniform(0.5, 2.0, size=(4, S))
    tw = tier_weights(RNG.uniform(0, 3, size=S))
    pB, w = _rates_from_h(h)
    pA, wA = _rates_from_h(h * k[None, :])
    np.testing.assert_allclose(wA, w, atol=1e-12)           # common factor leaves the weights unchanged
    return _dist(pA, w, tw), _dist(pB, w, tw), pA, pB, w, tw


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_proposition1_stochastic_ordering(seed):
    rng = np.random.default_rng(seed)
    k = rng.uniform(1.0, 3.0, size=S)
    fA, fB, *_ = _ordered_pair(k)
    FA, FB = np.cumsum(fA), np.cumsum(fB)
    assert np.all(FA <= FB + 1e-12), "plant loss under A must be stochastically larger"
    rA, rB = risk_from_pmf(fA, SEV.grid, P), risk_from_pmf(fB, SEV.grid, P)
    assert rA.EL >= rB.EL and rA.VaR >= rB.VaR and rA.CVaR >= rB.CVaR
    assert P.loss.lam <= 1 + P.loss.expense and rA.premium >= rB.premium


def test_proposition1_reverse_and_cap():
    k = np.full(S, 0.5)
    fA, fB, *_ = _ordered_pair(k)
    assert np.all(np.cumsum(fA) >= np.cumsum(fB) - 1e-12)
    # the cap keeps the order of the total rates and the weights
    h = np.full((4, S), 0.2)
    pu1, w1 = _rates_from_h(h)
    pu2, w2 = _rates_from_h(3 * h)
    assert np.all(pu2 >= pu1) and np.allclose(w1, w2)


def test_proposition1_one_year_loss():
    k = RNG.uniform(1.0, 2.0, size=S)
    tier = tier_weights_from_int(np.zeros(S, dtype=int))
    Cs = {}
    for lab, kk in (("A", k), ("B", np.ones(S))):
        coeffs = []
        for age in (5.0, 5.5):
            h = base_rate(np.full(S, age), P.hazard) * kk[None, :]
            p_u, w = _rates_from_h(h, tier)
            coeffs.append(log_coeffs(p_u, section_cf(w, tier, SEV), N_UNITS, SHOCK.z.max()))
        K = max(len(c) for c in coeffs)
        C = np.zeros((K, coeffs[0].shape[1]), dtype=complex)
        for c in coeffs:
            C[:len(c)] += c
        Cs[lab] = mix_over_shock(C, SHOCK, SEV.grid.n)
    assert np.all(np.cumsum(Cs["A"]) <= np.cumsum(Cs["B"]) + 1e-12)


def test_proposition1_small_term_bound():
    """Cause-specific factors: expected loss under A is at least min_i rho_i times that under B."""
    tier = tier_weights_from_int(np.zeros(S, dtype=int))
    hB = base_rate(np.full(S, 6.0), P.hazard)
    hA = hB * np.array([1.0, 1.6, 1.0, 1.0])[:, None]       # only the PCS rate rises
    puA, wA = _rates_from_h(hA, tier)
    puB, wB = _rates_from_h(hB, tier)
    rho = np.exp(-PERIOD_YEARS * (hA.sum(0) - hB.sum(0)) / N_UNITS)
    # per cause: p_u w_c under A >= rho * p_u w_c under B
    assert np.all(puA[None] * wA >= rho[None] * puB[None] * wB - 1e-15)
    elA = analytic_el(puA, wA, tier, SEV, N_UNITS, SHOCK.mean)
    elB = analytic_el(puB, wB, tier, SEV, N_UNITS, SHOCK.mean)
    assert elA >= rho.min() * elB


# ----------------------------------------------------------------------------------- shock quadrature
def test_shock_mean_and_quadrature_convergence():
    assert SHOCK.mean == pytest.approx(0.99 + 0.01 * 1.75, rel=1e-12)
    rates = reference_rates(np.full(S, 7.5), 0.5, 0.05, 34.0, 1000.0, P)
    r1000 = risk_from_pmf(_dist(rates.p_u, rates.w, rates.tier_w, SHOCK), SEV.grid, P)
    gh = make_shock(P, 64, method="gauss")
    r_gh = risk_from_pmf(_dist(rates.p_u, rates.w, rates.tier_w, gh), SEV.grid, P)
    assert r1000.EL == pytest.approx(r_gh.EL, rel=1e-6)
    assert r1000.CVaR == pytest.approx(r_gh.CVaR, rel=2e-3)


def test_grid_step_about_3_6_keur():
    assert make_grid(P).h == pytest.approx(3.6, abs=0.1)


# ----------------------------------------------------------------------------------- expected-tier mixture
def test_tier_weights():
    np.testing.assert_allclose(tier_weights(np.array([0.0, 1.25, 2.5, 3.0, 2.999])),
                               [[1, 0, 0, 0], [0, 0.75, 0.25, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1], [0, 0, 0.001, 0.999]],
                               atol=1e-12)


def test_section_cf_is_tier_mixture():
    w = np.full((4, 1), 0.25)
    tw = tier_weights(np.array([1.3]))
    cf = section_cf(w, tw, SEV)[0]
    expect = sum(0.25 * (0.7 * SEV.cf[c, 1] + 0.3 * SEV.cf[c, 2]) for c in range(4))
    np.testing.assert_allclose(cf, expect, atol=1e-14)


# ----------------------------------------------------------------------------------- Proposition 1, ordered sizes
def test_claim_size_grows_with_tier():
    """For every cause, the discretized claim-size distribution of a higher tier is stochastically larger."""
    F = np.cumsum(SEV.pmf, axis=-1)
    for c in range(F.shape[0]):
        for r in range(F.shape[1] - 1):
            assert np.all(F[c, r + 1] <= F[c, r] + 1e-12), f"cause {c}, tier {r + 1} vs {r}"


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_proposition1_with_ordered_claim_sizes(seed):
    """Higher rates by a common factor per section AND a higher tier score give a larger plant loss."""
    rng = np.random.default_rng(seed)
    h = base_rate(np.full(S, 4.0), P.hazard) * rng.uniform(0.5, 2.0, size=(4, S))
    zeta_B = rng.uniform(0, 2.5, size=S)
    zeta_A = np.minimum(zeta_B + rng.uniform(0, 1.0, size=S), 3.0)
    k = rng.uniform(1.0, 3.0, size=S)
    pB, w = _rates_from_h(h)
    pA, _ = _rates_from_h(h * k[None, :])
    fA = _dist(pA, w, tier_weights(zeta_A))
    fB = _dist(pB, w, tier_weights(zeta_B))
    assert np.all(np.cumsum(fA) <= np.cumsum(fB) + 1e-12)
    rA, rB = risk_from_pmf(fA, SEV.grid, P), risk_from_pmf(fB, SEV.grid, P)
    assert rA.EL >= rB.EL and rA.CVaR >= rB.CVaR and rA.premium >= rB.premium
