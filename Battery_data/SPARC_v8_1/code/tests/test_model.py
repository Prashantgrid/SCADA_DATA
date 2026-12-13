"""Model-level tests: parameters against Appendix A, hand-computed rates and expected loss, timing,
the one-year loss under a common shock, a Monte Carlo cross-check of the loss layer, and golden values of
Table III.  Takes about 15 s (four physics runs are shared through a module fixture)."""
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sparc.params import Params, PERIOD_YEARS, N_PERIODS, HOURS_PER_PERIOD, v6_params  # noqa: E402
from sparc.physics import Inputs, simulate                                     # noqa: E402
from sparc.inputs import weather_year                                         # noqa: E402
from sparc.experiments import SCENARIOS, make_engine                          # noqa: E402
from sparc.hazards import condition_rates                                     # noqa: E402
from sparc.loss import section_cf, log_coeffs, mix_over_shock, risk_from_pmf  # noqa: E402
from _golden import table3_values, GOLDEN_PATH                                # noqa: E402

P = v6_params()
Y8 = N_PERIODS - 1


@pytest.fixture(scope="module")
def world():
    inputs = Inputs(P)
    eng = make_engine(P, inputs)
    phys = {d: simulate(SCENARIOS[d], P, inputs) for d in ("FCR", "Arbitrage", "Combined")}
    return inputs, eng, phys


# ------------------------------------------------------------------------------------- Appendix A tables
def test_params_match_appendix_A():
    hz, lp, ap, pl, ev, th = P.hazard, P.loss, P.aging, P.plant, P.events, P.thermal
    # failure-rate table and condition elasticities
    assert hz.alpha == (0.0040, 0.0060, 0.0120, 0.0080)
    assert hz.beta == (0.010, 0.012, 0.030, 0.020)
    assert hz.theta == (1.5, 1.5, 1.2, 1.5)
    assert hz.delta == (0.0009, 0.0017, 0.0, 0.0)
    assert hz.g_abs == (1.30, 2.40) and hz.g_rel == (0.90, 1.20)
    assert hz.cond_clip == (0.30, 8.0) and hz.rate_cap == 0.45
    assert (hz.g_coef, hz.g_clip, hz.hum_coef, hz.hum_norm_h, hz.hum_cap) == (0.8, (0.5, 3.5), 0.15, 720.0, 2.0)
    assert (hz.heat_coef, hz.heat_norm_h, hz.heat_cap, hz.rh_threshold, hz.heat_threshold_C) == (0.12, 240.0, 3.0, 90.0, 35.0)
    assert hz.kappa == {"FCR": 0.825, "Arbitrage": 1.10, "Combined": 1.65}
    # claim size
    assert lp.units_per_section == 4
    assert lp.beta_a == (2.0, 1.8, 1.3, 1.6) and lp.beta_b == (5.5, 6.5, 11.0, 8.0)
    assert lp.p_tot0 == (0.080, 0.030, 0.005, 0.020)
    assert lp.tier_tot_mult == (1.0, 1.6, 2.6, 4.0) and lp.p_tot_cap == 0.6
    assert lp.tier_out_mult == (1.0, 1.25, 1.7, 2.4)
    assert (lp.outage_mean_h, lp.outage_sd_h, lp.revenue_eur_mwh) == (72.0, 48.0, 150.0)
    assert (lp.pcs_contingency, lp.ctrl_value_mult, lp.bos_value_mult) == (1.25, 0.35, 0.45)
    assert lp.zeta_h == (1.55, 0.15, 0.62, 1.4) and lp.zeta_T == (1.45, 38.0, 14.0, 1.6) and lp.zeta_max == 3.0
    # shock, grid, pricing
    assert (lp.shock_sigma, lp.shock_stress_p, lp.shock_stress_mult, lp.shock_nodes) == (0.12, 0.01, 1.75, 1000)
    assert lp.fft_n == 8192
    assert (lp.alpha_cvar, lp.expense, lp.lam) == (0.995, 0.12, 0.30)
    assert P.seed == 42
    # plant
    assert (pl.n_sections, pl.p_rated_mw, pl.e_rated_mwh, pl.site_value_eur) == (50, 1.0, 1.08, 19.5e6)
    assert P.unit_value_keur == pytest.approx(97.5) and P.unit_power_mw == pytest.approx(0.25)
    # battery and PCS constants
    assert (ap.k_cal, ap.E_cal, ap.k_cyc, ap.E_cyc, ap.E_LT) == (3.694e-4, 27.63e3, 2.80e-3, 32.699e3, 55.546e3)
    assert (ap.knee_a, ap.knee_q, ap.knee_exp, ap.knee_r) == (0.65, 0.20, 1.6, 0.45)
    assert (ap.hbat_wq, ap.hbat_wr, ap.hbat_qn, ap.hbat_rn, ap.h_clip) == (0.68, 0.32, 0.20, 0.65, 0.995)
    assert (ap.d0, ap.nu, ap.eta, ap.b, ap.Tj_ref_C, ap.Tj_offset, ap.Tj_slope, ap.hpcs_scale) == \
        (2.0e-5, 2.1, 0.55, 1.20, 105.0, 55.0, 40.0, 0.28)
    # events and thermal
    assert ev.corrective_threshold == 0.45 and (ev.pm_start_y, ev.pm_end_y) == (2.5, 3.5)
    assert (ev.service_start_y, ev.q_pu, ev.trend_K, ev.heatwave_K, ev.heatwave_weeks) == (4.0, 0.9, 2.0, 8.0, 5.0)
    assert len(ev.defect_sections) == 8
    assert th.cooling["standard"][1:3] == (0.030, 0.45)


# ------------------------------------------------------------------------------------- hand computations
def _hand_severity_means_tier0():
    V = np.array([97.5, 1.25 * 0.20 * 97.5, 0.35 * 97.5, 0.45 * 97.5])
    a = np.array([2.0, 1.8, 1.3, 1.6])
    b = np.array([5.5, 6.5, 11.0, 8.0])
    pt = np.array([0.080, 0.030, 0.005, 0.020])
    return (pt + (1 - pt) * a / (a + b)) * V + 72.0 * 0.25 * 150.0 / 1e3


def test_age_model_expected_loss_first_period_by_hand(world):
    """Age model, period 1 (age 0): rates alpha + beta, site humidity factor on controls, tier 0."""
    inputs, eng, _ = world
    _, RH = weather_year(P.seed)
    T_hum = float(np.sum(RH[:HOURS_PER_PERIOD] > 90.0))
    h = np.array([0.0040 + 0.010, 0.0060 + 0.012, (0.0120 + 0.030) * (1 + 0.15 * min(T_hum / 720.0, 2.0)), 0.0080 + 0.020])
    S = h.sum()
    p_f = 1 - np.exp(-0.5 * S)
    p_u = 1 - (1 - p_f) ** 0.25
    EZ = 0.99 * 1.0 + 0.01 * 1.75
    el_hand = EZ * 50 * 4 * p_u * np.sum(h / S * _hand_severity_means_tier0())
    r0 = eng.ref_rates(0)
    assert np.all(r0.zeta == 0.0)                     # new plant: tier 0 everywhere
    el_code = eng.summarize(r0)["EL"]                 # from the FFT distribution
    assert el_code == pytest.approx(el_hand, rel=1e-8)
    assert 25.0 < el_hand < 40.0


def test_fcr_failure_probability_year8_by_hand(world):
    _, eng, phys = world
    f, ref = phys["FCR"], eng.ref
    k = Y8
    Hb, Hp = f.H_bat[k], f.H_pcs[k]
    Hrb, Hrp = ref.H_bat[k].mean(), ref.H_pcs[k].mean()
    a = 0.5 * k
    al, be, th, de = map(np.array, ([0.004, 0.006, 0.012, 0.008], [0.010, 0.012, 0.030, 0.020],
                                    [1.5, 1.5, 1.2, 1.5], [0.0009, 0.0017, 0, 0]))
    h0 = al + be * np.exp(-a / th) + de * a
    mb = np.clip(np.exp(1.30 * (Hb - Hrb) + 0.90 * (Hb - Hb.mean())), 0.3, 8.0)
    mp = np.clip(np.exp(2.40 * (Hp - Hrp) + 1.20 * (Hp - Hp.mean())), 0.3, 8.0)
    g = np.clip(np.exp(0.8 * (np.maximum(Hb, Hp) - max(Hrb, Hrp))), 0.5, 3.5)
    hum = 1 + 0.15 * min(f.T_hum[k] / 720.0, 2.0)
    heat = 1 + 0.12 * np.minimum(f.T_heat[k] / 240.0, 3.0)
    S = h0[0] * mb + h0[1] * mp + h0[2] * hum * g + h0[3] * heat * np.sqrt(g)
    S = np.minimum(S, 0.45)
    pf_hand = np.mean(1 - np.exp(-0.5 * S))
    pf_code = eng.cond_rates(f, k).p_f.mean()
    assert pf_code == pytest.approx(pf_hand, rel=1e-12)
    assert np.all(mb < 1.0)                            # FCR ages more slowly than the neutral reference


def test_rate_cap_binds_and_keeps_weights():
    S = 5
    m = np.full((4, S), 50.0)
    r = condition_rates(np.full(S, 1.0), np.full(S, 0.5), np.full(S, 0.2), 0.3, 0.1, 800.0, np.zeros(S),
                        np.full(S, 30.0), m, P)
    np.testing.assert_allclose(r.h.sum(axis=0), 0.45, rtol=1e-12)
    r1 = condition_rates(np.full(S, 1.0), np.full(S, 0.5), np.full(S, 0.2), 0.3, 0.1, 800.0, np.zeros(S),
                         np.full(S, 30.0), np.ones((4, S)), P)
    np.testing.assert_allclose(r.w, r1.w, rtol=1e-12)


# ------------------------------------------------------------------------------------- timing
def test_condition_index0_is_age0_state(world):
    _, eng, phys = world
    for d, ph in phys.items():
        np.testing.assert_allclose(ph.H_bat[0], phys["FCR"].H_bat[0])      # identical before any operation
        assert ph.H_bat[0].mean() == pytest.approx(0.026, abs=0.002)
        assert ph.H_pcs[0].mean() == pytest.approx(0.030, abs=0.001)
    assert phys["Combined"].H_bat[1].mean() > phys["FCR"].H_bat[1].mean() + 0.02   # duties differ after period 1


def test_period_k_is_priced_with_the_state_at_its_start(world):
    _, eng, phys = world
    ph = phys["Combined"]
    k = 9
    mod = replace(ph, H_bat=ph.H_bat.copy(), H_pcs=ph.H_pcs.copy())
    mod.H_bat[k + 1] = 0.99
    mod.H_pcs[k + 1] = 0.99
    a, b = eng.cond_rates(ph, k), eng.cond_rates(mod, k)
    np.testing.assert_allclose(a.h, b.h)
    mod2 = replace(ph, H_bat=ph.H_bat.copy())
    mod2.H_bat[k] = mod2.H_bat[k] + 0.1
    assert eng.cond_rates(mod2, k).h[0].mean() > a.h[0].mean()
    # the age of period k is 0.5 k (start of the period)
    hb, hp_, tmr = eng.href(k)
    assert eng.ref_rates(k).h[0, 0] == pytest.approx(0.004 + 0.010 * np.exp(-0.5 * k / 1.5) + 0.0009 * 0.5 * k)


# ------------------------------------------------------------------------------------- one-year loss
def test_one_year_variance_exceeds_sum_of_half_years(world):
    _, eng, _ = world
    per = eng.run_ref(keep_C=True)
    oy = eng.one_year(per)
    for y, r in enumerate(oy):
        v1, v2 = per[2 * y]["var"], per[2 * y + 1]["var"]
        assert r["EL"] == pytest.approx(per[2 * y]["EL"] + per[2 * y + 1]["EL"], rel=1e-9)
        assert r["var"] > (v1 + v2) * 1.001          # common annual shock: positive covariance


# ------------------------------------------------------------------------------------- Monte Carlo check
def test_monte_carlo_cross_check_of_loss_layer(world):
    """Draw claims directly from the paper's distributions (independent of the FFT code path) and compare
    EL and CVaR 99.5 % with the FFT result for one heterogeneous period."""
    _, eng, _ = world
    rng = np.random.default_rng(123)
    S = 50
    Hb = np.clip(0.85 + 0.08 * rng.standard_normal(S), 0, 0.995)
    Hp = np.clip(0.10 + 0.03 * rng.standard_normal(S), 0, 0.995)
    Tmax = 34 + 8 * rng.uniform(size=S)
    m = np.ones((4, S))
    m[0, 20:28] = 2.5
    rates = condition_rates(np.full(S, 7.5), Hb, Hp, 0.55, 0.06, 1050.0, rng.uniform(0, 300, S), Tmax, m, P)
    r = eng.summarize(rates)
    # Monte Carlo written from the paper only
    V = np.array([97.5, 1.25 * 0.20 * 97.5, 0.35 * 97.5, 0.45 * 97.5])
    s2 = np.log(1 + (48 / 72) ** 2)
    mu0, sig = np.log(72) - s2 / 2, np.sqrt(s2)
    mult_tot, mult_out = np.array([1, 1.6, 2.6, 4.0]), np.array([1, 1.25, 1.7, 2.4])
    p_tot0, ba, bb = np.array([0.08, 0.03, 0.005, 0.02]), np.array([2.0, 1.8, 1.3, 1.6]), np.array([5.5, 6.5, 11.0, 8.0])
    zeta = rates.zeta
    fl = np.minimum(np.floor(zeta), 3).astype(int)
    fr = np.where(fl >= 3, 0.0, zeta - fl)
    N, chunk = 1_000_000, 250_000
    losses = np.empty(N)
    for c0 in range(0, N, chunk):
        n = min(chunk, N - c0)
        z = np.exp(-0.12 ** 2 / 2 + 0.12 * rng.standard_normal(n)) * np.where(rng.uniform(size=n) < 0.01, 1.75, 1.0)
        k = rng.binomial(4, np.minimum(z[:, None] * rates.p_u[None, :], 1.0))
        rows, cols = np.nonzero(k)
        reps = k[rows, cols]
        sim, sec = np.repeat(rows, reps), np.repeat(cols, reps)
        tot = len(sec)
        cause = np.minimum((rng.uniform(size=tot)[None, :] > np.cumsum(rates.w[:, sec], axis=0)).sum(axis=0), 3)
        tier = np.minimum(fl[sec] + (rng.uniform(size=tot) < fr[sec]), 3)
        ptot = np.minimum(p_tot0[cause] * mult_tot[tier], 0.6)
        D = np.where(rng.uniform(size=tot) < ptot, 1.0, rng.beta(ba[cause], bb[cause]))
        X = D * V[cause] + np.exp(mu0 + sig * rng.standard_normal(tot)) * mult_out[tier] * 0.25 * 150 / 1e3
        losses[c0:c0 + n] = np.bincount(sim, weights=X, minlength=n)
    el_mc, se_el = losses.mean(), losses.std() / np.sqrt(N)
    nt = int(round(0.005 * N))
    cvar_mc = np.sort(losses)[-nt:].mean()
    bs = [np.sort(b)[-int(round(0.005 * len(b))):].mean() for b in np.array_split(losses, 20)]
    se_cvar = np.std(bs) / np.sqrt(20)
    assert abs(r["EL"] - el_mc) < 4 * se_el
    assert abs(r["R"] - cvar_mc) < 4 * se_cvar + 1.0       # + grid bias of about 0.3 kEUR


# ------------------------------------------------------------------------------------- golden Table III
def test_golden_table3(world):
    _, eng, phys = world
    vals = table3_values(eng, phys)
    gold = json.load(open(GOLDEN_PATH))
    for d, row in gold.items():
        for key, g in row.items():
            assert vals[d][key] == pytest.approx(g, rel=1e-6, abs=1e-9), (d, key)


# ------------------------------------------------------------------------------------- deductible
def test_deductible_zero_reproduces_table3_and_el_decreases(world):
    from sparc.experiments import deductible_engine
    from sparc.loss import make_severity, apply_deductible
    _, eng, phys = world
    assert apply_deductible(eng.sev, 0.0) is eng.sev
    vals = table3_values(deductible_engine(eng, 0.0), phys)
    gold = json.load(open(GOLDEN_PATH))
    assert vals == gold                                     # exactly the golden Table III
    rates = eng.cond_rates(phys["Combined"], Y8)
    els, Rs = [], []
    for d in (0.0, 10.0, 25.0, 50.0):
        e = deductible_engine(eng, d)
        s = e.summarize(rates)
        assert s["EL"] == pytest.approx(s["EL_analytic"], rel=1e-9)   # FFT mean = mean of max(X - d, 0)
        els.append(s["EL"])
        Rs.append(s["R"])
    assert all(a > b for a, b in zip(els, els[1:]))
    assert all(a > b for a, b in zip(Rs, Rs[1:]))
    # the deductible set through the parameters gives the same claim-size distribution
    p25 = replace(P, loss=replace(P.loss, deductible_keur=25.0))
    np.testing.assert_allclose(make_severity(p25).pmf, apply_deductible(eng.sev, 25.0).pmf, atol=1e-15)


def test_effective_age_class_model(world):
    _, eng, _ = world
    k = Y8
    for kap in (0.825, 1.65):
        r = eng.ref_rates(k, kappa=kap, effective_age=True)
        a = 0.5 * k
        assert r.h[0, 0] == pytest.approx(0.004 + 0.010 * np.exp(-kap * a / 1.5) + 0.0009 * kap * a)
        assert r.h[3, 0] == pytest.approx(kap * (0.008 + 0.020 * np.exp(-a / 1.5)))


def test_section_level_pcs_claims(world):
    from sparc.experiments import section_pcs_severity, section_pcs_summary
    _, eng, phys = world
    ss = section_pcs_severity(eng, 0.0)
    np.testing.assert_allclose(ss.mean[1], 4 * eng.sev.mean[1], rtol=1e-12)     # whole-section PCS claim
    rates = eng.cond_rates(phys["Combined"], Y8)
    s = section_pcs_summary(eng, rates, eng.sev, ss)
    assert s["EL"] == pytest.approx(s["EL_analytic"], rel=1e-9)
    unit_claims = eng.summarize(rates)["claims_per_period"]
    assert s["paying_claims_per_period"] == pytest.approx(unit_claims, rel=2e-3)


def test_gap_on_condition_model_base(world):
    from sparc.report import vs_cond
    _, eng, phys = world
    Ra = eng.summarize(eng.ref_rates(Y8))["R"]
    for d in ("FCR", "Combined"):
        Rc = eng.summarize(eng.cond_rates(phys[d], Y8))["R"]
        assert vs_cond(100 * (Rc / Ra - 1)) == pytest.approx(100 * (Rc - Ra) / Rc, rel=1e-12)
