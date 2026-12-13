"""Tests of the v8 model: input derivation, fitted tariffs, history tariff, converter laws, ex-ante pricing,
threshold ordering."""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sparc.experiments import FLEET_DUTIES, make_fleet_engine          # noqa: E402
from sparc.params import Params, N_PERIODS                              # noqa: E402
from sparc.physics import Inputs                                        # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P = Params()


@pytest.fixture(scope="module")
def fleet_world():
    inputs = Inputs(P)
    eng, fleet = make_fleet_engine(P, inputs)
    return inputs, eng, fleet


def test_derived_inputs_reproduce():
    """prepare_inputs.py rebuilds the committed derived files from the raw data (skipped without the ZIP)."""
    zp = ROOT / "data" / "M5BAT_04-2023_RAW.zip"
    if not zp.exists():
        pytest.skip("M5BAT archive not present")
    sys.path.insert(0, str(ROOT / "code"))
    import prepare_inputs
    d15, lib, meta = prepare_inputs.derive(write=False)
    import pandas as pd
    ref = pd.read_csv(ROOT / "data" / "derived" / "dispatch15.csv")
    assert np.max(np.abs(ref.to_numpy() - d15.to_numpy())) < 1e-8
    assert np.array_equal(np.load(ROOT / "data" / "derived" / "fcr_residual_lib.npy"), lib)
    assert abs(meta["fcr_scale"] - 1.7887502298636857) < 1e-12


def test_v7_parameters_are_literature_values():
    ap = P.aging
    assert ap.k_cal == 3.694e-4 and ap.E_cal == 20.592e3 and ap.E_cyc == 32.699e3
    assert abs(ap.k_cyc - 1.456e-4 * np.sqrt(6.0)) < 1e-7
    assert ap.f_soc_scale == 1.0 and ap.c_rate_exp == 0.0
    assert P.plant.e_rated_mwh == 2.0 and P.inputs == "real"


def test_age_tariff_is_fleet_mean_of_section_rates(fleet_world):
    _, eng, fleet = fleet_world
    for k in (0, 7, N_PERIODS - 1):
        h = np.mean([eng.cond_rates(fleet[d], k).h.mean(axis=1) for d in FLEET_DUTIES], axis=0)
        assert np.allclose(eng.ref_rates(k).h[:, 0], h, rtol=1e-12)


def test_class_factors_balance_expected_claims(fleet_world):
    _, eng, fleet = fleet_world
    n = P.loss.units_per_section
    for d in FLEET_DUTIES:
        sec = sum(n * eng.cond_rates(fleet[d], k).p_u.sum() for k in range(N_PERIODS))
        cls = sum(n * eng.ref_rates(k, kappa=eng.kappa_fit[d]).p_u.sum() for k in range(N_PERIODS))
        assert abs(cls / sec - 1) < 1e-9


def test_converter_laws_share_the_combined_condition():
    from sparc.experiments import SCENARIOS
    from sparc.physics import simulate
    inputs = Inputs(P)
    H = {law: simulate(SCENARIOS["Combined"], replace(P, aging=replace(P.aging, pcs_law=law)), inputs).H_pcs[-1].mean()
         for law in ("load", "thermal", "cycling")}
    assert abs(H["thermal"] - H["load"]) < 1e-6 and abs(H["cycling"] - H["load"]) < 1e-6


def test_exante_uses_last_years_exposure(fleet_world):
    _, eng, fleet = fleet_world
    ph = fleet["Combined"]
    k = 10
    r_ex = eng.cond_rates(ph, k)
    eng.exante = False
    r_now = eng.cond_rates(replace(ph, T_heat=ph.T_heat.copy(), T_max=ph.T_max.copy()), k)
    eng.exante = True
    shifted = replace(ph, T_heat=np.roll(ph.T_heat, 2, axis=0), T_max=np.roll(ph.T_max, 2, axis=0))
    eng.exante = False
    r_shift = eng.cond_rates(shifted, k)
    eng.exante = True
    assert np.allclose(r_ex.h, r_shift.h) and np.allclose(r_ex.tier_w, r_shift.tier_w)
    assert r_now.h.shape == r_ex.h.shape


def test_results_match_committed_json(fleet_world):
    """The committed results_v8/main.json holds the fleet reference path of this code (load law)."""
    _, eng, _ = fleet_world
    M = json.loads((ROOT / "code" / "results_v8" / "main.json").read_text())
    assert np.allclose(M["Href"]["load"]["H_pcs"], eng.ref.H_pcs.mean(axis=1), rtol=1e-12)
    assert np.allclose(M["Href"]["load"]["H_bat"], eng.ref.H_bat.mean(axis=1), rtol=1e-12)


def test_history_tariff(fleet_world):
    """History weights: steady duties give one duty; a switch at year 4 weights by the years in each duty; for
    steady duties the duty and history tariffs equal the cell means of the duty."""
    sys.path.insert(0, str(ROOT / "code"))
    import run_v8 as R
    assert R.history("FCR", 10) == ({"FCR": 1.0}, "FCR")
    w, now = R.history("FCR>Arbitrage@4", 15)                 # end of year 8
    assert now == "Arbitrage" and abs(w["FCR"] - 0.5) < 1e-12 and abs(w["Arbitrage"] - 0.5) < 1e-12
    w, now = R.history("FCR>Arbitrage@4", 7)                  # end of year 4: no trading yet
    assert now == "FCR" and w == {"FCR": 1.0}
    _, eng, fleet = fleet_world
    cells = R.cell_tables(eng, fleet)
    for d in FLEET_DUTIES:
        for k in (3, 15):
            t = R.tariff_rates(eng, cells, d, fleet[d], k)
            assert np.allclose(t["duty"].h, t["history"].h)
            assert np.allclose(t["duty"].h[:, 0], eng.cond_rates(fleet[d], k).h.mean(axis=1), rtol=1e-12)


def test_threshold_order_is_reflexive_and_detects_scaling(fleet_world):
    """A tariff compared with itself is ordered both ways; doubling the rates of every cause orders it above."""
    sys.path.insert(0, str(ROOT / "code"))
    import run_v8 as R
    from sparc.hazards import rates_from_h
    _, eng, fleet = fleet_world
    r = eng.cond_rates(fleet["Combined"], 15)
    assert R.threshold_order(eng, [r], [r])[0] == 1
    r2 = rates_from_h(2.0 * r.h, r.tier_w, eng.params)
    assert R.threshold_order(eng, [r2], [r])[0] == 1 and R.threshold_order(eng, [r], [r2])[0] == -1


def test_wear_history_rebuilds_steady_and_switched_damage(fleet_world):
    """Damage-first history: a steady duty gives back the fleet mean damage and battery path of that duty; a switch
    at year 4 adds FCR damage before and trading damage after the switch."""
    sys.path.insert(0, str(ROOT / "code"))
    import run_v8 as R
    _, _, fleet = fleet_world
    scale = P.aging.hpcs_scale
    W = {d: ph.extra["W_pcs"].mean(axis=1) for d, ph in fleet.items()}
    for d in FLEET_DUTIES:
        wh = R.wear_history(fleet, d, scale)
        assert np.allclose(wh.H_pcs[:, 0], np.clip(1 - np.exp(-W[d] / scale), 0, 0.995), rtol=1e-10)
        assert np.allclose(wh.H_bat[:, 0], fleet[d].H_bat.mean(axis=1), rtol=1e-8, atol=1e-12)
    wh = R.wear_history(fleet, "FCR>Arbitrage@4", scale)
    w_end = W["FCR"][8] + W["Arbitrage"][N_PERIODS] - W["Arbitrage"][8]
    assert np.isclose(wh.H_pcs[-1, 0], min(1 - np.exp(-w_end / scale), 0.995), rtol=1e-10)


def _mc_losses(rates, n_sim, rng, d=0.0):
    """Plant loss of one half-year drawn from the model's distributions, written from Params alone
    (independent of the FFT and severity code): four units per section, one claim per unit at most."""
    L = P.loss
    V = P.insured_values_keur()
    s2 = np.log(1 + (L.outage_sd_h / L.outage_mean_h) ** 2)
    mu0, sig = np.log(L.outage_mean_h) - s2 / 2, np.sqrt(s2)
    mult_tot, mult_out = np.array(L.tier_tot_mult), np.array(L.tier_out_mult)
    p_tot0, ba, bb = np.array(L.p_tot0), np.array(L.beta_a), np.array(L.beta_b)
    fl = np.minimum(np.floor(rates.zeta), 3).astype(int)
    fr = np.where(fl >= 3, 0.0, rates.zeta - fl)
    rev_keur_h = P.unit_power_mw * L.revenue_eur_mwh / 1e3
    out, chunk = np.empty(n_sim), 250_000
    for c0 in range(0, n_sim, chunk):
        n = min(chunk, n_sim - c0)
        z = (np.exp(-L.shock_sigma ** 2 / 2 + L.shock_sigma * rng.standard_normal(n))
             * np.where(rng.uniform(size=n) < L.shock_stress_p, L.shock_stress_mult, 1.0))
        k = rng.binomial(L.units_per_section, np.minimum(z[:, None] * rates.p_u[None, :], 1.0))
        rows, cols = np.nonzero(k)
        reps = k[rows, cols]
        sim, sec = np.repeat(rows, reps), np.repeat(cols, reps)
        tot = len(sec)
        cause = np.minimum((rng.uniform(size=tot)[None, :] > np.cumsum(rates.w[:, sec], axis=0)).sum(axis=0), 3)
        tier = np.minimum(fl[sec] + (rng.uniform(size=tot) < fr[sec]), 3)
        ptot = np.minimum(p_tot0[cause] * mult_tot[tier], L.p_tot_cap)
        D = np.where(rng.uniform(size=tot) < ptot, 1.0, rng.beta(ba[cause], bb[cause]))
        X = D * V[cause] + np.exp(mu0 + sig * rng.standard_normal(tot)) * mult_out[tier] * rev_keur_h
        out[c0:c0 + n] = np.bincount(sim, weights=np.maximum(X - d, 0.0), minlength=n)
    return out


def test_loss_layer_at_current_settings(fleet_world):
    """Current parameters, combined plant, first half of policy year 8: the FFT expected loss equals the analytic
    expected loss, and a Monte Carlo drawn from the parameter values reproduces EL and CVaR 99.5%, ground up and
    under the per-claim deductible of 25 kEUR."""
    from sparc.experiments import deductible_engine
    _, eng, fleet = fleet_world
    k = N_PERIODS - 2
    rng = np.random.default_rng(2026)
    for d in (0.0, 25.0):
        e = deductible_engine(eng, d)
        rates = e.cond_rates(fleet["Combined"], k)
        r = e.summarize(rates)
        assert abs(r["EL"] - r["EL_analytic"]) < 2e-3 * r["EL_analytic"] + 0.02
        losses = _mc_losses(rates, 1_000_000, rng, d)
        el_mc, se_el = losses.mean(), losses.std() / np.sqrt(losses.size)
        nt = int(round(0.005 * losses.size))
        cvar_mc = np.sort(losses)[-nt:].mean()
        bs = [np.sort(b)[-int(round(0.005 * len(b))):].mean() for b in np.array_split(losses, 20)]
        se_cvar = np.std(bs) / np.sqrt(20)
        assert abs(r["EL"] - el_mc) < 4 * se_el, (d, r["EL"], el_mc, se_el)
        assert abs(r["R"] - cvar_mc) < 4 * se_cvar + 2 * e.sev.grid.h, (d, r["R"], cvar_mc, se_cvar)


def test_wear_law_grid_holds_generating_coefficient():
    """The free converter coefficient of the law-selection test is searched on a grid that holds its generating
    value, and the stored results come from that grid."""
    sys.path.insert(0, str(ROOT / "code"))
    import run_v8 as R
    g0 = P.hazard.g_abs[1]
    assert np.min(np.abs(R.GAMMAS - g0)) < 1e-9
    M = json.loads((ROOT / "code" / "results_v8" / "main.json").read_text())
    assert abs(M["law_selection_generating_gamma"]["value"] - g0) < 1e-12
    assert np.allclose(M["law_selection_gammas"], R.GAMMAS)
