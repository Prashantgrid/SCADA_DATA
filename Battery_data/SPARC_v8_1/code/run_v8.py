"""SPARC v8 experiments.  Writes results_v8/*.json.

Inputs: reconstructed German dispatch for 2024 (ISGT Europe 2025 profiles, 15 min) with the FCR part scaled to
the metered M5BAT intensity and M5BAT one-second FCR detail (prepare_inputs.py).  Plant: 50 sections of
1 MW / 2 MWh.

Tariffs (fitted with unlimited data on the three steady duties, in equal shares):
  age       fleet mean of the section rates at each age
  duty      age x current duty: the cell mean of the steady duty that the plant runs in the policy year
  history   age x duty history: cell means of the steady duties weighted by the years spent in each service
  plant     condition model on plant means (condition, exposure and flags averaged over sections)
  section   condition model on section data (SPARC)
All tariffs are ex ante.  Converter damage laws: load (reference), thermal, cycling.

Run: PYTHONPATH=. python3 run_v8.py   (about 8 min on two cores; physics cached in results_v8/phys_cache.pkl)
"""
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from sparc.experiments import (FLEET_DUTIES, SCENARIOS, Engine, annual, fit_fleet_tariffs, make_fleet_engine,
                               concat_phys, deductible_engine, section_pcs_severity, section_pcs_summary,
                               perturbed_params)
from sparc.hazards import rates_from_h
from sparc.loss import analytic_el, make_severity, make_shock
from sparc.params import N_PERIODS, Params
from sparc.physics import Inputs, Scenario, simulate

OUT = Path(__file__).resolve().parent / "results_v8"
DER = Path(__file__).resolve().parents[1] / "data" / "derived"
LAWS = ("load", "thermal", "cycling")
D_POLICY = 25.0
Q_LEVELS = (0.33, 0.6, 0.9)
SWITCH_YEARS = (2, 4, 6)
SWITCH_DIRS = (("FCR", "Arbitrage"), ("Arbitrage", "FCR"))
SCN = {}
for a, b in SWITCH_DIRS:
    for y in SWITCH_YEARS:
        SCN[f"{a}>{b}@{y}"] = Scenario(f"{a}>{b}@{y}", duty=a, switch_to=b, switch_y=float(y))
for q in Q_LEVELS:
    SCN[f"Q{q}"] = Scenario(f"Q{q}", duty="Combined", overlay="reactive", q_pu=q)
for k in ("Defect-NoAction", "Defect-Replaced", "Preventive"):
    SCN[k] = SCENARIOS[k]
TARIFFS = ("age", "duty", "history", "plant", "section")


def law_params(p, law):
    return replace(p, aging=replace(p.aging, pcs_law=law))


def history(name, k):
    """Share of the years up to the end of period k spent in each steady duty, and the current duty."""
    if name in FLEET_DUTIES:
        return {name: 1.0}, name
    if ">" in name:
        a, rest = name.split(">")
        b, y = rest.split("@")
        y = float(y)
        t_end = (k + 1) * 0.5
        if t_end <= y:
            return {a: 1.0}, a
        return {a: y / t_end, b: (t_end - y) / t_end}, b
    return {"Combined": 1.0}, "Combined"


def duty_in_period(name, k):
    """Duty run in period k according to the service log (reactive power, defects and visits are not logged)."""
    if ">" in name:
        a, rest = name.split(">")
        b, y = rest.split("@")
        return a if k * 0.5 < float(y) else b
    return name if name in FLEET_DUTIES else "Combined"


def wear_history(steady, name, scale):
    """Plant condition rebuilt from the service log and the steady-duty wear paths, without measurements.
    Converter: the unclipped damage W of each period is added in the duty of that period, then
    H = min(1 - exp(-W / scale), 0.995), as in the physics.
    Battery: the index follows the path of the current duty from its effective age.  Exposure (heat hours, peak
    temperature) comes from the duty of each period.  Defect and maintenance flags are absent."""
    n_k = N_PERIODS
    ref = steady["Combined"]
    W = {d: ph.extra["W_pcs"].mean(axis=1) for d, ph in steady.items()}     # unclipped damage
    Hb = {d: ph.H_bat.mean(axis=1) for d, ph in steady.items()}
    d0 = duty_in_period(name, 0)
    w_ = np.empty(n_k + 1)
    hb = np.empty(n_k + 1)
    w_[0], hb[0] = W[d0][0], Hb[d0][0]
    t = np.arange(n_k + 1, dtype=float)
    for k in range(1, n_k + 1):
        d = duty_in_period(name, k - 1)
        w_[k] = w_[k - 1] + (W[d][k] - W[d][k - 1])
        path = Hb[d]
        if hb[k - 1] <= path[0]:
            te = 0.0
        elif hb[k - 1] >= path[-1]:
            te = n_k + (hb[k - 1] - path[-1]) / max(path[-1] - path[-2], 1e-12)
        else:
            te = float(np.interp(hb[k - 1], path, t))
        nxt = te + 1.0
        hb[k] = np.interp(nxt, t, path) if nxt <= n_k else path[-1] + (nxt - n_k) * (path[-1] - path[-2])
    hp = np.clip(1.0 - np.exp(-w_ / scale), 0.0, 0.995)
    S = ref.H_bat.shape[1]
    Th = np.stack([steady[duty_in_period(name, k)].T_heat[k].mean() * np.ones(S) for k in range(n_k)])
    Tm = np.stack([steady[duty_in_period(name, k)].T_max[k].mean() * np.ones(S) for k in range(n_k)])
    return replace(ref, H_bat=np.repeat(hb[:, None], S, axis=1), H_pcs=np.repeat(hp[:, None], S, axis=1),
                   T_heat=Th, T_max=Tm, m=np.ones_like(ref.m))


def pooled(phys, flags=True):
    """Plant-level information: condition, exposure and (if flags) the defect and maintenance factors averaged."""
    upd = {}
    for v in ("H_bat", "H_pcs", "T_max", "T_heat"):
        x = getattr(phys, v)
        upd[v] = np.broadcast_to(x.mean(axis=1, keepdims=True), x.shape).copy()
    upd["m"] = (np.broadcast_to(phys.m.mean(axis=2, keepdims=True), phys.m.shape).copy() if flags
                else np.ones_like(phys.m))
    return replace(phys, **upd)


def el(eng, rates):
    return analytic_el(rates.p_u, rates.w, rates.tier_w, eng.sev, eng.params.loss.units_per_section, eng.shock.mean)


def cell_tables(eng, steady):
    """Cell means of the steady duties: per duty and period, mean cause rates and the claim-weighted tier mix."""
    S = eng.params.plant.n_sections
    out = {}
    for d, ph in steady.items():
        tab = []
        for k in range(N_PERIODS):
            r = eng.cond_rates(ph, k)
            tw = (r.p_u[:, None] * r.tier_w).sum(axis=0)
            tab.append((r.h.mean(axis=1), tw / tw.sum(), r.p_u.mean()))
        out[d] = tab
    return out


def cell_rates(eng, cells, weights, k):
    S = eng.params.plant.n_sections
    h = sum(w * cells[d][k][0] for d, w in weights.items())
    tw = sum(w * cells[d][k][2] * cells[d][k][1] for d, w in weights.items())
    tw = tw / tw.sum()
    return rates_from_h(np.repeat(h[:, None], S, axis=1), np.repeat(tw[None], S, axis=0), eng.params)


def tariff_rates(eng, cells, name, phys, k, wh=None):
    w, now = history(name, k)
    out = {"age": eng.ref_rates(k), "duty": cell_rates(eng, cells, {now: 1.0}, k),
           "history": cell_rates(eng, cells, w, k), "plant": eng.cond_rates(pooled(phys), k),
           "section": eng.cond_rates(phys, k)}
    if wh is not None:
        out["wear_history"] = eng.cond_rates(wh, k)
    if name.startswith("Defect"):
        out["plant_noflag"] = eng.cond_rates(pooled(phys, flags=False), k)
        out["section_noflag"] = eng.cond_rates(replace(phys, m=np.ones_like(phys.m)), k)
    return out


def ladder(eng, cells, name, phys, wh=None):
    by_year = {}
    for y in range(N_PERIODS // 2):
        r0 = tariff_rates(eng, cells, name, phys, 2 * y, wh)
        r1 = tariff_rates(eng, cells, name, phys, 2 * y + 1, wh)
        by_year[y + 1] = {t: el(eng, r0[t]) + el(eng, r1[t]) for t in r0}
    k = (N_PERIODS - 2, N_PERIODS - 1)
    r0, r1 = tariff_rates(eng, cells, name, phys, k[0], wh), tariff_rates(eng, cells, name, phys, k[1], wh)
    y8 = {t: annual(eng, [r0[t], r1[t]]) for t in r0 if t in ("age", "duty", "history", "wear_history", "plant", "section")}
    ed = deductible_engine(eng, D_POLICY)
    y8d = {t: el(ed, r0[t]) + el(ed, r1[t]) for t in r0}
    return {"EL_by_year": by_year, "year8": y8, "year8_EL_d25": y8d}


def wear(phys):
    return {"efc_day": phys.efc_day, "capacity": (1 - phys.q.mean(axis=1)).tolist(),
            "H_bat": phys.H_bat.mean(axis=1).tolist(), "H_pcs": phys.H_pcs.mean(axis=1).tolist(),
            "H_pcs_sd": phys.H_pcs.std(axis=1).tolist(), "T_max": float(phys.T_max.max()),
            "q_mvarh_section_y8": float(phys.extra["q_mvarh"][-2:].sum()), "s_max": float(phys.extra["s_max"])}


def rate_contrasts(eng, steady):
    """Within-model contrast: ratio of the trading to the FCR cause rates at year 8 (mean over sections)."""
    k = N_PERIODS - 1
    a = eng.cond_rates(steady["Arbitrage"], k).h.mean(axis=1)
    f = eng.cond_rates(steady["FCR"], k).h.mean(axis=1)
    return {"bat": float(a[0] / f[0]), "pcs": float(a[1] / f[1]), "ctrl": float(a[2] / f[2]), "bos": float(a[3] / f[3])}


# ------------------------------------------------------------------ exact ordering at every loss threshold
def exceedance(eng, rates):
    """G_i(x) = p_u,i sum_c w_c,i P(X_c,i > x) for every section i on the claim grid (paid amounts)."""
    S = 1.0 - np.cumsum(eng.sev.pmf, axis=2)                     # (cause, tier, n)
    S = np.clip(S, 0.0, 1.0)
    surv = np.einsum("cs,sl,cln->sn", rates.w, rates.tier_w, S)
    return rates.p_u[:, None] * surv


def threshold_margin(eng, ra_list, rb_list, sign):
    """Smallest relative margin of an ordered pair over the live grid points, and the largest z p_u of both."""
    m = np.inf
    zp = 0.0
    for ra, rb in zip(ra_list, rb_list):
        ga, gb = exceedance(eng, ra), exceedance(eng, rb)
        live = np.maximum(ga, gb) > 1e-6 * max(ga.max(), gb.max())
        lo, hi = (gb, ga) if sign > 0 else (ga, gb)
        m = min(m, float(np.min((hi[live] - lo[live]) / np.maximum(lo[live], 1e-300))))
        zp = max(zp, float(eng.shock.z.max()) * float(max(ra.p_u.max(), rb.p_u.max())))
    return m, zp


def threshold_order(eng, ra_list, rb_list):
    """+1 if every unit of A has a larger or equal paid-claim exceedance than B at every threshold in every
    period, -1 if smaller or equal everywhere, 0 if mixed; with the largest relative violation."""
    sign, worst = None, 0.0
    for ra, rb in zip(ra_list, rb_list):
        ga, gb = exceedance(eng, ra), exceedance(eng, rb)
        diff = ga - gb
        tol = 1e-9 * max(ga.max(), gb.max())          # FFT round-off in the far tail
        live = np.maximum(ga, gb) > 1e-6 * max(ga.max(), gb.max())
        up = np.all(diff[live] >= -tol)
        dn = np.all(diff[live] <= tol)
        s = 1 if up else (-1 if dn else 0)
        if s == 0:
            rel = diff[live] / np.maximum(gb[live], 1e-300)
            worst = max(worst, min(rel.max(), -rel.min()))
        sign = s if sign is None else (sign if sign == s else 0)
    return sign, worst


def order_checks(eng, cells, phys):
    k = (N_PERIODS - 2, N_PERIODS - 1)
    out = {}
    for d in (0.0, D_POLICY):
        e = deductible_engine(eng, d)
        row = {}
        for name, ref in [("FCR", "age"), ("Arbitrage", "age"), ("Combined", "age"),
                          ("FCR>Arbitrage@4", "duty"), ("FCR>Arbitrage@4", "history"),
                          ("Arbitrage>FCR@4", "duty"), ("Arbitrage>FCR@4", "history")]:
            ra = [e.cond_rates(phys[name], j) for j in k]
            rb = [tariff_rates(e, cells, name, phys[name], j)[ref] for j in k]
            s, wv = threshold_order(e, ra, rb)
            row[f"{name} vs {ref}"] = {"sign": s, "worst_relative_violation": wv}
            if s != 0:
                mg, zp = threshold_margin(e, ra, rb, s)
                row[f"{name} vs {ref}"].update({"min_relative_margin": mg, "max_z_pu": zp})
        out[f"d{int(d)}"] = row
    return out


# ------------------------------------------------------------------ can claims identify the damage law?
def expected_counts(eng, steady, paid=False):
    """Expected unit claims per plant-year by duty, policy year and cause (ground up or paid above D_POLICY)."""
    n = eng.params.loss.units_per_section
    e = deductible_engine(eng, D_POLICY) if paid else eng
    mu = np.zeros((len(FLEET_DUTIES), N_PERIODS // 2, 4))
    for i, d in enumerate(FLEET_DUTIES):
        for y in range(N_PERIODS // 2):
            for k in (2 * y, 2 * y + 1):
                r = e.cond_rates(steady[d], k)
                pay = np.einsum("sl,cl->cs", r.tier_w, e.sev.p_pay) if paid else 1.0
                mu[i, y] += (n * r.p_u[None, :] * r.w * pay).sum(axis=1)
    return mu


def counts_free_gamma(eng, steady, gammas, paid=False):
    """Expected counts of a candidate law for a grid of converter coefficients gamma_abs,pcs."""
    out = []
    for g in gammas:
        hz = eng.params.hazard
        ga = list(hz.g_abs)
        ga[1] = float(g)
        p2 = replace(eng.params, hazard=replace(hz, g_abs=tuple(ga)))
        out.append(expected_counts(replace(eng, params=p2), steady, paid))
    return np.array(out)                                    # (gamma, duty, year, cause)


GAMMAS = np.unique(np.round(np.concatenate([np.arange(0.0, 10.0, 0.1), np.arange(10.0, 60.01, 1.0)]), 6))


def no_duty(mu, axis):
    """Candidate without a duty effect: the counts of a law averaged over the three duties."""
    return np.broadcast_to(mu.mean(axis=axis, keepdims=True), mu.shape)


def law_selection(mus, zs, sizes=(10, 30, 100, 300, 1000, 3000, 10000, 30000), reps=300, seed=11, mus_g=None):
    """Simulated fleets of N plant-years, in equal shares over the three duties and eight policy years; each
    plant-year has its own annual shock.  Six candidates: the three damage laws and the same laws without a duty
    effect (counts averaged over the duties).  Settings: 'known' (levels and pattern known), 'free level' (one
    free scale per cause), 'free level and gamma' (also a free converter coefficient on GAMMAS, which holds the
    generating value).  Reported per setting and generating law: share of fleets in which the generating law has
    the highest likelihood of the three damage laws ('right law') and share in which the best law with a duty
    effect beats every candidate without one ('duty effect')."""
    rng = np.random.default_rng(seed)
    L = len(mus)
    zbar = float(np.dot(zs[0], zs[1]))
    cands = list(mus) + [no_duty(m_, 0) for m_ in mus]
    cands_g = None if mus_g is None else list(mus_g) + [no_duty(m_, 1) for m_ in mus_g]
    keys = ("known", "free level", "free level and gamma")
    out = {k: {"right law": {}, "duty effect": {}} for k in keys}

    def ll_free(cnt, lam):
        sc = cnt.sum(axis=(-3, -2)) / lam.sum(axis=(-3, -2))
        lam_f = lam * sc[..., None, None, :]
        return np.sum(cnt * np.log(np.maximum(lam_f, 1e-300)) - lam_f, axis=(-3, -2, -1))

    for N in sizes:
        m = max(int(round(N / (len(FLEET_DUTIES) * (N_PERIODS // 2)))), 1)     # plant-years per cell
        right = {k: np.zeros(L) for k in keys}
        duty = {k: np.zeros(L) for k in keys}
        for t in range(L):
            for _ in range(reps):
                # one annual shock per plant-year, common to all causes of that plant-year
                z = rng.choice(zs[0], p=zs[1], size=(m,) + mus[t].shape[:-1] + (1,)).sum(axis=0)
                cnt = rng.poisson(mus[t] * z)
                ll = {"known": np.array([np.sum(cnt * np.log(c * m * zbar) - c * m * zbar) for c in cands]),
                      "free level": np.array([ll_free(cnt, c * m * zbar) for c in cands])}
                if cands_g is not None:
                    ll["free level and gamma"] = np.array([ll_free(cnt[None], c * m * zbar).max() for c in cands_g])
                for k, v in ll.items():
                    right[k][t] += int(np.argmax(v[:L]) == t)          # among the three damage laws
                    duty[k][t] += int(v[:L].max() > v[L:].max())
        for k in keys:
            out[k]["right law"][N] = (right[k] / reps).tolist()
            out[k]["duty effect"][N] = (duty[k] / reps).tolist()
    return out


# ------------------------------------------------------------------ worked example
def worked_example(eng, phys):
    """One half-year of the combined plant at age 7 to 7.5 (load law): rates, probabilities, claim sizes, EL."""
    k = N_PERIODS - 2
    r = eng.cond_rates(phys, k)
    n = eng.params.loss.units_per_section
    sev_mean = np.einsum("sl,cl->cs", r.tier_w, eng.sev.mean)          # (cause, section) mean claim (kEUR)
    ed = deductible_engine(eng, D_POLICY)
    sev_mean_d = np.einsum("sl,cl->cs", r.tier_w, ed.sev.mean)
    i = int(np.argsort(r.p_f)[len(r.p_f) // 2])                          # median section
    return {"section": i, "rates_per_year": r.h[:, i].tolist(), "S_total": float(r.h[:, i].sum()),
            "p_f": float(r.p_f[i]), "p_u": float(r.p_u[i]), "w": r.w[:, i].tolist(),
            "mean_claim_keur": sev_mean[:, i].tolist(), "mean_paid_d25_keur": sev_mean_d[:, i].tolist(),
            "EL_section_keur": float(n * r.p_u[i] * np.dot(r.w[:, i], sev_mean[:, i]) * eng.shock.mean),
            "EL_plant_keur": float(el(eng, r)),
            "unit_value_keur": eng.params.plant.site_value_eur / 1e3 / eng.params.plant.n_sections / n}


# ------------------------------------------------------------------ robustness
ROB_GROUPS = ["g_abs_bat", "g_abs_pcs", "g_rel", "alpha", "beta", "delta", "p_tot0", "outage_mean",
              "shock_sigma", "exposure_coefs", "tier_mults"]
ROB_LOW = {"g_abs_bat": 0.0, "g_abs_pcs": 0.0, "g_rel": 0.0}


def robustness(p, phys, n_runs=256):
    rng = np.random.default_rng(p.seed + 256)
    G = len(ROB_GROUPS)
    lhs = (np.argsort(rng.uniform(size=(G, n_runs)), axis=1).T + rng.uniform(size=(n_runs, G))) / n_runs
    lo = np.array([ROB_LOW.get(g, 0.6) for g in ROB_GROUPS])
    facs = lo + (1.4 - lo) * lhs
    steady = {d: phys[d] for d in FLEET_DUTIES}
    rows = []
    k = (N_PERIODS - 2, N_PERIODS - 1)
    for run in range(n_runs):
        f = dict(zip(ROB_GROUPS, facs[run]))
        p2 = perturbed_params(p, f)
        e2 = Engine(p2, make_severity(p2), make_shock(p2), concat_phys(list(steady.values())), exante=True)
        fit_fleet_tariffs(e2, steady)
        cells = cell_tables(e2, steady)
        row = {"factors": {g: float(v) for g, v in f.items()}}
        for name in ("FCR", "Arbitrage", "Combined", "FCR>Arbitrage@4", "Arbitrage>FCR@4", "Q0.9", "Defect-NoAction"):
            rr = [tariff_rates(e2, cells, name, phys[name], j) for j in k]
            v = {t: sum(el(e2, r[t]) for r in rr) for t in ("age", "duty", "history", "plant", "section")}
            row[name] = {"EL_section": v["section"], **{f"gap_{t}": 100 * (v["section"] - v[t]) / v["section"]
                                                         for t in ("age", "duty", "history", "plant")}}
        row["Q0.9"]["rise_vs_combined"] = 100 * (row["Q0.9"]["EL_section"] / row["Combined"]["EL_section"] - 1)
        rows.append(row)
    return rows


def selection(keep, zs):
    """Law-selection test for ground-up and paid claims; checks that the grid holds the generating coefficient."""
    g0 = keep["load"][0].params.hazard.g_abs[1]
    i0 = int(np.argmin(np.abs(GAMMAS - g0)))
    assert abs(GAMMAS[i0] - g0) < 1e-9, "the gamma grid must hold the generating value"
    sel = {}
    for paid in (False, True):
        mus = [expected_counts(keep[l][0], {d: keep[l][1][d] for d in FLEET_DUTIES}, paid) for l in LAWS]
        mus_g = [counts_free_gamma(keep[l][0], {d: keep[l][1][d] for d in FLEET_DUTIES}, GAMMAS, paid) for l in LAWS]
        for l, mu, mg in zip(LAWS, mus, mus_g):
            assert np.allclose(mg[i0], mu, rtol=1e-10), l
        sel["paid_d25" if paid else "ground_up"] = law_selection(mus, zs, mus_g=mus_g, reps=300)
    return sel, {"value": float(g0), "index": i0}


def rerun_selection():
    """Recompute only the law-selection test from the physics cache and update main.json."""
    p0 = Params()
    inputs = Inputs(p0)
    cached = pickle.loads((OUT / "phys_cache.pkl").read_bytes())
    keep = {}
    for law in LAWS:
        p = law_params(p0, law)
        eng, _ = make_fleet_engine(p, inputs, fleet={d: cached[law][d] for d in FLEET_DUTIES})
        keep[law] = (eng, cached[law])
    zs = (keep["load"][0].shock.z, keep["load"][0].shock.w)
    res = json.loads((OUT / "main.json").read_text())
    res["law_selection"], res["law_selection_generating_gamma"] = selection(keep, zs)
    res["law_selection_gammas"] = GAMMAS.tolist()
    res["unit_claim_probability_max"] = unit_pu_max(keep)
    res["prop2_terms"] = prop2_terms(keep)
    (OUT / "main.json").write_text(json.dumps(res, indent=1, default=float))


def prop2_terms(keep):
    """Policy year 8, section vs age tariff, steady duties, all laws: largest z p_u (condition 4 of Prop. 2) and the
    largest small term 1 - rho; and the largest z p_u over all ages and cases."""
    zp, gap, zp_all = 0.0, 0.0, 0.0
    for law, (eng, phys) in keep.items():
        zmax = float(eng.shock.z.max())
        for d in FLEET_DUTIES:
            for k in (N_PERIODS - 2, N_PERIODS - 1):
                rs, ra = eng.cond_rates(phys[d], k), eng.ref_rates(k)
                zp = max(zp, zmax * max(rs.p_u.max(), ra.p_u.max()))
                dS = np.abs(rs.h.sum(axis=0) - ra.h.sum(axis=0))
                gap = max(gap, 1.0 - float(np.exp(-0.5 * dS.max() / 4)))
        for ph in phys.values():
            for k in range(N_PERIODS):
                zp_all = max(zp_all, zmax * float(eng.cond_rates(ph, k).p_u.max()))
    return {"max_z_pu_year8": zp, "max_one_minus_rho_year8": gap, "max_z_pu_all": zp_all}


def unit_pu_max(keep):
    """Largest unit claim probability per half-year over all cases, sections and periods, and where it occurs."""
    out = {}
    for law, (eng, phys) in keep.items():
        best, healthy = (0.0, "", 0), (0.0, "", 0)
        for nm, ph in phys.items():
            for k in range(N_PERIODS):
                v = float(eng.cond_rates(ph, k).p_u.max())
                if v > best[0]:
                    best = (v, nm, k)
                if not nm.startswith("Defect") and v > healthy[0]:
                    healthy = (v, nm, k)
        out[law] = {"all": best, "without_defect": healthy}
    return out


def main():
    OUT.mkdir(exist_ok=True)
    p0 = Params()
    inputs = Inputs(p0)
    cache = OUT / "phys_cache.pkl"
    cached = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    res = {"wear": {}, "ladder": {}, "Href": {}, "balance": {}, "contrasts": {}, "reactive": {}, "order": {},
           "wear_history_paths": {}}
    keep = {}
    for law in LAWS:
        t = time.time()
        p = law_params(p0, law)
        if law in cached:
            phys = cached[law]
            eng, _ = make_fleet_engine(p, inputs, fleet={d: phys[d] for d in FLEET_DUTIES})
        else:
            eng, fleet = make_fleet_engine(p, inputs)
            phys = dict(fleet)
            for name, sc in SCN.items():
                phys[name] = simulate(sc, p, inputs)
            cached[law] = phys
            cache.write_bytes(pickle.dumps(cached))
        phys["Preventive-NoCredit"] = replace(phys["Preventive"], m=np.ones_like(phys["Preventive"].m))
        steady = {d: phys[d] for d in FLEET_DUTIES}
        cells = cell_tables(eng, steady)
        res["wear"][law] = {name: wear(ph) for name, ph in phys.items()}
        scale = p.aging.hpcs_scale
        res["ladder"][law] = {name: ladder(eng, cells, name, ph, wear_history(steady, name, scale))
                              for name, ph in phys.items()}
        res["wear_history_paths"][law] = {name: {"H_pcs": wear_history(steady, name, scale).H_pcs[:, 0].tolist(),
                                                 "H_bat": wear_history(steady, name, scale).H_bat[:, 0].tolist()}
                                          for name in phys if ">" in name}
        res["Href"][law] = {"H_bat": eng.ref.H_bat.mean(axis=1).tolist(), "H_pcs": eng.ref.H_pcs.mean(axis=1).tolist()}
        res["contrasts"][law] = rate_contrasts(eng, steady)
        sec = np.array([[res["ladder"][law][d]["EL_by_year"][y]["section"] for y in range(1, 9)] for d in FLEET_DUTIES])
        age = np.array([res["ladder"][law]["FCR"]["EL_by_year"][y]["age"] for y in range(1, 9)])
        res["balance"][law] = (100 * (age / sec.mean(axis=0) - 1)).tolist()
        # reactive power: who pays, layout
        k = (N_PERIODS - 2, N_PERIODS - 1)
        rq = {}
        for d in (0.0, 25.0, 100.0):
            e = deductible_engine(eng, d)
            rq[f"d{int(d)}"] = {nm: sum(el(e, e.cond_rates(phys[nm], j)) for j in k)
                                for nm in ("Combined",) + tuple(f"Q{q}" for q in Q_LEVELS)}
            sev_sd = section_pcs_severity(eng, d)
            rq[f"section_converter_d{int(d)}"] = {
                nm: sum(section_pcs_summary(e, e.cond_rates(phys[nm], j), e.sev, sev_sd)["EL_analytic"] for j in k)
                for nm in ("Combined", "Q0.9")}
        res["reactive"][law] = rq
        res["order"][law] = order_checks(eng, cells, phys)
        if law == "load":
            res["worked_example"] = worked_example(eng, phys["Combined"])
        keep[law] = (eng, phys)
        print(law, f"{time.time() - t:.0f} s", flush=True)
    # can claims identify the damage law?
    zs = (keep["load"][0].shock.z, keep["load"][0].shock.w)
    sel = {}
    sel, gfit = selection(keep, zs)
    res["law_selection"] = sel
    res["law_selection_gammas"] = GAMMAS.tolist()
    res["law_selection_generating_gamma"] = gfit
    res["unit_claim_probability_max"] = unit_pu_max(keep)
    res["prop2_terms"] = prop2_terms(keep)
    res["claims_per_plant_year"] = {
        kind: {l: float(expected_counts(keep[l][0], {d: keep[l][1][d] for d in FLEET_DUTIES}, kind == "paid_d25").sum()
                        / (len(FLEET_DUTIES) * (N_PERIODS // 2))) for l in LAWS}
        for kind in ("ground_up", "paid_d25")}
    res["grid"] = {"points": int(keep["load"][0].sev.grid.n), "step_keur": float(keep["load"][0].sev.grid.h),
                   "span_keur": float(keep["load"][0].sev.grid.n * keep["load"][0].sev.grid.h)}
    # wear history under an assumed law: the assumed law places the switching plant between the steady duties,
    # and the steady duties of the true law give the levels
    cross = {}
    for lt in LAWS:
        Lt = res["ladder"][lt]
        for la in LAWS:
            La = res["ladder"][la]
            gaps = []
            for nm in [n for n in Lt if ">" in n]:
                fa, ta = La["FCR"]["year8"]["section"]["EL"], La["Arbitrage"]["year8"]["section"]["EL"]
                theta = (La[nm]["year8"]["wear_history"]["EL"] - fa) / (ta - fa)
                ft, tt = Lt["FCR"]["year8"]["section"]["EL"], Lt["Arbitrage"]["year8"]["section"]["EL"]
                pred = ft + theta * (tt - ft)
                sec = Lt[nm]["year8"]["section"]["EL"]
                gaps.append(100 * (sec - pred) / sec)
            cross[f"true {lt}, assumed {la}"] = {"gaps": gaps, "mean_abs": float(np.mean(np.abs(gaps))),
                                                  "max_abs": float(np.max(np.abs(gaps)))}
    res["wear_history_cross_law"] = cross
    (OUT / "main.json").write_text(json.dumps(res, indent=1, default=float))
    # sensitivity: FCR profile without the M5BAT scaling (load law)
    t = time.time()
    os.environ["SPARC_DISPATCH15_CSV"] = str(DER / "dispatch15_unscaled.csv")
    inp_u = Inputs(p0)
    del os.environ["SPARC_DISPATCH15_CSV"]
    pl = law_params(p0, "load")
    eng_u, fleet_u = make_fleet_engine(pl, inp_u)
    phys_u = dict(fleet_u)
    phys_u["FCR>Arbitrage@4"] = simulate(SCN["FCR>Arbitrage@4"], pl, inp_u)
    cells_u = cell_tables(eng_u, fleet_u)
    sens = {"efc_day": {d: fleet_u[d].efc_day for d in FLEET_DUTIES},
            "ladder": {nm: ladder(eng_u, cells_u, nm, ph) for nm, ph in phys_u.items()}}
    (OUT / "unscaled.json").write_text(json.dumps(sens, indent=1, default=float))
    print("unscaled", f"{time.time() - t:.0f} s", flush=True)
    t = time.time()
    rob = {law: robustness(law_params(p0, law), keep[law][1]) for law in LAWS}
    (OUT / "robustness.json").write_text(json.dumps(rob, default=float))
    print("robustness", f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__" and "--selection" in sys.argv:
    rerun_selection()
    sys.exit(0)
if __name__ == "__main__":
    main()
