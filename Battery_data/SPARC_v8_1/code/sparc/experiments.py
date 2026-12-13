"""Experiments of Table II: physics runs, condition / age / class models, one-year losses, sweeps."""
import time
from dataclasses import dataclass, field, replace
import numpy as np

from .params import Params, N_PERIODS, PERIOD_YEARS, DUTIES
from .physics import Scenario, Inputs, simulate, PhysicsResult
from .hazards import condition_rates, reference_rates, base_rate, rates_from_h
from .loss import (make_severity, make_shock, section_cf, log_coeffs, mix_over_shock, risk_from_pmf,
                   analytic_el, Severity, Shock, apply_deductible)

T_LABELS = [0.5 * (k + 1) for k in range(N_PERIODS)]

# scenario name -> Scenario
SCENARIOS = {
    "Reference": Scenario("Reference", duty="Reference"),
    "FCR": Scenario("FCR", duty="FCR"),
    "Arbitrage": Scenario("Arbitrage", duty="Arbitrage"),
    "Combined": Scenario("Combined", duty="Combined"),
    "Arb+Reactive": Scenario("Arb+Reactive", duty="Arbitrage", overlay="reactive"),
    "Arb+FCR": Scenario("Arb+FCR", duty="Arbitrage", overlay="fcr"),
    "Defect-NoAction": Scenario("Defect-NoAction", duty="Combined", defect="noaction"),
    "Defect-Replaced": Scenario("Defect-Replaced", duty="Combined", defect="replaced"),
    "Preventive": Scenario("Preventive", duty="Combined", maintenance="preventive"),
    "Corrective": Scenario("Corrective", duty="Combined", maintenance="corrective"),
    "Trend": Scenario("Trend", duty="Combined", climate="trend"),
    "Trend+Preventive": Scenario("Trend+Preventive", duty="Combined", climate="trend", maintenance="preventive"),
    "Trend+Corrective": Scenario("Trend+Corrective", duty="Combined", climate="trend", maintenance="corrective"),
    "Heatwave": Scenario("Heatwave", duty="Combined", climate="heatwave"),
    "Heatwave+Preventive": Scenario("Heatwave+Preventive", duty="Combined", climate="heatwave", maintenance="preventive"),
    "Heatwave+Corrective": Scenario("Heatwave+Corrective", duty="Combined", climate="heatwave", maintenance="corrective"),
    "Heatwave+Enhanced": Scenario("Heatwave+Enhanced", duty="Combined", climate="heatwave", cooling="enhanced"),
    "Heatwave+HighPerf": Scenario("Heatwave+HighPerf", duty="Combined", climate="heatwave", cooling="highperf"),
    "Aisle1.5": Scenario("Aisle1.5", duty="Combined", aisle_m=1.5),
    "Aisle2.25": Scenario("Aisle2.25", duty="Combined", aisle_m=2.25),
    "Aisle3.0": Scenario("Aisle3.0", duty="Combined", aisle_m=3.0),
}
CLASS_OF = {"FCR": "FCR", "Arbitrage": "Arbitrage", "Combined": "Combined", "Reference": None}


@dataclass
class Engine:
    params: Params
    sev: Severity
    shock: Shock
    ref: PhysicsResult
    exante: bool = False          # [v7] stress hours and peak temperature of the same half-year one year earlier
    age_tab: list = None          # [v7] fleet-fitted age tariff: PeriodRates per period (None: v6 age model)
    kappa_fit: dict = None        # [v7] class factors fitted by balance

    @property
    def zmax(self):
        return float(self.shock.z.max())

    def href(self, k, ref=None):
        ref = ref or self.ref
        return float(ref.H_bat[k].mean()), float(ref.H_pcs[k].mean()), float(ref.T_max[k].mean())

    def distribution(self, rates):
        n = self.params.loss.units_per_section
        cf = section_cf(rates.w, rates.tier_w, self.sev)
        C = log_coeffs(rates.p_u, cf, n, self.zmax)
        pmf = mix_over_shock(C, self.shock, self.sev.grid.n)
        return C, pmf

    def summarize(self, rates, keep_C=False):
        C, pmf = self.distribution(rates)
        r = risk_from_pmf(pmf, self.sev.grid, self.params)
        n = self.params.loss.units_per_section
        claims = n * rates.p_u[None, :] * rates.w            # expected claims by cause and section (per unit shock)
        out = {"EL": r.EL, "VaR": r.VaR, "R": r.CVaR, "premium": r.premium,
               "p_f": float(rates.p_f.mean()), "shares": (claims.sum(axis=1) / claims.sum()).tolist(),
               "claims_per_period": float(claims.sum() * self.shock.mean),
               "claims_by_cause": (claims.sum(axis=1) * self.shock.mean).tolist(),
               "tiers": rates.tier_w.sum(axis=0).tolist(),      # expected number of sections per tier
               "var": r.var,
               "EL_analytic": analytic_el(rates.p_u, rates.w, rates.tier_w, self.sev, n, self.shock.mean)}
        if keep_C:
            out["_C"] = C
        return out

    # ----------------------------------------------------------------------------------------- models
    def cond_rates(self, phys: PhysicsResult, k, Href=None):
        """Condition model for period k.  A renewed battery or PCS restarts its age a_i in Eq. (2): both its
        age-based rate h0(a_i) and its reference path H_ref(a_i) use the component age (replacements happen at
        period starts, so the component age lies on the period grid).  Controls and BOS, and the reference of
        their factor g, keep the plant age."""
        hb, hp_, tmr = self.href(k) if Href is None else Href
        S = phys.H_bat.shape[1]
        a = np.full(S, PERIOD_YEARS * k)
        href_g = max(hb, hp_)
        if phys.age_bat is not None:
            renewed = (phys.age_bat[k] < PERIOD_YEARS * k - 1e-9) | (phys.age_pcs[k] < PERIOD_YEARS * k - 1e-9)
            if renewed.any() and Href is None:
                ib = np.clip(np.round(phys.age_bat[k] / PERIOD_YEARS).astype(int), 0, N_PERIODS)
                ip = np.clip(np.round(phys.age_pcs[k] / PERIOD_YEARS).astype(int), 0, N_PERIODS)
                hb = self.ref.H_bat.mean(axis=1)[ib]
                hp_ = self.ref.H_pcs.mean(axis=1)[ip]
            a = np.vstack([phys.age_bat[k], phys.age_pcs[k], a, a])
        kx = k - 2 if (self.exante and k >= 2) else k     # ex ante: last year's exposure of the same season
        return condition_rates(a, phys.H_bat[k], phys.H_pcs[k], hb, hp_, phys.T_hum[k], phys.T_heat[kx],
                               phys.T_max[kx], phys.m[k], self.params, Href_g=href_g)

    def ref_rates(self, k, kappa=1.0, Href=None, S=50, effective_age=False):
        """Age / class model; the site humidity hours are common site data (same in every scenario).
        effective_age=True: class model in which battery and PCS age kappa times faster (extra output only)."""
        if self.age_tab is not None and Href is None and not effective_age:
            r = self.age_tab[k]
            return r if kappa == 1.0 else rates_from_h(kappa * r.h, r.tier_w, self.params)
        hb, hp_, tmr = self.href(k) if Href is None else Href
        a = np.full(S, PERIOD_YEARS * k)
        return reference_rates(a, hb, hp_, tmr, self.ref.T_hum[k], self.params, kappa, effective_age=effective_age)

    def run_cond(self, phys: PhysicsResult, periods=range(N_PERIODS), keep_C=False):
        res = [self.summarize(self.cond_rates(phys, k), keep_C) for k in periods]
        return res

    def run_ref(self, kappa=1.0, periods=range(N_PERIODS), keep_C=False):
        return [self.summarize(self.ref_rates(k, kappa), keep_C) for k in periods]

    def one_year(self, per_period):
        """Policy year y = periods 2y-1, 2y under a common annual shock."""
        out = []
        for y in range(N_PERIODS // 2):
            C1, C2 = per_period[2 * y]["_C"], per_period[2 * y + 1]["_C"]
            K = max(len(C1), len(C2))
            C = np.zeros((K, C1.shape[1]), dtype=complex)
            C[:len(C1)] += C1
            C[:len(C2)] += C2
            pmf = mix_over_shock(C, self.shock, self.sev.grid.n)
            r = risk_from_pmf(pmf, self.sev.grid, self.params)
            out.append({"EL": r.EL, "VaR": r.VaR, "CVaR": r.CVaR, "premium": r.premium, "var": r.var})
        return out

    def max_thinning_share(self, phys: PhysicsResult):
        """Largest 1 - exp(-dt dS_i / 4) over sections and periods where the condition model raises the total
        rate of a section above the age model (the 'small term' of Proposition 1 / Corollary 1)."""
        worst = 0.0
        for k in range(N_PERIODS):
            Sc = self.cond_rates(phys, k).h.sum(axis=0)
            Sa = self.ref_rates(k).h.sum(axis=0)
            dS = np.maximum(Sc - Sa, 0.0)
            worst = max(worst, float(np.max(1.0 - np.exp(-PERIOD_YEARS * dS / self.params.loss.units_per_section))))
        return worst

    def small_term(self, phys: PhysicsResult):
        """Small term 1 - exp(-dt |dS_i| / 4) of Proposition 1 in both directions, with its location.
        'rise': sections where the condition model's total rate is above the age model's (the age model is
        the smaller model B); 'fall': sections where it is below (the condition model is B)."""
        n = self.params.loss.units_per_section
        best = {"rise": (0.0, None, None), "fall": (0.0, None, None)}
        for k in range(N_PERIODS):
            dS = self.cond_rates(phys, k).h.sum(axis=0) - self.ref_rates(k).h.sum(axis=0)
            for key, v in (("rise", np.maximum(dS, 0.0)), ("fall", np.maximum(-dS, 0.0))):
                s = 1.0 - np.exp(-PERIOD_YEARS * v / n)
                i = int(np.argmax(s))
                if s[i] > best[key][0]:
                    best[key] = (float(s[i]), T_LABELS[k], i + 1)
        return {key: {"value": v, "t": t, "section": sec} for key, (v, t, sec) in best.items()}

    def one_sided(self, phys: PhysicsResult, k):
        """Does Proposition 1 apply directly?  Compare each section's four cause rates and severity score with
        the age model's: 'all above' if every section is at or above in all five, 'all below' if at or below."""
        c, a = self.cond_rates(phys, k), self.ref_rates(k)
        tol = 1e-12
        above = np.all(c.h >= a.h - tol, axis=0) & (c.zeta >= a.zeta - tol)
        below = np.all(c.h <= a.h + tol, axis=0) & (c.zeta <= a.zeta + tol)
        status = "all above" if above.all() else ("all below" if below.all() else "mixed")
        return {"status": status, "n_above": int(np.sum(above & ~below)), "n_below": int(np.sum(below & ~above)),
                "n_equal": int(np.sum(above & below)), "n_mixed": int(np.sum(~above & ~below))}


# ------------------------------------------------------------------------------- v7: fleet-fitted tariffs
FLEET_DUTIES = ("FCR", "Arbitrage", "Combined")


def concat_phys(results, name="Fleet"):
    """The sections of several plants side by side as one PhysicsResult (the insurer's fleet)."""
    cat = lambda a, ax: np.concatenate([getattr(r, a) for r in results], axis=ax)
    return PhysicsResult(Scenario(name, duty=name), cat("q", 1), cat("r", 1), cat("H_bat", 1), cat("H_pcs", 1),
                         results[0].T_hum, cat("T_heat", 1), cat("T_max", 1), cat("m", 2),
                         sum(r.replaced for r in results), efc_day=float(np.mean([r.efc_day for r in results])),
                         age_bat=cat("age_bat", 1), age_pcs=cat("age_pcs", 1))


def fit_fleet_tariffs(eng: Engine, fleet: dict, weights=None):
    """Age tariff and class factors that an insurer would fit to the claims of a mixed fleet with unlimited data.

    Age tariff (Poisson GLM on age, balance property): in each period the cause rates are the fleet means of the
    section-model rates, and the severity-tier mix is the claim-weighted fleet mean.  Class tariff: the age
    tariff times one factor per duty, set so that the expected claims of the duty over the eight years equal
    those of the section model.  weights: share of each duty in the fleet (default equal)."""
    duties = list(fleet)
    wts = weights or {d: 1.0 / len(duties) for d in duties}
    n = eng.params.loss.units_per_section
    S = eng.params.plant.n_sections
    eng.age_tab, eng.kappa_fit = None, None
    tab, N = [], {d: np.zeros(N_PERIODS) for d in duties}
    for k in range(N_PERIODS):
        R = {d: eng.cond_rates(fleet[d], k) for d in duties}
        hbar = sum(wts[d] * R[d].h.mean(axis=1) for d in duties)
        num = sum(wts[d] * (R[d].p_u[:, None] * R[d].tier_w).mean(axis=0) for d in duties)
        tw = num / num.sum()
        tab.append(rates_from_h(np.repeat(hbar[:, None], S, axis=1), np.repeat(tw[None], S, axis=0), eng.params))
        for d in duties:
            N[d][k] = n * R[d].p_u.sum()
    eng.age_tab = tab
    kappa = {}
    for d in duties:
        kap = 1.0
        for _ in range(50):
            Nc = sum(n * rates_from_h(kap * r.h, r.tier_w, eng.params).p_u.sum() for r in tab)
            kap *= N[d].sum() / Nc
        kappa[d] = float(kap)
    eng.kappa_fit = kappa
    return eng


def make_fleet_engine(params: Params, inputs: Inputs, fleet: dict = None, exante=True, weights=None):
    """[v7] Engine whose reference path is the fleet mean of the three duties and whose age and class tariffs
    are fitted to that fleet.  Returns (engine, fleet)."""
    fleet = fleet or {d: simulate(SCENARIOS[d], params, inputs) for d in FLEET_DUTIES}
    eng = Engine(params, make_severity(params), make_shock(params), concat_phys(list(fleet.values())), exante=exante)
    return fit_fleet_tariffs(eng, fleet, weights), fleet


def annual(eng: Engine, pair):
    """Policy year from two half-year PeriodRates under one common annual shock."""
    first, second = [eng.summarize(r, keep_C=True) for r in pair]
    a, b = first["_C"], second["_C"]
    C = np.zeros((max(len(a), len(b)), a.shape[1]), dtype=complex)
    C[:len(a)] += a
    C[:len(b)] += b
    r = risk_from_pmf(mix_over_shock(C, eng.shock, eng.sev.grid.n), eng.sev.grid, eng.params)
    return {"EL": r.EL, "VaR": r.VaR, "R": r.CVaR, "premium": r.premium,
            "EL_analytic": first["EL_analytic"] + second["EL_analytic"],
            "claims": first["claims_per_period"] + second["claims_per_period"],
            "claims_by_cause": (np.add(first["claims_by_cause"], second["claims_by_cause"])).tolist()}


def make_engine(params: Params, inputs: Inputs, ref: PhysicsResult = None):
    ref = ref or simulate(SCENARIOS["Reference"], params, inputs)
    return Engine(params, make_severity(params), make_shock(params), ref)


def phys_summary(phys: PhysicsResult):
    return {"capacity": (1 - phys.q[:N_PERIODS].mean(axis=1)).tolist(),
            "Hbat": phys.H_bat[:N_PERIODS].mean(axis=1).tolist(),
            "Hpcs": phys.H_pcs[:N_PERIODS].mean(axis=1).tolist(),
            "r": phys.r[:N_PERIODS].mean(axis=1).tolist(),
            "replaced": phys.replaced.tolist(),
            "T_max_plant": phys.T_max.max(axis=1).tolist(),
            "T_heat_mean": phys.T_heat.mean(axis=1).tolist(),
            "T_hum": phys.T_hum.tolist(),
            "efc_per_day": phys.efc_day}


# --------------------------------------------------------------------------------------------- sweeps
def anchor_sweep(eng: Engine, phys_by_duty, taus, k=N_PERIODS - 1):
    """Reduced model of Appendix C-B: the reference path moves from the FCR path (tau = 0) to the combined
    path (tau = 1); physics is not rerun.  Returns the largest absolute gap to the age model among duties."""
    f, c = phys_by_duty["FCR"], phys_by_duty["Combined"]
    out = []
    for tau in taus:
        Href = ((1 - tau) * f.H_bat[k].mean() + tau * c.H_bat[k].mean(),
                (1 - tau) * f.H_pcs[k].mean() + tau * c.H_pcs[k].mean(),
                (1 - tau) * f.T_max[k].mean() + tau * c.T_max[k].mean())
        Ra = eng.summarize(eng.ref_rates(k, Href=Href))["R"]
        gaps = {}
        for d in DUTIES:
            Rc = eng.summarize(eng.cond_rates(phys_by_duty[d], k, Href=Href))["R"]
            gaps[d] = 100 * (Rc - Ra) / Ra
        out.append({"tau": float(tau), "gaps": gaps, "worst": max(abs(v) for v in gaps.values())})
    return out


ROBUST_GROUPS = ["g_abs_bat", "g_abs_pcs", "g_rel", "alpha", "beta", "delta", "p_tot0", "outage_mean",
                 "shock_sigma", "exposure_coefs", "tier_mults"]
# names as in ASSUMPTIONS.md, A27
ROBUST_LABELS = {"g_abs_bat": "γ_abs,bat", "g_abs_pcs": "γ_abs,pcs", "g_rel": "γ_rel (both)",
                 "alpha": "α (all causes)", "beta": "β (all causes)", "delta": "δ (battery, PCS)",
                 "p_tot0": "p_tot,0 (all causes)", "outage_mean": "outage mean and sd", "shock_sigma": "shock σ",
                 "exposure_coefs": "exposure coefficients (0.8, 0.15, 0.12)",
                 "tier_mults": "tier multipliers (ρ_r − 1, δ_r − 1)"}
ROBUST_GAPS = ["FCR_age", "Arbitrage_age", "Combined_age", "Combined_class"]


def perturbed_params(p: Params, f):
    hz, lp = p.hazard, p.loss
    hz2 = replace(hz,
                  g_abs=(hz.g_abs[0] * f["g_abs_bat"], hz.g_abs[1] * f["g_abs_pcs"]),
                  g_rel=tuple(x * f["g_rel"] for x in hz.g_rel),
                  alpha=tuple(x * f["alpha"] for x in hz.alpha),
                  beta=tuple(x * f["beta"] for x in hz.beta),
                  delta=tuple(x * f["delta"] for x in hz.delta),
                  g_coef=hz.g_coef * f["exposure_coefs"], hum_coef=hz.hum_coef * f["exposure_coefs"],
                  heat_coef=hz.heat_coef * f["exposure_coefs"])
    lp2 = replace(lp, p_tot0=tuple(x * f["p_tot0"] for x in lp.p_tot0),
                  outage_mean_h=lp.outage_mean_h * f["outage_mean"],
                  outage_sd_h=lp.outage_sd_h * f["outage_mean"],
                  shock_sigma=lp.shock_sigma * f["shock_sigma"],
                  tier_tot_mult=tuple(1.0 + (x - 1.0) * f["tier_mults"] for x in lp.tier_tot_mult),
                  tier_out_mult=tuple(1.0 + (x - 1.0) * f["tier_mults"] for x in lp.tier_out_mult))
    return replace(p, hazard=hz2, loss=lp2)


def robustness(eng: Engine, phys_by_duty, n_runs=64, k=N_PERIODS - 1):
    """64 runs with eleven input groups each scaled by an independent factor in [0.6, 1.4] (Latin hypercube).
    The tier group scales the excess of the tier multipliers above one.  Physics is not rerun (the perturbed
    inputs act on the hazard and loss layers only)."""
    rng = np.random.default_rng(eng.params.seed + 64)
    G = len(ROBUST_GROUPS)
    lhs = (np.argsort(rng.uniform(size=(G, n_runs)), axis=1).T + rng.uniform(size=(n_runs, G))) / n_runs
    facs = 0.6 + 0.8 * lhs
    rows = []
    for run in range(n_runs):
        f = dict(zip(ROBUST_GROUPS, facs[run]))
        p2 = perturbed_params(eng.params, f)
        e2 = Engine(p2, make_severity(p2), make_shock(p2), eng.ref)
        sa_ = e2.summarize(e2.ref_rates(k))
        Ra = sa_["R"]
        scl = {d: e2.summarize(e2.ref_rates(k, kappa=p2.hazard.kappa[d])) for d in DUTIES}
        Rcl = scl["Combined"]["R"]
        row = {"factors": {g: float(v) for g, v in f.items()}}
        for d in DUTIES:
            sc_ = e2.summarize(e2.cond_rates(phys_by_duty[d], k))
            Rc = sc_["R"]
            row[d + "_EL_age_vs_cond"] = 100 * (sc_["EL"] - sa_["EL"]) / sc_["EL"]
            row[d + "_EL_class_vs_cond"] = 100 * (sc_["EL"] - scl[d]["EL"]) / sc_["EL"]
            row[d + "_age"] = 100 * (Rc - Ra) / Ra
            row[d + "_age_vs_cond"] = 100 * (Rc - Ra) / Rc          # gap on the condition-model base
            if d == "Combined":
                row["Combined_class"] = 100 * (Rc - Rcl) / Rcl
                row["Combined_class_vs_cond"] = 100 * (Rc - Rcl) / Rc
        if "Arb+Reactive" in phys_by_duty:     # reactive-power change against arbitrage only (unit model)
            sa = e2.summarize(e2.cond_rates(phys_by_duty["Arbitrage"], k))
            sr = e2.summarize(e2.cond_rates(phys_by_duty["Arb+Reactive"], k))
            row["reactive_change_pct"] = {key: 100 * (sr[key] / sa[key] - 1) for key in ("EL", "premium", "R")}
        rows.append(row)
    return rows


def gap_decomposition(eng: Engine, phys_by_name, cases, k=N_PERIODS - 1):
    """Split the year-8 gaps into the part from failure rates alone and the rest (severity tier).

    'as computed': condition model with its own severity tier (SPARC).  'rates only': condition-model rates
    with the comparator's tier weights, so that the two models differ only in the failure rates.  The age
    and class models share the reference-state tier, so one 'rates only' run serves both gaps."""
    out = {}
    age = eng.ref_rates(k)
    Ra = eng.summarize(age)["R"]
    for name, duty in cases:
        cr = eng.cond_rates(phys_by_name[name], k)
        Rc = eng.summarize(cr)["R"]
        cr_rates_only = replace(cr, tier_w=age.tier_w.copy(), zeta=age.zeta.copy())
        Rc_r = eng.summarize(cr_rates_only)["R"]
        Rcl = eng.summarize(eng.ref_rates(k, kappa=eng.params.hazard.kappa[duty]))["R"]
        out[name] = {"comparator_class": duty,
                     "gap_age_pct": {"as_computed": 100 * (Rc / Ra - 1), "rates_only": 100 * (Rc_r / Ra - 1)},
                     "gap_class_pct": {"as_computed": 100 * (Rc / Rcl - 1), "rates_only": 100 * (Rc_r / Rcl - 1)},
                     "expected_tiers": {"condition": cr.tier_w.sum(axis=0).tolist(), "comparator": age.tier_w.sum(axis=0).tolist()}}
        for g in ("gap_age_pct", "gap_class_pct"):
            v = out[name][g]
            v["from_severity_tier"] = v["as_computed"] - v["rates_only"]
    return out


def sensitivity_ranking(rows, gaps=None):
    """Per input group and gap: Spearman rank correlation of the factor with the gap, and the share of the
    gap's variance explained by the group, estimated by the squared standardized regression coefficient of
    a linear regression of the gap on the log-factors of all groups (R^2 of that regression given too)."""
    from scipy import stats
    X = np.log(np.array([[r["factors"][g] for g in ROBUST_GROUPS] for r in rows]))
    out = {}
    for gap in (gaps or ROBUST_GAPS):
        y = np.array([r[gap] for r in rows])
        A = np.column_stack([np.ones(len(y)), X])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        r2 = 1 - resid.var() / y.var()
        src = coef[1:] * X.std(axis=0) / y.std()
        groups = {}
        for j, g in enumerate(ROBUST_GROUPS):
            rho, pval = stats.spearmanr(X[:, j], y)
            groups[ROBUST_LABELS[g]] = {"spearman": float(rho), "p_value": float(pval),
                                        "variance_share": float(src[j] ** 2), "src": float(src[j])}
        ranking = sorted(groups, key=lambda k: -groups[k]["variance_share"])
        out[gap] = {"groups": groups, "ranking_by_variance_share": ranking, "linear_R2": float(r2)}
    return out


def reactive_sweep(eng: Engine, params: Params, inputs: Inputs, cases=((0.33, 9.0), (0.6, 9.0), (0.9, 9.0), (0.9, 4.5)),
                   k=N_PERIODS - 1):
    """Reactive power on the arbitrage plant from year 4: year-8 H_pcs and changes against arbitrage only."""
    base_ph = simulate(SCENARIOS["Arbitrage"], params, inputs)
    b = eng.summarize(eng.cond_rates(base_ph, k))
    out = {"_baseline": {"H_pcs": float(base_ph.H_pcs[k].mean()), "EL": b["EL"], "premium": b["premium"], "R": b["R"]}}
    for q, hrs in cases:
        sc = Scenario(f"Arb+Q{q}x{hrs}h", duty="Arbitrage", overlay="reactive", q_pu=q, q_hours_per_day=hrs)
        ph = simulate(sc, params, inputs)
        c = eng.summarize(eng.cond_rates(ph, k))
        out[f"Q={q:g} p.u., {hrs:g} h/day"] = {
            "q_pu": q, "hours_per_day": hrs, "power_factor_at_full_P": float(1 / np.sqrt(1 + q ** 2)),
            "H_pcs_y8": float(ph.H_pcs[k].mean()), "H_bat_y8": float(ph.H_bat[k].mean()),
            "EL": c["EL"], "premium": c["premium"], "R": c["R"],
            "EL_change_pct": 100 * (c["EL"] / b["EL"] - 1), "premium_change_pct": 100 * (c["premium"] / b["premium"] - 1),
            "R_change_pct": 100 * (c["R"] / b["R"] - 1)}
    return out


def deductible_engine(eng: Engine, d):
    """The same engine with a per-claim deductible d (kEUR) on every claim of every model."""
    if d <= 0:
        return eng
    return replace(eng, sev=apply_deductible(eng.sev, d))


def paying_shares(rates, sev: Severity, n_units):
    """Cause shares of the claims that still pay: by expected number and by expected amount."""
    cnt = n_units * rates.p_u[None, :] * rates.w * np.einsum("sr,cr->cs", rates.tier_w, sev.p_pay)
    amt = n_units * rates.p_u[None, :] * rates.w * np.einsum("sr,cr->cs", rates.tier_w, sev.mean)
    c, a_ = cnt.sum(axis=1), amt.sum(axis=1)
    return (c / c.sum()).tolist(), (a_ / a_.sum()).tolist(), float(c.sum())


def deductible_sensitivity(eng: Engine, phys, ds=(0.0, 10.0, 25.0, 50.0), k=N_PERIODS - 1):
    """Year-8 condition-model EL, R and premium under a per-claim deductible, gaps to the age and class models
    with the same deductible, cause shares of paying claims, and the reactive-power change vs arbitrage."""
    from .params import CAUSES
    out = {}
    n = eng.params.loss.units_per_section
    for d in ds:
        e = deductible_engine(eng, d)
        Ra = e.summarize(e.ref_rates(k))["R"]
        row = {}
        for name, duty in (("FCR", "FCR"), ("Arbitrage", "Arbitrage"), ("Combined", "Combined"), ("Arb+Reactive", "Arbitrage")):
            rates = e.cond_rates(phys[name], k)
            s = e.summarize(rates)
            Rcl = e.summarize(e.ref_rates(k, kappa=e.params.hazard.kappa[duty]))["R"]
            sc, sl, npay = paying_shares(rates, e.sev, n)
            row[name] = {"EL": s["EL"], "R": s["R"], "premium": s["premium"],
                         "gap_age_pct": 100 * (s["R"] / Ra - 1), "gap_class_pct": 100 * (s["R"] / Rcl - 1),
                         "class_model": duty,
                         "paying_claims_per_period": npay * e.shock.mean,
                         "cause_shares_count": dict(zip(CAUSES, sc)), "cause_shares_loss": dict(zip(CAUSES, sl))}
        row["reactive_change_pct"] = {key: 100 * (row["Arb+Reactive"][key] / row["Arbitrage"][key] - 1)
                                      for key in ("EL", "premium", "R")}
        out[f"{d:g}"] = row
    return out


def effective_age_class(eng: Engine, phys, k=N_PERIODS - 1):
    """Year-8 gaps of the condition model to the effective-age class model (battery and PCS at h0(kappa a))."""
    Ra = eng.summarize(eng.ref_rates(k))["R"]
    out = {}
    for d in DUTIES:
        kap = eng.params.hazard.kappa[d]
        Rc = eng.summarize(eng.cond_rates(phys[d], k))["R"]
        Re = eng.summarize(eng.ref_rates(k, kappa=kap, effective_age=True))["R"]
        Rm = eng.summarize(eng.ref_rates(k, kappa=kap))["R"]
        out[d] = {"kappa": kap, "R_effective_age_class": Re, "R_multiplicative_class": Rm, "R_age": Ra, "R_condition": Rc,
                  "gap_to_effective_age_class_pct": 100 * (Rc / Re - 1),
                  "gap_to_multiplicative_class_pct": 100 * (Rc / Rm - 1)}
    return out


# --------------------------------------------------------------------------------------------- section-level PCS
def section_pcs_severity(eng: Engine, d=0.0):
    """Claim sizes of a converter claim on the whole section: insured PCS value 4x the unit value and lost
    revenue at the full section power (a one-unit-per-section view of the same severity table)."""
    lp = eng.params.loss
    p_sec = replace(eng.params, loss=replace(lp, units_per_section=1, deductible_keur=0.0))
    sev = make_severity(p_sec, eng.sev.grid)
    return apply_deductible(sev, d)


def section_pcs_summary(eng: Engine, rates, sev_unit: Severity, sev_sec: Severity):
    """Loss distribution with section-level converter claims.

    Per section: one PCS claim process with probability 1 - exp(-dt h_pcs) and the section-level PCS severity;
    battery, controls and BOS in the four quarter-section units with their own total rate (unit probability
    1 - (1 - p_f')^(1/4), p_f' = 1 - exp(-dt (h_bat + h_ctrl + h_bos))) and cause weights.  Given the shock, the
    PCS process and the units are independent; the probability of at least one claim in a section is still
    1 - exp(-dt sum_c h_c).  The common shock multiplies both claim probabilities."""
    from .params import CAUSES
    n = eng.params.loss.units_per_section
    h = rates.h
    others = [0, 2, 3]
    S3 = h[others].sum(axis=0)
    pu3 = 1.0 - np.exp(-PERIOD_YEARS * S3 / n)          # = 1 - (1 - p_f')^(1/n)
    w4 = np.zeros_like(h)
    w4[others] = h[others] / S3[None]
    p_pcs = 1.0 - np.exp(-PERIOD_YEARS * h[1])
    wp = np.zeros_like(h)
    wp[1] = 1.0
    cf_u = section_cf(w4, rates.tier_w, sev_unit)
    cf_p = section_cf(wp, rates.tier_w, sev_sec)
    C1 = log_coeffs(pu3, cf_u, n, eng.zmax)
    C2 = log_coeffs(p_pcs, cf_p, 1, eng.zmax)
    K = max(len(C1), len(C2))
    C = np.zeros((K, C1.shape[1]), dtype=complex)
    C[:len(C1)] += C1
    C[:len(C2)] += C2
    pmf = mix_over_shock(C, eng.shock, eng.sev.grid.n)
    r = risk_from_pmf(pmf, eng.sev.grid, eng.params)
    tw = rates.tier_w
    cnt = n * pu3[None, :] * w4 * np.einsum("sr,cr->cs", tw, sev_unit.p_pay)
    amt = n * pu3[None, :] * w4 * np.einsum("sr,cr->cs", tw, sev_unit.mean)
    cnt[1] = p_pcs * (tw @ sev_sec.p_pay[1])
    amt[1] = p_pcs * (tw @ sev_sec.mean[1])
    c, a_ = cnt.sum(axis=1), amt.sum(axis=1)
    el_an = eng.shock.mean * a_.sum()
    return {"EL": r.EL, "R": r.CVaR, "premium": r.premium, "EL_analytic": float(el_an),
            "paying_claims_per_period": float(c.sum() * eng.shock.mean),
            "cause_shares_count": dict(zip(CAUSES, (c / c.sum()).tolist())),
            "cause_shares_loss": dict(zip(CAUSES, (a_ / a_.sum()).tolist()))}


def deductible_sensitivity_section_pcs(eng: Engine, phys, ds=(0.0, 10.0, 25.0, 50.0), k=N_PERIODS - 1):
    """As deductible_sensitivity, with converter claims on the whole section (all models)."""
    out = {}
    for d in ds:
        su = apply_deductible(eng.sev, d)
        ss = section_pcs_severity(eng, d)
        Ra = section_pcs_summary(eng, eng.ref_rates(k), su, ss)["R"]
        row = {}
        for name, duty in (("FCR", "FCR"), ("Arbitrage", "Arbitrage"), ("Combined", "Combined"), ("Arb+Reactive", "Arbitrage")):
            s = section_pcs_summary(eng, eng.cond_rates(phys[name], k), su, ss)
            Rcl = section_pcs_summary(eng, eng.ref_rates(k, kappa=eng.params.hazard.kappa[duty]), su, ss)["R"]
            s.update({"gap_age_pct": 100 * (s["R"] / Ra - 1), "gap_class_pct": 100 * (s["R"] / Rcl - 1),
                      "class_model": duty})
            row[name] = s
        row["reactive_change_pct"] = {key: 100 * (row["Arb+Reactive"][key] / row["Arbitrage"][key] - 1)
                                      for key in ("EL", "premium", "R")}
        out[f"{d:g}"] = row
    return out


def reactive_one_at_a_time(eng: Engine, params: Params, inputs: Inputs, phys, k=N_PERIODS - 1):
    """Year-8 reactive-power change (0.9 p.u., 9 h/day from year 4) against arbitrage only, with one converter
    input changed at a time: the damage exponent nu (physics rerun, including the neutral reference run) with
    E_pcs held fixed and with E_pcs re-fitted to the duty H_pcs targets; and gamma_abs,pcs (hazard layer)."""
    from . import calibrate

    def change(e, ph_a, ph_r):
        sa, sr = e.summarize(e.cond_rates(ph_a, k)), e.summarize(e.cond_rates(ph_r, k))
        return {"H_pcs_arbitrage": float(ph_a.H_pcs[k].mean()), "H_pcs_reactive": float(ph_r.H_pcs[k].mean()),
                "EL_change_pct": 100 * (sr["EL"] / sa["EL"] - 1),
                "premium_change_pct": 100 * (sr["premium"] / sa["premium"] - 1),
                "R_change_pct": 100 * (sr["R"] / sa["R"] - 1)}

    out = {"base": dict(change(eng, phys["Arbitrage"], phys["Arb+Reactive"]), nu=params.aging.nu,
                        gamma_abs_pcs=params.hazard.g_abs[1], E_pcs_J_per_mol=params.aging.E_pcs)}
    for nu in (1.5, 2.5):
        for refit in (False, True):
            p2 = replace(params, aging=replace(params.aging, nu=nu))
            if refit:
                p2 = replace(p2, aging=replace(p2.aging, E_pcs=calibrate.pcs(p2, inputs, verbose=False)))
            e2 = make_engine(p2, inputs)
            ph_a = simulate(SCENARIOS["Arbitrage"], p2, inputs)
            ph_r = simulate(SCENARIOS["Arb+Reactive"], p2, inputs)
            key = f"nu={nu:g}, " + ("E_pcs re-fitted" if refit else "E_pcs fixed")
            out[key] = dict(change(e2, ph_a, ph_r), nu=nu, E_pcs_J_per_mol=p2.aging.E_pcs)
            if refit and p2.aging.E_pcs < 1e3:
                out[key]["_note"] = ("re-fit at its lower bound E_pcs ~ 0: the duty H_pcs target cannot be met with "
                                     "this exponent (arbitrage H_pcs stays below it)")
    for g in (1.6, 3.2):
        p2 = replace(params, hazard=replace(params.hazard, g_abs=(params.hazard.g_abs[0], g)))
        e2 = replace(eng, params=p2)
        out[f"gamma_abs_pcs={g:g}"] = dict(change(e2, phys["Arbitrage"], phys["Arb+Reactive"]), gamma_abs_pcs=g)
    return out
