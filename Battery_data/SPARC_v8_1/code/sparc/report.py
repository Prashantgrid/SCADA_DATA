"""Run every experiment and assemble results/sparc_results.json (the series read by figures/make_figures.py) and
results/tables.json (core simulation tables, with further comparisons in renewal.py and check_revision.py)."""
import json
import time
import numpy as np

from . import inputs as inp_mod

from .params import Params, N_PERIODS, DUTIES, CAUSES, v6_params
from .physics import Inputs, simulate
from .loss import risk_from_pmf
from .experiments import (SCENARIOS, T_LABELS, make_engine, phys_summary, anchor_sweep, robustness,
                          gap_decomposition, sensitivity_ranking, reactive_sweep, ROBUST_GROUPS, ROBUST_LABELS, ROBUST_GAPS,
                          deductible_sensitivity, effective_age_class, deductible_sensitivity_section_pcs,
                          paying_shares, reactive_one_at_a_time)

Y8 = N_PERIODS - 1     # index of the period at year 8


def _r(x, n=4):
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), n)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def run_everything(params: Params = None, robustness_runs=64, verbose=True):
    t0 = time.time()
    params = params or v6_params()
    log = (lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)) if verbose else (lambda *a: None)
    inputs = Inputs(params)
    log("physics: reference run")
    eng = make_engine(params, inputs)
    phys = {"Reference": eng.ref}
    for name, sc in SCENARIOS.items():
        if name == "Reference":
            continue
        phys[name] = simulate(sc, params, inputs)
    log(f"physics: {len(phys)} runs done")

    age = eng.run_ref(keep_C=True)
    cls = {d: eng.run_ref(kappa=params.hazard.kappa[d]) for d in DUTIES}
    cond = {}
    for name in phys:
        if name == "Reference":
            continue
        cond[name] = eng.run_cond(phys[name], keep_C=name in DUTIES)
    log("loss layer: all scenarios x 16 periods x (condition, age, class) done")
    one_year = {d: eng.one_year(cond[d]) for d in DUTIES}
    one_year_age = eng.one_year(age)
    log("one-year losses done")
    taus = np.linspace(0, 1, 15)
    anchor = anchor_sweep(eng, phys, taus)
    log("anchor sweep done")
    robust = robustness(eng, phys, n_runs=robustness_runs) if robustness_runs else []
    log(f"robustness: {len(robust)} runs done")
    thinning = {name: eng.max_thinning_share(phys[name]) for name in cond}
    small = {name: eng.small_term(phys[name]) for name in cond}
    one_sided = {d: {T_LABELS[k]: eng.one_sided(phys[d], k) for k in range(N_PERIODS)} for d in DUTIES}
    log("proposition small-term check done")
    decomp = gap_decomposition(eng, phys, [("FCR", "FCR"), ("Arbitrage", "Arbitrage"), ("Combined", "Combined"),
                                           ("Defect-NoAction", "Combined"), ("Arb+Reactive", "Arbitrage")])
    log("gap decomposition done")
    rsweep = reactive_sweep(eng, params, inputs)
    log("reactive-power sweep done")
    deduct = deductible_sensitivity(eng, phys)
    eff_age = effective_age_class(eng, phys)
    deduct_sec = deductible_sensitivity_section_pcs(eng, phys)
    log("deductible sensitivity (unit and section-level PCS claims) and effective-age class model done")
    react_oat = reactive_one_at_a_time(eng, params, inputs, phys)
    log("reactive one-at-a-time (nu, gamma_abs,pcs) done")
    return {"params": params, "eng": eng, "phys": phys, "age": age, "cls": cls, "cond": cond,
            "one_year": one_year, "one_year_age": one_year_age, "anchor": anchor, "robust": robust,
            "thinning": thinning, "decomp": decomp, "rsweep": rsweep, "deduct": deduct, "deduct_sec": deduct_sec, "react_oat": react_oat, "eff_age": eff_age, "small": small, "one_sided": one_sided, "inputs": inputs, "seconds": time.time() - t0}


GAP_SCALAR_KEYS = {"gap_age_pct", "gap_class_pct", "gap_to_effective_age_class_pct", "gap_to_multiplicative_class_pct",
                   "gap_age_noaction_peak_pct", "gap_age_noaction_y8_pct", "gap_age_healthy_y8_pct",
                   "gap_age_replaced_y8_pct", "gap_class_corrective_pct", "gap_class_noaction_y8_pct",
                   "gap_class_preventive_pct", "EL_gap_age_pct", "EL_gap_class_pct"}


def vs_cond(g_pct):
    """Gap on the condition-model base: (X_cond - X_model)/X_cond = g/(1+g), from g = X_cond/X_model - 1 (in %)."""
    return 100.0 * g_pct / (100.0 + g_pct)


def add_vs_cond(obj):
    """Add a '<key>_vs_cond' entry next to every gap of the form X_cond/X_model - 1 (in %), recursively.
    New keys only; existing keys are untouched."""
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            v = obj[k]
            if k in GAP_SCALAR_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool):
                obj[k + "_vs_cond"] = vs_cond(v)
            elif k in ("gap_age_pct", "gap_class_pct") and isinstance(v, dict) and "as_computed" in v:
                a, ro = vs_cond(v["as_computed"]), vs_cond(v["rates_only"])
                obj[k + "_vs_cond"] = {"as_computed": a, "rates_only": ro, "from_severity_tier": a - ro}
            elif isinstance(v, (dict, list)):
                add_vs_cond(v)
    elif isinstance(obj, list):
        for v in obj:
            add_vs_cond(v)
    return obj


def series(res, key):
    return [x[key] for x in res]


def build_results_json(R):
    p, cond, age, cls, phys = R["params"], R["cond"], R["age"], R["cls"], R["phys"]
    Rb = np.array(series(age, "R"))

    def dRb(name):
        return (np.array(series(cond[name], "R")) - Rb).tolist()

    def summ(name, key):
        return phys_summary(phys[name])[key]

    out = {"_note": ("Generated by run_all.py (open SPARC reference implementation); read by "
                     "figures/make_figures.py. Money in kEUR, six-month values unless stated."),
           "condition_time_convention": ("Series are indexed by period k = 1..16 with label t = 0.5k; the period "
                                         "covers ages [0.5(k-1), 0.5k]. Premium, EL, R, VaR and the cause shares "
                                         "refer to that period. Condition series (Hbat, Hpcs, capacity Q) are the "
                                         "state at the START of period k, i.e. at age 0.5(k-1) = t - 0.5; this is "
                                         "the state used to price the period. 'Year 8' condition values are "
                                         "therefore at age 7.5."),
           "t": T_LABELS}
    out["duty"] = {"premium": {d: series(cond[d], "premium") for d in DUTIES},
                   "dRb": {d: dRb(d) for d in DUTIES},
                   "dRc": {d: (np.array(series(cond[d], "R")) - np.array(series(cls[d], "R"))).tolist() for d in DUTIES},
                   "Hbat": {d: summ(d, "Hbat") for d in DUTIES},
                   "Hpcs": {d: summ(d, "Hpcs") for d in DUTIES},
                   "_src": "sparc.report: condition model vs age model (dRb) and class model (dRc), kEUR"}
    out["R_blind"] = Rb.tolist()
    oy = {d: {"VaR": [x["VaR"] for x in R["one_year"][d]], "CVaR": [x["CVaR"] for x in R["one_year"][d]]}
          for d in DUTIES}
    oy["policy_year"] = list(range(1, N_PERIODS // 2 + 1))
    oy["_src"] = "sparc.experiments.Engine.one_year (two periods under a common annual shock)"
    out["one_year"] = oy
    sh = np.array(series(cond["Combined"], "shares"))
    out["cause_share_combined"] = {c: sh[:, i].tolist() for i, c in enumerate(CAUSES)}
    out["cause_share_combined"]["_src"] = "expected number of claims by cause / total (counted by number)"
    out["maintenance"] = {"premium": {"None": series(cond["Combined"], "premium"),
                                      "Preventive": series(cond["Preventive"], "premium"),
                                      "Corrective": series(cond["Corrective"], "premium")},
                          "dRb": {"None": dRb("Combined"), "Preventive": dRb("Preventive"), "Corrective": dRb("Corrective")},
                          "_src": "combined duty, baseline climate"}
    out["badlot"] = {"premium": {"Healthy": series(cond["Combined"], "premium"),
                                 "NoAction": series(cond["Defect-NoAction"], "premium"),
                                 "ConditionBased": series(cond["Defect-Replaced"], "premium")},
                     "Rcond": {"Healthy": series(cond["Combined"], "R"),
                               "NoAction": series(cond["Defect-NoAction"], "R"),
                               "ConditionBased": series(cond["Defect-Replaced"], "R")},
                     "dRb": {"Healthy": dRb("Combined"), "NoAction": dRb("Defect-NoAction"),
                             "ConditionBased": dRb("Defect-Replaced")},
                     "_src": "combined duty; defect lot of 8 sections"}
    out["climate"] = {"Q": {"Baseline": (100 * np.array(summ("Combined", "capacity"))).tolist(),
                            "Trend2C": (100 * np.array(summ("Trend", "capacity"))).tolist(),
                            "Heatwave8C": (100 * np.array(summ("Heatwave", "capacity"))).tolist()},
                      "dRb": {"Baseline": dRb("Combined"), "Trend2C": dRb("Trend"), "Heatwave8C": dRb("Heatwave")},
                      "heatwave_epochs_end": list(p.events.heatwave_end_y),
                      "_note_epochs": ("Each heatwave lies inside the period that ends at the listed time; its "
                                       "exposure raises that period, and its extra wear shows in the capacity "
                                       "from the next period on (capacity is at the start of each period)."),
                      "_src": "combined duty"}
    out["thermal"] = {"Rcond": {"Baseline": series(cond["Heatwave"], "R"),
                                "Enhanced": series(cond["Heatwave+Enhanced"], "R"),
                                "HighPerf": series(cond["Heatwave+HighPerf"], "R")},
                      "_src": "combined duty, heatwave climate, three cooling levels"}
    out["overlay"] = {"premium": {"Stayed": series(cond["Arbitrage"], "premium"),
                                  "Reactive": series(cond["Arb+Reactive"], "premium"),
                                  "FCR": series(cond["Arb+FCR"], "premium")},
                      "Rcond": {"Stayed": series(cond["Arbitrage"], "R"),
                                "Reactive": series(cond["Arb+Reactive"], "R"),
                                "FCR": series(cond["Arb+FCR"], "R")},
                      "Hpcs": {"Stayed": summ("Arbitrage", "Hpcs"), "Reactive": summ("Arb+Reactive", "Hpcs"),
                               "FCR": summ("Arb+FCR", "Hpcs")},
                      "Hbat": {"Stayed": summ("Arbitrage", "Hbat"), "Reactive": summ("Arb+Reactive", "Hbat"),
                               "FCR": summ("Arb+FCR", "Hbat")},
                      "service_start": p.events.service_start_y,
                      "_src": "arbitrage plant; reactive power or FCR added from year 4"}
    # field layout (combined, year 8 = start of period 16)
    cb = phys["Combined"]
    cap8 = 100 * (1 - cb.q[Y8])
    G = p.plant
    out["field"] = {"capacity_pct": cap8.reshape(G.grid_rows, G.grid_cols).tolist(),
                    "scatter_offset_K_capacity_pct": [[float(o), float(c)] for o, c in zip(cb.offsets, cap8)]}
    widths = [0.9, 1.5, 2.25, 3.0]
    names = ["Combined", "Aisle1.5", "Aisle2.25", "Aisle3.0"]
    caps = [100 * (1 - phys[n].q[Y8]) for n in names]
    out["field"]["spacing"] = {"best": [float(c.max()) for c in caps], "gap_m": widths,
                               "mean": [float(c.mean()) for c in caps], "worst": [float(c.min()) for c in caps]}
    out["field"]["_src"] = "combined duty, capacity of each container at year 8"
    syn = synthesis(R)
    out["synthesis_premium_change_pct"] = {"_src": "sparc.report.synthesis (year 8, vs own baseline)",
                                           "rows": [[n, b, v["premium"]] for n, b, v in syn]}
    # gaps on the condition-model base, (X_cond - X_model)/X_cond in %, for the series used by the figures
    def pct_vs_cond(c_list, m_list, key):
        c, m = np.array(series(c_list, key)), np.array(series(m_list, key))
        return (100 * (c - m) / c).tolist()
    out["duty"]["gap_age_pct_vs_cond"] = {d: pct_vs_cond(cond[d], age, "R") for d in DUTIES}
    out["duty"]["gap_class_pct_vs_cond"] = {d: pct_vs_cond(cond[d], cls[d], "R") for d in DUTIES}
    out["duty"]["EL_gap_age_pct_vs_cond"] = {d: pct_vs_cond(cond[d], age, "EL") for d in DUTIES}
    out["duty"]["EL_gap_class_pct_vs_cond"] = {d: pct_vs_cond(cond[d], cls[d], "EL") for d in DUTIES}
    out["maintenance"]["gap_age_pct_vs_cond"] = {k: pct_vs_cond(cond[n], age, "R") for k, n in
                                                 (("None", "Combined"), ("Preventive", "Preventive"), ("Corrective", "Corrective"))}
    out["badlot"]["gap_age_pct_vs_cond"] = {k: pct_vs_cond(cond[n], age, "R") for k, n in
                                            (("Healthy", "Combined"), ("NoAction", "Defect-NoAction"), ("ConditionBased", "Defect-Replaced"))}
    out["climate"]["gap_age_pct_vs_cond"] = {k: pct_vs_cond(cond[n], age, "R") for k, n in
                                             (("Baseline", "Combined"), ("Trend2C", "Trend"), ("Heatwave8C", "Heatwave"))}
    # directly computed EL and premium series (not backed out of the premium equation)
    out["duty"]["EL_cond"] = {d: series(cond[d], "EL") for d in DUTIES}
    out["duty"]["EL_age"] = series(age, "EL")
    out["duty"]["EL_class"] = {d: series(cls[d], "EL") for d in DUTIES}
    out["duty"]["premium_cond"] = {d: series(cond[d], "premium") for d in DUTIES}
    out["duty"]["premium_age"] = series(age, "premium")
    out["duty"]["premium_class"] = {d: series(cls[d], "premium") for d in DUTIES}
    out["maintenance"]["EL"] = {k: series(cond[n], "EL") for k, n in
                                (("None", "Combined"), ("Preventive", "Preventive"), ("Corrective", "Corrective"))}
    out["badlot"]["EL"] = {k: series(cond[n], "EL") for k, n in
                           (("Healthy", "Combined"), ("NoAction", "Defect-NoAction"), ("ConditionBased", "Defect-Replaced"))}
    out["chain"] = chain_data(R)
    out["gap_base_note"] = ("Keys ending in _vs_cond: gaps on the condition-model base, (X_cond - X_model)/X_cond in %, "
                            "X = tail buffer R unless the key starts with EL_. dRb and dRc keep the kEUR differences.")
    out["anchor_sweep"] = {"_src": "sparc.experiments.anchor_sweep (reduced model, physics not rerun)",
                           "tau": [a["tau"] for a in R["anchor"]],
                           "worst_gap_pct": [a["worst"] for a in R["anchor"]],
                           "worst_gap_pct_vs_cond": [max(abs(vs_cond(g)) for g in a["gaps"].values()) for a in R["anchor"]]}
    out["anchor_sweep"]["gaps_pct"] = {d: [a["gaps"][d] for a in R["anchor"]] for d in DUTIES}
    out["anchor_sweep"]["gaps_pct_vs_cond"] = {d: [vs_cond(a["gaps"][d]) for a in R["anchor"]] for d in DUTIES}
    out["synthesis_el_change_pct"] = {"_src": "expected loss from the FFT distribution (not backed out of the premium)",
                                      "values": {n: v["EL"] for n, b, v in syn}}
    out["expected_loss_y8_kEUR"] = {d: cond[d][Y8]["EL"] for d in DUTIES}
    rows = []
    for name, grp, key in [("FCR", "Duty class", "FCR"), ("Arbitrage", "Duty class", "Arbitrage"),
                           ("Combined", "Duty class", "Combined"),
                           ("Arbitrage + reactive power", "Condition events", "Arb+Reactive"),
                           ("Combined + defect lot", "Condition events", "Defect-NoAction"),
                           ("Combined + corrective repl.", "Condition events", "Corrective")]:
        x = cond[key][Y8]
        rows.append({"name": name, "group": grp, "premium": x["premium"], "EL": x["EL"],
                     "expense": p.loss.expense * x["EL"], "tail_loading": p.loss.lam * (x["R"] - x["EL"]),
                     "R": x["R"]})
    out["premium_composition_y8"] = {"_src": "Eq. (premium) with EL and R from the FFT distribution", "rows": rows}
    # inputs of the case study (Fig. "case inputs"): three days of state of charge and the ambient year
    I = R["inputs"]
    h0, nh = 24 * 182, 72                       # three days from 2 July, hourly
    T = np.asarray(I.T, float).reshape(365, 24)
    out["inputs"] = {
        "_note": "State of charge of one section over three days from 2 July (hourly), and daily ambient "
                 "temperature of the synthetic year (degC).",
        "soc_3d": {d: np.asarray(I.dispatch[d][1][h0:h0 + nh], float).round(4).tolist()
                   for d in ("FCR", "Arbitrage", "Combined")},
        "T_daily_mean": T.mean(axis=1).round(3).tolist(),
        "T_daily_min": T.min(axis=1).round(3).tolist(),
        "T_daily_max": T.max(axis=1).round(3).tolist(),
        "offsets_K": np.asarray(I.offsets09, float).round(4).tolist(),
    }
    return _r(out, 4)


SYNTHESIS_ROWS = [("Reactive-power overlay", "arbitrage", "Arb+Reactive", "Arbitrage"),
                  ("Unrepaired defect lot", "combined", "Defect-NoAction", "Combined"),
                  ("+2 °C summer trend", "combined", "Trend", "Combined"),
                  ("+8 °C heatwave", "combined", "Heatwave", "Combined"),
                  ("3.0 m aisle spacing", "0.9 m layout", "Aisle3.0", "Combined"),
                  ("High-perf. BTMS proxy", "combined + heatwave", "Heatwave+HighPerf", "Heatwave"),
                  ("Preventive maintenance", "combined", "Preventive", "Combined"),
                  ("Corrective replacement", "combined", "Corrective", "Combined")]


def synthesis(R):
    out = []
    for name, base_lab, key, base in SYNTHESIS_ROWS:
        a, b = R["cond"][key][Y8], R["cond"][base][Y8]
        out.append((name, base_lab, {k: 100 * (a[k] / b[k] - 1) for k in ("premium", "EL", "R")}))
    return out


def build_tables(R):
    p, cond, age, cls, phys = R["params"], R["cond"], R["age"], R["cls"], R["phys"]
    Ra8 = age[Y8]["R"]
    T = {}

    def row(name, extra=None):
        ps = phys_summary(phys[name])
        c = cond[name][Y8]
        d = {"capacity": ps["capacity"][Y8], "r": ps["r"][Y8], "H_bat": ps["Hbat"][Y8], "H_pcs": ps["Hpcs"][Y8],
             "p_f_pct": 100 * c["p_f"], "EL": c["EL"], "premium": c["premium"], "R": c["R"], "VaR": c["VaR"],
             "gap_age_pct": 100 * (c["R"] - Ra8) / Ra8, "sections_replaced": int(sum(ps["replaced"])),
             "EL_gap_age_pct": 100 * (c["EL"] / age[Y8]["EL"] - 1)}
        if extra:
            d.update(extra)
        return d

    T["tab:dispatch"] = {"_caption": "Table III. Results at year 8 for the three duties (six-month values)"}
    for d in DUTIES:
        r_ = row(d)
        r_["gap_class_pct"] = 100 * (cond[d][Y8]["R"] / cls[d][Y8]["R"] - 1)
        T["tab:dispatch"][d] = r_
    T["tab:defect"] = {"_caption": "Table X. Defect lot at year 8 under combined duty",
                       "Healthy plant": row("Combined"), "Defect lot, no action": row("Defect-NoAction"),
                       "Defect lot, replaced": row("Defect-Replaced")}
    T["tab:maintenance"] = {"_caption": "Table XI. Maintenance and climate at year 8 under combined duty"}
    for clab, cpre in [("Baseline climate", ""), ("+2 °C summer trend", "Trend"), ("+8 °C heatwaves", "Heatwave")]:
        for mlab, msuf in [("None", ""), ("Preventive maintenance", "Preventive"), ("Corrective replacement", "Corrective")]:
            key = (cpre + ("+" if cpre and msuf else "") + msuf) or "Combined"
            T["tab:maintenance"][f"{clab} | {mlab}"] = row(key)
    base = cond["Combined"][Y8]
    cap0 = 100 * (1 - phys["Combined"].q[Y8])
    T["tab:spacing"] = {"_caption": "Table XII. Aisle width at year 8, relative to the 0.9 m layout"}
    for w, key in [(1.5, "Aisle1.5"), (2.25, "Aisle2.25"), (3.0, "Aisle3.0")]:
        c = cond[key][Y8]
        cap = 100 * (1 - phys[key].q[Y8])
        T["tab:spacing"][f"{w:.2f}"] = {"premium_change_pct": 100 * (c["premium"] / base["premium"] - 1),
                                         "R_change_pct": 100 * (c["R"] / base["R"] - 1),
                                         "EL_change_pct": 100 * (c["EL"] / base["EL"] - 1),
                                         "mean_capacity_change_pp": cap.mean() - cap0.mean(),
                                         "worst_capacity_change_pp": cap.min() - cap0.min(),
                                         "best_capacity_change_pp": cap.max() - cap0.max(),
                                         "p_f_change_pp": 100 * (c["p_f"] - base["p_f"])}
    T["tab:thermal"] = {"_caption": "Table XIII. Battery cooling at year 8 in the heatwave climate"}
    hw = cond["Heatwave"][Y8]
    pk0 = float(phys["Heatwave"].T_max.max())
    for lab, key in [("Standard air", "Heatwave"), ("Enhanced air", "Heatwave+Enhanced"), ("High-performance", "Heatwave+HighPerf")]:
        c = cond[key][Y8]
        T["tab:thermal"][lab] = {"peak_cell_temp_C": float(phys[key].T_max.max()),
                                 "peak_cell_temp_reduction_C": pk0 - float(phys[key].T_max.max()),
                                 "premium": c["premium"], "R": c["R"], "EL": c["EL"],
                                 "premium_change_pct": 100 * (c["premium"] / hw["premium"] - 1),
                                 "R_change_pct": 100 * (c["R"] / hw["R"] - 1),
                                 "H_bat_reduction_pct": 100 * (1 - phys_summary(phys[key])["Hbat"][Y8] /
                                                               phys_summary(phys["Heatwave"])["Hbat"][Y8])}
    site = p.plant.site_value_eur / 1e3
    T["tab:extval"] = {"_caption": "Table XIV. Premium level: doubled six-month premium in % of insured value",
                       **{d: 100 * 2 * cond[d][Y8]["premium"] / site for d in DUTIES},
                       "one_year_premium_pct": {d: 100 * R["one_year"][d][-1]["premium"] / site for d in DUTIES}}
    if R["robust"]:
        T["tab:robustness"] = {"_caption": "Table XV. Gaps at year 8 under input changes of up to +/-40 % "
                                           f"({len(R['robust'])} runs; hazard and loss inputs, physics fixed)"}
        for lab, key in [("FCR, gap to age model", "FCR_age"), ("Arbitrage, gap to age model", "Arbitrage_age"),
                         ("Combined, gap to age model", "Combined_age"), ("Combined, gap to class model", "Combined_class")]:
            v = np.array([r_[key] for r_ in R["robust"]])
            T["tab:robustness"][lab] = {"p5": float(np.percentile(v, 5)), "median": float(np.median(v)),
                                        "p95": float(np.percentile(v, 95)), "sign_stable": bool(np.all(v > 0) or np.all(v < 0))}
        T["tab:robustness"]["input_groups"] = [ROBUST_LABELS[g] for g in ROBUST_GROUPS]
        rc = [r_["reactive_change_pct"] for r_ in R["robust"] if "reactive_change_pct" in r_]
        if rc:
            T["tab:robustness"]["reactive_change"] = {
                "_note": ("Year-8 change of arbitrage + reactive power (0.9 p.u., 9 h/day from year 4) against arbitrage "
                          "only, unit model, over the same runs. The groups already scale the converter's condition "
                          "elasticities (γ_abs,pcs; γ_rel for both subsystems); the converter damage law (exponent ν, "
                          "activation energy) is physics and is not varied here, see text.reactive_one_at_a_time."),
                **{key: {"p5": float(np.percentile([x[key] for x in rc], 5)),
                         "median": float(np.median([x[key] for x in rc])),
                         "p95": float(np.percentile([x[key] for x in rc], 95))} for key in ("EL", "premium", "R")},
                "share_of_runs_EL_rise_above_25pct": float(np.mean([x["EL"] > 25.0 for x in rc])),
                "runs": len(rc)}
        T["tab:robustness"]["sensitivity"] = {
            "_note": ("Per gap: Spearman rank correlation of each group's factor with the gap over the runs, and the "
                      "share of the gap's variance explained by the group (squared standardized regression "
                      "coefficient of a linear regression of the gap on the log-factors; linear_R2 = fit of that "
                      "regression). Gap keys: FCR_age, Arbitrage_age, Combined_age (to the age model), "
                      "Combined_class (to the class model)."),
            **sensitivity_ranking(R["robust"])}
    T["text"] = text_numbers(R)
    for d in DUTIES:
        T["tab:dispatch"][d]["EL_gap_class_pct"] = 100 * (cond[d][Y8]["EL"] / cls[d][Y8]["EL"] - 1)
    for key in ("tab:dispatch", "tab:defect", "tab:maintenance", "text"):
        add_vs_cond(T[key])
    if R["robust"]:
        tr = T["tab:robustness"]
        for lab, key in [("FCR, gap to age model", "FCR_age"), ("Arbitrage, gap to age model", "Arbitrage_age"),
                         ("Combined, gap to age model", "Combined_age"), ("Combined, gap to class model", "Combined_class")]:
            v = np.array([r_[key + "_vs_cond"] for r_ in R["robust"]])
            tr[lab + " (vs cond)"] = {"p5": float(np.percentile(v, 5)), "median": float(np.median(v)),
                                       "p95": float(np.percentile(v, 95)), "sign_stable": bool(np.all(v > 0) or np.all(v < 0))}
        tr["el_gaps_vs_cond"] = {
            "_note": ("Year-8 expected-loss gaps on the condition-model base, (EL_cond - EL_model)/EL_cond in %, "
                      "recomputed in each of the robustness runs; class = the duty's own class model."),
            **{f"{d}, EL gap to {m} model": {
                "p5": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                "sign_stable": bool(np.all(v > 0) or np.all(v < 0))}
               for d in DUTIES for m in ("age", "class")
               for v in [np.array([r_[f"{d}_EL_{m}_vs_cond"] for r_ in R["robust"]])]}}
        tr["sensitivity_vs_cond"] = {
            "_note": ("As 'sensitivity', with each run's gap on the condition-model base, (R_cond - R_model)/R_cond, "
                      "recomputed per run."),
            **sensitivity_ranking(R["robust"], gaps=[g + "_vs_cond" for g in ROBUST_GAPS])}
    an = R["anchor"]
    worst = [max(abs(vs_cond(g)) for g in a_["gaps"].values()) for a_ in an]
    j = int(np.argmin(worst))
    T["text"]["anchor_min_worst_gap_pct_vs_cond"] = worst[j]
    T["text"]["anchor_argmin_tau_vs_cond"] = an[j]["tau"]
    T["text"]["gap_base_note"] = ("Keys ending in _vs_cond give gaps on the condition-model base, "
                                  "(X_cond - X_model)/X_cond = g/(1+g); the other gap keys keep g = X_cond/X_model - 1.")
    return _r(T, 4)


def text_numbers(R):
    """Every number quoted in the running text of the Results and appendices."""
    p, cond, age, cls, phys = R["params"], R["cond"], R["age"], R["cls"], R["phys"]
    lp = p.loss
    t = {}
    c8 = {d: cond[d][Y8] for d in DUTIES}
    t["EL_ratio_combined_over_FCR"] = c8["Combined"]["EL"] / c8["FCR"]["EL"]
    t["premium_ratio_combined_over_FCR"] = c8["Combined"]["premium"] / c8["FCR"]["premium"]
    t["tail_loading_share_of_premium"] = {d: lp.lam * (c8[d]["R"] - c8[d]["EL"]) / c8[d]["premium"] for d in DUTIES}
    t["premium_change_for_10pct_R"] = {d: 100 * lp.lam * 0.1 * c8[d]["R"] / c8[d]["premium"] for d in DUTIES}
    t["premium_change_for_10pct_EL"] = {d: 100 * (1 + lp.expense - lp.lam) * 0.1 * c8[d]["EL"] / c8[d]["premium"] for d in DUTIES}
    t["efc_per_day"] = {d: float(inp_mod.efc_per_day(R["inputs"].dispatch[d][0], p.plant.e_rated_mwh))
                        for d in ("FCR", "Arbitrage", "Combined", "Reference")}
    t["annual_premium_pct_of_value_doubled"] = {d: 100 * 2 * c8[d]["premium"] / (p.plant.site_value_eur / 1e3) for d in DUTIES}
    t["annual_premium_pct_of_value_one_year"] = {d: 100 * R["one_year"][d][-1]["premium"] / (p.plant.site_value_eur / 1e3)
                                                for d in DUTIES}
    t["gap_decomposition_y8"] = R["decomp"]
    sh = c8["Combined"]["shares"]
    t["cause_shares_combined_y8"] = dict(zip(CAUSES, sh))
    t["non_battery_share_combined_y8"] = 1 - sh[0]
    pf = c8["Combined"]["p_f"]
    t["worked_example"] = {"p_f_section": pf, "p_unit": 1 - (1 - pf) ** 0.25, "w_pcs": sh[1], "w_bat": sh[0],
                           "section_value_kEUR": p.plant.site_value_eur / p.plant.n_sections / 1e3,
                           "battery_tier0_mean_damage_fraction": lp.p_tot0[0] + (1 - lp.p_tot0[0]) * lp.beta_a[0] / (lp.beta_a[0] + lp.beta_b[0]),
                           "p_at_least_one_claim": 1 - (1 - pf) ** p.plant.n_sections}
    t["worked_example"].update(worked_example_euros(R))
    t["reactive_sweep"] = R["rsweep"]
    t["deductible_sensitivity"] = {
        "_note": ("Year 8. Per-claim deductible d (kEUR) on the combined claim of one unit (damage + lost revenue), "
                  "X' = max(X - d, 0) on the FFT grid before aggregation; the age and class models carry the same "
                  "deductible. Cause shares are of the claims that still pay, by expected number (count) and by "
                  "expected amount (loss). reactive_change_pct: arbitrage + reactive power (0.9 p.u., 9 h/day) "
                  "against arbitrage only. d = 0 equals the main results."),
        "d_kEUR": [float(x) for x in R["deduct"]], "by_deductible": R["deduct"]}
    eng_ = R["eng"]
    ra = eng_.cond_rates(phys["Arbitrage"], Y8)
    rr = eng_.cond_rates(phys["Arb+Reactive"], Y8)
    nu = p.loss.units_per_section
    bat_a = float(nu * np.sum(ra.p_u * ra.w[0]) * eng_.shock.mean)
    bat_r = float(nu * np.sum(rr.p_u * rr.w[0]) * eng_.shock.mean)
    t["deductible_sensitivity"]["_note_d50"] = (
        f"At d = 50 kEUR only battery claims still pay, and reactive power changes EL slightly downward because "
        f"of competing-risk crowding-out: the battery rate is unchanged (and so is the severity tier), but the higher "
        f"PCS rate raises the total rate of each section, so a slightly smaller share of the unit claim probability "
        f"goes to the battery ({bat_a:.4f} -> {bat_r:.4f} expected battery claims per period, "
        f"{100 * (bat_r / bat_a - 1):+.2f} %).")
    t["deductible_sensitivity_section_pcs"] = {
        "_note": ("As deductible_sensitivity, but each section has one converter: a PCS breakdown is a claim on the "
                  "whole section's PCS (insured value 4x the unit value, lost revenue at the full section power), "
                  "a separate claim process per section with probability 1 - exp(-dt h_pcs); battery, controls and "
                  "BOS stay in the four quarter-section units with their own total rate and cause weights. Given "
                  "the shock the PCS process and the units are independent (two claims in one section and period "
                  "remain possible, as in the unit model); the probability of at least one claim per section is "
                  "unchanged. Applies to the condition, age and class models alike. The main results keep the "
                  "four-unit model of the manuscript."),
        "d_kEUR": [float(x) for x in R["deduct_sec"]], "by_deductible": R["deduct_sec"]}
    who = {"_note": ("Year 8. Increment of expected loss from reactive power (0.9 p.u., 9 h/day from year 4) over "
                     "arbitrage only, kEUR per six-month period: ground_up = increment without deductible; "
                     "insurer_pays = increment of the insured EL at deductible d; owner_retains = ground_up - "
                     "insurer_pays. unit_modules: the four-unit claim model; converter_per_section: one converter "
                     "claim per section (text.deductible_sensitivity_section_pcs).")}
    for lab, src in (("unit_modules", R["deduct"]), ("converter_per_section", R["deduct_sec"])):
        g0 = src["0"]["Arb+Reactive"]["EL"] - src["0"]["Arbitrage"]["EL"]
        who[lab] = {dk: {"ground_up": g0, "insurer_pays": row["Arb+Reactive"]["EL"] - row["Arbitrage"]["EL"],
                         "owner_retains": g0 - (row["Arb+Reactive"]["EL"] - row["Arbitrage"]["EL"])}
                    for dk, row in src.items()}
    t["reactive_who_pays"] = who
    t["reactive_one_at_a_time"] = {
        "_note": ("Year-8 change of arbitrage + reactive power (0.9 p.u., 9 h/day from year 4) against arbitrage only "
                  "(unit model), one converter input changed at a time. nu: exponent of the apparent power in the "
                  "PCS damage law (physics and the neutral reference run rerun), with the activation energy E_pcs "
                  "held fixed or re-fitted so that the duty H_pcs targets still hold. gamma_abs,pcs: condition "
                  "elasticity of the PCS rate (the 64 robustness runs also scale it, by 0.6-1.4)."),
        **R["react_oat"]}
    age8 = R["age"][Y8]
    t["el_gaps_y8"] = {
        "_note": "Year 8, no deductible: gap of the condition model's expected loss to the age and class models' (%).",
        **{d: {"EL_condition": c8[d]["EL"], "EL_age": age8["EL"], "EL_class": cls[d][Y8]["EL"],
               "gap_age_pct": 100 * (c8[d]["EL"] / age8["EL"] - 1),
               "gap_class_pct": 100 * (c8[d]["EL"] / cls[d][Y8]["EL"] - 1)} for d in DUTIES}}
    t["cause_shares_by_amount_y8"] = {
        "_note": "Year 8, no deductible, condition model: share of the expected claim amount and of the expected number of claims by cause.",
        **{d: dict(zip(("by_amount", "by_count"),
                       (dict(zip(CAUSES, x)) for x in paying_shares(eng_.cond_rates(phys[d], Y8), eng_.sev, nu)[1::-1])))
           for d in DUTIES}}
    t["effective_age_class"] = {
        "_note": ("Year 8. Extra comparator: a class model in which battery and PCS age kappa_s times faster, "
                  "h0(kappa_s a), instead of kappa_s h0(a); controls and BOS as in the class model (kappa_s h0(a), "
                  "site humidity factor); severity tier at the reference state as in the class model. The main "
                  "results keep the multiplicative class model."),
        **R["eff_age"]}
    os_ = R["one_sided"]
    t["one_sided_check"] = {
        "_note": ("Proposition 1 applies directly in a period if every section has all four cause rates and its "
                  "severity score at or above ('all above') or at or below ('all below') the age model's; "
                  "otherwise 'mixed'. Counts: sections above, below, equal in all five, and mixed."),
        **{d: {"by_period": os_[d], "year8": os_[d][T_LABELS[Y8]]["status"],
               "periods_by_status": {s: sum(1 for v in os_[d].values() if v["status"] == s)
                                     for s in ("all above", "all below", "mixed")}} for d in DUTIES}}
    sm = R["small"]
    allv = [(v["value"], name, key, v["t"], v["section"]) for name, d in sm.items() for key, v in d.items()]
    top = max(allv)
    t["proposition_small_term"] = {
        "_note": ("1 - exp(-dt |dS_i| / 4) over all sections and periods. 'rise': the condition model's total rate "
                  "of a section above the age model's (the age model is the smaller model B of Proposition 1); "
                  "'fall': below it (the condition model is B). proposition_max_thinning_share keeps the 'rise' "
                  "value only."),
        "largest": {"value": top[0], "scenario": top[1], "direction": top[2], "t": top[3], "section": top[4]},
        "by_scenario": sm}
    t["battery_claims_per_plant_year_y8_combined"] = cond["Combined"][Y8]["claims_by_cause"][0] + cond["Combined"][Y8 - 1]["claims_by_cause"][0]
    # gap to the class model over time: where combined class model crosses
    dRc = np.array(series(cond["Combined"], "R")) - np.array(series(cls["Combined"], "R"))
    t["combined_class_gap_first_nonnegative_t"] = next((T_LABELS[k] for k in range(N_PERIODS) if dRc[k] >= 0), None)
    dRa = np.array(series(cond["Arbitrage"], "R")) - np.array(series(cls["Arbitrage"], "R"))
    t["arbitrage_class_gap_positive_from_t"] = next((T_LABELS[k] for k in range(N_PERIODS) if np.all(dRa[k:] > 0)), None)
    # reactive power
    a, r_, f_ = cond["Arbitrage"][Y8], cond["Arb+Reactive"][Y8], cond["Arb+FCR"][Y8]
    hp_a = phys_summary(phys["Arbitrage"])["Hpcs"][Y8]
    hp_r = phys_summary(phys["Arb+Reactive"])["Hpcs"][Y8]
    t["reactive"] = {"EL_change_pct": 100 * (r_["EL"] / a["EL"] - 1), "premium_change_pct": 100 * (r_["premium"] / a["premium"] - 1),
                     "R_change_pct": 100 * (r_["R"] / a["R"] - 1), "H_pcs_arbitrage": hp_a, "H_pcs_reactive": hp_r,
                     "H_pcs_ratio": hp_r / hp_a, "H_bat_arbitrage": phys_summary(phys["Arbitrage"])["Hbat"][Y8],
                     "H_bat_reactive": phys_summary(phys["Arb+Reactive"])["Hbat"][Y8],
                     "premium_reactive": r_["premium"], "FCR_overlay_premium_change_pct": 100 * (f_["premium"] / a["premium"] - 1),
                     "FCR_overlay_EL_change_pct": 100 * (f_["EL"] / a["EL"] - 1)}
    # defect lot
    Rb = np.array(series(age, "R"))
    gap_na = 100 * (np.array(series(cond["Defect-NoAction"], "R")) - Rb) / Rb
    gap_h = 100 * (np.array(series(cond["Combined"], "R")) - Rb) / Rb
    gap_rep = 100 * (np.array(series(cond["Defect-Replaced"], "R")) - Rb) / Rb
    t["defect"] = {"gap_age_noaction_peak_t": T_LABELS[int(np.argmax(gap_na))], "gap_age_noaction_peak_pct": float(gap_na.max()),
                   "gap_age_noaction_y8_pct": float(gap_na[Y8]), "gap_age_healthy_y8_pct": float(gap_h[Y8]),
                   "gap_age_replaced_y8_pct": float(gap_rep[Y8]),
                   "max_abs_R_diff_replaced_vs_healthy_from_period2_kEUR": float(np.max(np.abs(
                       np.array(series(cond["Defect-Replaced"], "R"))[1:] - np.array(series(cond["Combined"], "R"))[1:]))),
                   "premium_change_pct": 100 * (cond["Defect-NoAction"][Y8]["premium"] / c8["Combined"]["premium"] - 1),
                   "gap_class_noaction_y8_pct": 100 * (cond["Defect-NoAction"][Y8]["R"] / cls["Combined"][Y8]["R"] - 1)}
    # maintenance
    dRb_corr = np.array(series(cond["Corrective"], "R")) - Rb
    t["maintenance"] = {"preventive_premium_change_pct": 100 * (cond["Preventive"][Y8]["premium"] / c8["Combined"]["premium"] - 1),
                        "corrective_premium_change_pct": 100 * (cond["Corrective"][Y8]["premium"] / c8["Combined"]["premium"] - 1),
                        "corrective_age_model_too_much_capital_from_t": next((T_LABELS[k] for k in range(N_PERIODS) if np.all(dRb_corr[k:] < 0)), None),
                        "corrective_sections_replaced": int(phys["Corrective"].replaced.sum()),
                        "corrective_replacements_by_period": phys["Corrective"].replaced.tolist(),
                        "gap_class_preventive_pct": 100 * (cond["Preventive"][Y8]["R"] / cls["Combined"][Y8]["R"] - 1),
                        "gap_class_corrective_pct": 100 * (cond["Corrective"][Y8]["R"] / cls["Combined"][Y8]["R"] - 1)}
    # climate
    Rbase = np.array(series(cond["Combined"], "R"))
    Rhw = np.array(series(cond["Heatwave"], "R"))
    Rtr = np.array(series(cond["Trend"], "R"))
    hw_idx = [int(round(e / 0.5)) - 1 for e in p.events.heatwave_end_y]
    t["climate"] = {"heatwave_uplift_in_heatwave_periods_kEUR": [float(Rhw[k] - Rbase[k]) for k in hw_idx],
                    "heatwave_uplift_y8_kEUR": float(Rhw[Y8] - Rbase[Y8]),
                    "trend_uplift_after_y3_min_kEUR": float(np.min((Rtr - Rbase)[6:])),
                    "trend_uplift_after_y3_max_kEUR": float(np.max((Rtr - Rbase)[6:])),
                    "trend_premium_change_y8_pct": 100 * (cond["Trend"][Y8]["premium"] / c8["Combined"]["premium"] - 1),
                    "heatwave_premium_change_y8_pct": 100 * (cond["Heatwave"][Y8]["premium"] / c8["Combined"]["premium"] - 1),
                    "peak_cell_temp_heatwave_C": float(phys["Heatwave"].T_max.max()),
                    "peak_cell_temp_baseline_C": float(phys["Combined"].T_max.max())}
    cb = phys["Combined"]
    t["field_corr_offset_capacity_y8"] = float(np.corrcoef(cb.offsets, 1 - cb.q[Y8])[0, 1])
    # one-year
    oy = R["one_year"]
    t["one_year_y8"] = {d: oy[d][-1] for d in DUTIES}
    t["one_year_CVaR_combined_over_FCR_pct"] = 100 * (oy["Combined"][-1]["CVaR"] / oy["FCR"][-1]["CVaR"] - 1)
    t["one_year_CVaR_combined_over_arbitrage_pct"] = 100 * (oy["Combined"][-1]["CVaR"] / oy["Arbitrage"][-1]["CVaR"] - 1)
    t["fft_grid_step_kEUR"] = R["eng"].sev.grid.h
    # anchor sweep
    an = R["anchor"]
    j = int(np.argmin([a_["worst"] for a_ in an]))
    t["anchor_min_worst_gap_pct"] = an[j]["worst"]
    t["anchor_argmin_tau"] = an[j]["tau"]
    # proposition small term
    t["proposition_max_thinning_share"] = R["thinning"]
    # largest effects in synthesis
    t["synthesis"] = {n: v for n, b, v in synthesis(R)}
    t["el_changes_more_than_premium_in_every_experiment"] = all(abs(v["EL"]) > abs(v["premium"]) for n, b, v in synthesis(R))
    # age model / internal consistency
    t["age_model_y0_EL"] = age[0]["EL"]
    # lower bound of the age-0 expected loss from Appendix A alone: tier 0, PCS claims valued at zero
    eng = R["eng"]
    r0 = eng.ref_rates(0)
    mean0 = eng.sev.mean[:, 0].copy()
    mean0[1] = 0.0
    n = p.loss.units_per_section
    t["age_model_y0_EL_without_pcs_claims"] = float(eng.shock.mean * n * np.sum(r0.p_u * (r0.w * mean0[:, None]).sum(axis=0)))
    t["age_model_y0_expected_claims"] = float(eng.shock.mean * n * r0.p_u.sum())
    t["age_model_y8"] = {k: age[Y8][k] for k in ("EL", "R", "premium", "p_f")}
    return t


def worked_example_euros(R):
    """Mean battery claim on one unit, damage and lost revenue separately (kEUR): (a) lowest tier; (b) the tier
    mixture of the combined plant at year 8, averaged over sections with weights p_u,i * w_bat,i (the probability
    that a unit of section i has a battery claim)."""
    p, eng, phys = R["params"], R["eng"], R["phys"]
    lp = p.loss
    V = p.insured_values_keur()[0]
    rev0 = lp.outage_mean_h * p.unit_power_mw * lp.revenue_eur_mwh / 1e3
    a, b = lp.beta_a[0], lp.beta_b[0]

    def dmg(r):
        pt = min(lp.p_tot0[0] * lp.tier_tot_mult[r], lp.p_tot_cap)
        return (pt + (1 - pt) * a / (a + b)) * V

    rates = eng.cond_rates(phys["Combined"], Y8)
    wt = rates.p_u * rates.w[0]
    tw = (rates.tier_w * wt[:, None]).sum(axis=0) / wt.sum()
    d_mix = float(sum(tw[r] * dmg(r) for r in range(4)))
    b_mix = float(sum(tw[r] * lp.tier_out_mult[r] * rev0 for r in range(4)))
    fl = np.minimum(np.floor(rates.zeta), 3).astype(int)
    return {"battery_claim_tier0_kEUR": {"damage": dmg(0), "lost_revenue": rev0, "total": dmg(0) + rev0},
            "battery_claim_combined_y8_kEUR": {"damage": d_mix, "lost_revenue": b_mix, "total": d_mix + b_mix,
                                               "tier_weights": tw.tolist()},
            "combined_y8_tiers": {"expected_sections_per_tier": rates.tier_w.sum(axis=0).tolist(),
                                  "sections_by_floor_of_score": np.bincount(fl, minlength=4).tolist(),
                                  "mean_score": float(rates.zeta.mean()),
                                  "score_range": [float(rates.zeta.min()), float(rates.zeta.max())]}}


def chain_data(R, k=Y8, x_max=450.0):
    """Mechanism-figure data: reference path, section condition and failure probabilities at year 8, and the
    loss exceedance curves P(L > x) at year 8 for the condition, age and class models."""
    eng, phys, p = R["eng"], R["phys"], R["params"]
    ref = eng.ref
    out = {"_note": ("ref_Hbat/ref_Hpcs: reference path (neutral 0.5-cycle/day run, plant mean) at the start-of-period "
                     "ages 0, 0.5, ..., 7.5. sections: condition at the start of period 16 (age 7.5) and the section "
                     "failure probability of period 16. exceed: P(L > x) of the six-month plant loss at year 8 on the "
                     "FFT grid (step %.3f kEUR) up to %g kEUR, computed as the upper-tail sum of the pmf."
                     % (eng.sev.grid.h, x_max)),
           "ref_Hbat": ref.H_bat[:N_PERIODS].mean(axis=1).tolist(),
           "ref_Hpcs": ref.H_pcs[:N_PERIODS].mean(axis=1).tolist(),
           "ages": [0.5 * i for i in range(N_PERIODS)],
           "sections": {}, "exceed": {}, "stats": {}}
    x = eng.sev.grid.x
    m = x <= x_max + 1e-9
    out["x_kEUR"] = x[m].tolist()

    def exceed(rates):
        _, pmf = eng.distribution(rates)
        pmf = np.maximum(pmf, 0.0)
        surv = np.cumsum(pmf[::-1])[::-1] - pmf            # P(L > x_j) = sum_{i > j} pmf_i
        rk = risk_from_pmf(pmf, eng.sev.grid, p)
        return surv[m].tolist(), {"EL": rk.EL, "VaR99.5": rk.VaR, "R": rk.CVaR, "premium": rk.premium}

    for d in DUTIES:
        rates = eng.cond_rates(phys[d], k)
        out["sections"][d] = {"Hbat": phys[d].H_bat[k].tolist(), "Hpcs": phys[d].H_pcs[k].tolist(),
                              "p_f": rates.p_f.tolist()}
        out["exceed"][d], out["stats"][d] = exceed(rates)
        out["exceed"][f"Class {d}"], out["stats"][f"Class {d}"] = exceed(eng.ref_rates(k, kappa=p.hazard.kappa[d]))
    age_rates = eng.ref_rates(k)
    out["age_p_f"] = age_rates.p_f.tolist()
    out["exceed"]["Age"], out["stats"]["Age"] = exceed(age_rates)
    return out
