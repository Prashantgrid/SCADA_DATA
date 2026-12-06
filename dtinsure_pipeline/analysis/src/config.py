"""Central values and prior ranges (single source of truth). Each entry: (central, prior) where prior is
("U", lo, hi) uniform, ("LN", median, sigma_log) lognormal, ("grid", values) discrete uniform, or None (fixed).
Provenance is documented in the manuscript (Table 3)."""
SEED = 20260930

MISSION = dict(
    r_jh=(5.0, ("grid", [3.0, 4.0, 5.0, 6.0, 7.0, 8.0])),   # K/kW, junction-to-cabinet rise per kW converter loss
    thr=(2.0, None),                                        # K, rainflow range threshold
    b1=(4.416, ("U", 3.5, 5.3)),                            # CIPS08 ΔT exponent (magnitude) [Bayerer 2008]
    b2=(1285.0, None),                                      # K, CIPS08 T_min term [Bayerer 2008]
    n_cm=(2.0, ("U", 1.6, 2.6)),                            # Coffin-Manson exponent, solder [Norris-Landzberg]
    Ea_s=(1414.0, ("U", 1000.0, 2000.0)),                   # K, Norris-Landzberg activation term
    Ea_a=(7000.0, ("U", 4600.0, 9300.0)),                   # K, activated ageing (0.40-0.80 eV)
    w=((0.30, 0.20, 0.50), ("dirichlet", 20.0)),            # mechanism shares of thermally driven wear-out
)

RELIAB = dict(
    lam_bar=(0.030, ("LN", 0.030, 0.42)),   # average-unit corrective failures per inverter-year, ages 0-10
    class_to_ref=(1.1155, None),             # central average/reference frequency ratio; fixed across PSA draws
    rho_w=(0.50, ("U", 0.30, 0.70)),         # wear-out share of lam_bar over years 0-10
    psi=(0.60, ("U", 0.30, 0.90)),           # thermally driven share of wear-out
    kappa=(2.5, ("U", 1.8, 3.5)),            # Weibull shape of wear-out
    t0=(3.5, None),                          # fleet age at policy inception [yr] (from lifetime energy counters)
    horizon=(10, None),                      # years simulated from inception
    cls_p=((0.55, 0.35, 0.10), None),        # minor / major / replacement (replacement = renewal)
)

COST = dict(
    pd=((600.0, 3500.0, 9000.0), ("scale", 0.7, 1.3)),     # EUR per event by class (200 kW string inverter)
    dt_mean=((3.0, 10.0, 30.0), ("scale", 0.5, 1.5)),       # mean downtime days by class
    dt_cv=(0.8, None),
    price=(0.07, ("U", 0.05, 0.10)),                         # EUR/kWh energy value (PPA)
    svc_cost=(120.0, ("U", 50.0, 300.0)),                    # EUR marginal cost of a cooling service on a site visit
    svc_eff=(0.6, ("U", 0.3, 0.9)),                          # share of structural excess thermal resistance removed
    svc_years=(3, None),                                     # years a service effect lasts (re-fouling)
    r_esc=(0.7, ("U", 0.2, 1.5)),                            # 1/yr escalation of an unaddressed cooling fault
    insp_delay=(0.5, None),                                  # yr, mean time to find a fault at annual inspection
    dt_delay=(1.0 / 52, None),                               # yr, twin detection + dispatch delay (CUSUM: ~1 week)
    disc=(0.06, None),                                       # discount rate for multi-year O&M decisions
)

POLICY = dict(
    ded=(500.0, None),      # EUR per-occurrence PD deductible
    wait=(2.0, None),       # days BI waiting period
    limit=(12000.0, None),  # EUR per-occurrence property-damage limit (sum insured per inverter incl. installation)
    bi_period=(90.0, None), # days BI indemnity period
    coc=(0.06, None),       # cost-of-capital rate (Solvency II risk-margin convention)
    load=(0.15, None),      # expense loading
    q=(0.995, None),        # VaR level
)

SYSTEMIC = dict(
    sigma_z=(0.15, ("U", 0.05, 0.30)),   # annual common frailty (lognormal sd)
    p_E=(0.02, ("U", 0.005, 0.04)),      # annual probability of a serial-defect regime
    k_E=(2.0, ("U", 1.5, 3.0)),          # hazard multiplier in that regime
    sigma_T=(0.4, None),                 # K, inter-annual ambient anomaly sd
)

FLEET = dict(
    n_units=500, n_plants=10,
    site_sd=(0.7, None),                 # K, plant-level ambient/installation offset sd
    anom_share=(0.05, ("U", 0.02, 0.10)),
    anom_dbeta=((1.0, 3.0), None),       # K/kW, cooling degradation range of affected units
)

QNIGHT = dict(kvar=85.0, hours=(18.4, 6.07))

# Climate stress. Heat years: a regional heat season (today's 1-in-10-year event) of D days at +dT_H above the
# normal operating temperatures. Warming levels follow IPCC AR6 WGI SPM Fig. SPM.6 (10-year hot extremes over land:
# frequency x2.8 / x5.6 / x9.4 and intensity +1.2 / +2.6 / +5.1 K relative to 1850-1900 at 1 / 2 / 4 degC warming),
# expressed relative to today (1 degC): frequency x1 / x2.0 / x3.36, heat seasons 0 / +1.4 / +3.9 K hotter than today's
# (AR6 intensities already include the mean warming), and a chronic mean shift of 0 / +1 / +3 K. Warming levels are
# applied from inception as stress tests, not as projections for the policy horizon.
CLIMATE = dict(
    E_r=(4640.0, ("U", 0.0, 8100.0)),    # K, temperature sensitivity of stress-independent failures (0-0.7 eV)
    p_H0=(0.10, None),                   # today's annual probability of a regional heat season
    D=(42.0, ("U", 21.0, 63.0)),         # days of the heat season
    dT_H0=(4.0, ("U", 3.0, 5.0)),        # K, heat-season anomaly today
    levels={"today": (0.0, 1.0, 0.0), "2C": (1.0, 5.6 / 2.8, 1.4), "4C": (3.0, 9.4 / 2.8, 3.9)},
    n_regions_div=5,                     # diversified portfolio: plants spread over 5 independent heat regions
    crn_seed=20261001,                   # common random numbers for capital comparisons
)

COMPARE = dict(exp_years=5, dt_noise=True)   # experience-rating history; twin estimation noise

# Seasonal reconstruction of a full year (seasonal.py, stage2b_annual.py). Site: Nusa Penida, Bali (about 8.7 S,
# 115.6 E); logger time is WITA (UTC+8): production starts about 10 min after sunrise and its midpoint lies within
# 10 min of solar noon. Monthly normals of Denpasar/Ngurah Rai (WMO 1991-2020, compiled by Starlings Roost Weather):
# daily mean temperature, sunshine hours (monthly totals / days) and rain days. Relative clearness from
# Angstrom-Prescott with the FAO-56 coefficients, k = (a + b n/N) / (a + b). Modules assumed tilted 10 deg to north.
SEASON = dict(
    lat=-8.72, lon=115.56, tz=8, surfaces=[(10.0, 0.0, 1.0)],
    t_mean=(27.9, 27.9, 28.0, 28.1, 27.7, 27.1, 26.5, 26.2, 26.7, 27.6, 28.1, 27.9),
    sun_hours=(6.35, 6.74, 7.16, 7.93, 8.54, 7.99, 8.47, 8.95, 8.99, 9.07, 8.21, 6.01),
    rain_days=(18.8, 16.5, 13.3, 8.8, 6.5, 4.7, 3.3, 1.9, 2.8, 4.8, 10.3, 15.9),
    angstrom=(0.25, 0.50),
    cloud_amp=(1.0, ("U", 0.5, 1.5)),    # scaling of the monthly clearness anomaly (sensitivity)
    sigma_win=(0.10, ("U", 0.0, 0.20)),  # per-unit log error of relative stress, window vs year (NIST spring windows)
)
# Site records of the same plant (companion study BASE-PV, Putra et al. 2026). The plant's O&M disturbance log
# (data/site/Data_Gangguan.xlsx, 40 entries, Mar 2024 - export 14 Jul 2026) records 22 external grid disturbances,
# 11 maintenance works and 7 internal faults: one combiner box, broken PV modules, four BESS events and ONE inverter
# event, "Gangguan MCCB Inverter 4" (breaker fault of inverter 4) from 14 Jun 2026, still open after 29.4 days at the
# export. BASE-PV's 30 inverter-event days (core irradiance domain) with a mean plant production reduction of 3.49%
# (95% CI 1.45-5.49%) and 18.64 MWh are this one event. Stage 5 uses it as an observed failure count (1) with a
# right-censored downtime (>= 29.4 days) over the window Jan 2024 - 14 Jul 2026. Plant commissioned October 2022.
# The operator identified "Inverter 4" as serial ES2230160780 and the cause as a burnt terminal at the unit's output
# breaker; no maintenance was carried out on the unit in the period (communication of 6 Oct 2026).
SITE = dict(t_start=1.21, t_end=3.75, t_event=3.66, n_failures=1, downtime_censored_days=29.4, n_units=18,
            event_days=30.0, reduction=(0.0349, 0.0145, 0.0549), energy_mwh=18.64, plr=0.0137, n_sim=4000,
            failed_sn="ES2230160780", event_date="2026-06-14")

# Learning from claims (stage 9): claim histories of 1-20 portfolio-years under each risk-generating process; prior on
# the exponent gamma of the DT frequency relativity (centred at 1 = full reliance on the twin) and on the class failure
# frequency (gamma distribution with the class mean and the log-s.d. of the base-rate prior as coefficient of variation).
LEARN = dict(years=[1, 2, 3, 5, 10, 20], n_rep=400, s_gamma=0.5, s_gamma_sens=(0.25, 0.5, 1.0), lam0_cv=0.42,
             gamma_grid=(-2.0, 4.0, 0.01), ridge=1e-6)

PROFILE = "annual"                        # "annual" (reconstructed year) or "window" (36 measured days)

GRID_RJH = MISSION["r_jh"][1][1]


def central(block):
    return {k: v[0] for k, v in block.items() if not isinstance(v, (int, float, str))} | \
           {k: v for k, v in block.items() if isinstance(v, (int, float, str))}
