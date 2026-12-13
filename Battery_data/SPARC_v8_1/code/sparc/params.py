"""All model constants of SPARC.

Values marked [MS] are given in the manuscript (Appendix A, tables of constants, failure rates, claim size and
other parameters); [earlier version] marks details taken from an earlier version of the manuscript.  Values marked [ASSUMED]
are not specified there; each one is listed with its reason in ASSUMPTIONS.md.  Values marked
[CALIBRATED] are unspecified quantities fitted once (see sparc/calibrate.py) so that the year-8
capacity, H_bat and H_pcs of the three duties come close to Table III of the manuscript; they are
then frozen for every experiment.
"""
from dataclasses import dataclass, field
import numpy as np

R_GAS = 8.314462618          # J/(mol K)
T_REF_K = 298.15             # [MS] reference temperature of the aging Arrhenius factors
HOURS_PER_YEAR = 8760
N_YEARS = 8
PERIOD_YEARS = 0.5           # [MS] six-month periods
N_PERIODS = 16               # [MS]
HOURS_PER_PERIOD = HOURS_PER_YEAR // 2
N_HOURS = HOURS_PER_YEAR * N_YEARS


@dataclass
class PlantParams:
    n_sections: int = 50                 # [MS]
    n_strings: int = 4                   # [ASSUMED] "a few series strings" per section
    p_rated_mw: float = 1.0              # [MS] section power
    e_rated_mwh: float = 2.0             # [v7] two-hour sections, as in the ISGT profiles (v6: 1.08)
    site_value_eur: float = 27.8e6       # [v7] v6 value 19.5 MEUR with its energy half scaled to 2 h (ATB cost split)
    grid_rows: int = 5                   # [earlier version] 5 x 10 container grid
    grid_cols: int = 10
    eta_roundtrip: float = 0.92          # [ASSUMED] for the SOC bookkeeping of the dispatch


@dataclass
class AgingParams:
    # --- battery, Appendix A [MS]
    k_cal: float = 3.694e-4              # per sqrt(hour): t is in hours since the string was installed
    E_cal: float = 20.592e3              # [v7] J/mol, Schimpe et al. 2018 (v6: 27.63e3)
    k_cyc: float = 3.566e-4              # [v7] per sqrt(EFC): Schimpe's 1.456e-4 per sqrt(Ah) on a 3 Ah cell, both
                                         #      directions counted (1 EFC = 6 Ah), at 1C and 25 degC (v6: 2.80e-3)
    E_cyc: float = 32.699e3              # J/mol
    E_LT: float = 55.546e3               # J/mol
    knee_a: float = 0.65                 # K_i = 1 + 0.65 (q/0.2)^1.6 + 0.45 (r-1)
    knee_q: float = 0.20
    knee_exp: float = 1.6
    knee_r: float = 0.45
    knee_qnorm_cap: float = 2.0          # [ASSUMED] bound on q/0.2 inside K ("bounded in the implementation")
    hbat_wq: float = 0.68                # H_bat weights and normalizers [MS]
    hbat_wr: float = 0.32
    hbat_qn: float = 0.20
    hbat_rn: float = 0.65
    h_clip: float = 0.995
    # --- unspecified battery pieces
    r_growth_c: float = 2.05             # [CALIBRATED from Table III / defect table] r = 1 + c q
    f_soc_scale: float = 1.0             # [v7] f_SOC(s) = scale * (0.4 + 1.2 s), one at 50 % SOC (v6 fitted: 0.41915)
    f_c_scale: float = 1.0               # [v7] f_C(C) = scale * min(C, 2)^c_rate_exp (v6 fitted: 2.01664)
    c_rate_exp: float = 0.0              # [v7] no C-rate term, as in Schimpe's high-temperature cycle term (v6: 0.5)
    T_LT_C: float = 15.0                 # [ASSUMED] f_LT acts below this cell temperature when charging
    f_lt_max_extra: float = 1.0          # [ASSUMED] f_LT in [1, 2]
    q0_low: float = 0.003                # [ASSUMED] initial string capacity loss ~ U(q0_low, q0_high)
    q0_high: float = 0.0065
    string_rate_sigma: float = 0.03      # [ASSUMED] lognormal spread of string aging rates
    # --- PCS, Appendix A [MS]
    d0: float = 2.0e-5                   # per hour
    nu: float = 2.1
    eta: float = 0.55
    b: float = 1.20
    Tj_ref_C: float = 105.0
    Tj_offset: float = 55.0
    Tj_slope: float = 40.0
    hpcs_scale: float = 0.28
    E_pcs: float = 22.52e3               # [CALIBRATED] activation energy of A_pcs (J/mol)
    W0: float = 0.0085                   # [ASSUMED] commissioning damage, gives H_pcs(0) = 0.030
    # --- converter damage law [v7]: "load" = v6 law d0 s^nu A(Tj) (1 + eta dP) b; "thermal" = d0 A(Tj) b;
    #     "cycling" = d0 sum_q (dTj_q / Tj_slope)^cyc_exp A(Tj) b over quarter-hour junction swings (LESIT form).
    #     d0 of thermal and cycling is set so that the combined duty without reactive power reaches the same
    #     year-8 converter condition as under the load law (code/calibrate_pcs_laws.py).
    pcs_law: str = "load"                # [v7] reference law; thermal and cycling are the alternatives ("mixed": 1/3 each)
    d0_thermal: float = 1.716259702696936e-06   # per hour, from calibrate_pcs_laws.py
    d0_cycling: float = 6.553137737732148e-05    # per full 0-1 p.u. swing, from calibrate_pcs_laws.py
    cyc_exp: float = 5.0                 # LESIT exponent of the junction swing


@dataclass
class ThermalParams:
    T_setpoint_C: float = 25.0           # [ASSUMED] HVAC cooling set point (container air)
    T_floor_C: float = 12.0              # [ASSUMED] HVAC heating floor
    internal_gain_K: float = 3.0         # [ASSUMED] solar + auxiliary gains above intake air
    string_gradient_K: float = 0.6       # [ASSUMED] vertical gradient per string level (top strings hotter)
    # cooling levels: (Joule rise of the cells at 1 p.u. [K], derate per K above set point, heatwave derate,
    #                  standing cell-to-air rise from equipment heat [K])
    cooling: dict = field(default_factory=lambda: {
        "standard": (1.46, 0.030, 0.45, 2.0),    # [MS] derate 0.030 per K; 0.45 in heatwaves; rest [ASSUMED]
                                                  # [v7] Joule rise 5.0 K at 1 p.u. for 1.08 h scaled by (1.08/2)^2
        "enhanced": (3.8, 0.026, 0.41, 1.35),     # [ASSUMED] tuned to the stated 2.6 K peak reduction
        "highperf": (3.0, 0.0225, 0.37, 0.85),     # [ASSUMED] tuned to the stated 4.8 K peak reduction
    })
    derate_max: float = 0.9              # [ASSUMED]
    aisle_fraction: float = 0.30         # [ASSUMED] share of the placement offset due to aisle confinement
    aisle_length_m: float = 0.7          # [ASSUMED] saturation length of the aisle effect above 0.9 m


@dataclass
class HazardParams:
    # Table VII [MS]: alpha, beta, theta, delta for bat, pcs, ctrl, bos
    alpha: tuple = (0.0040, 0.0060, 0.0120, 0.0080)
    beta: tuple = (0.010, 0.012, 0.030, 0.020)
    theta: tuple = (1.5, 1.5, 1.2, 1.5)
    delta: tuple = (0.0009, 0.0017, 0.0, 0.0)
    g_abs: tuple = (1.30, 2.40)
    g_rel: tuple = (0.90, 1.20)
    cond_clip: tuple = (0.30, 8.0)       # [MS] limits of the condition term
    rate_cap: float = 0.45               # [MS] per year, total rate of a section
    g_coef: float = 0.8                  # [MS] g_i
    g_clip: tuple = (0.5, 3.5)
    hum_coef: float = 0.15               # [MS]
    hum_norm_h: float = 720.0
    hum_cap: float = 2.0
    heat_coef: float = 0.12              # [MS]
    heat_norm_h: float = 240.0
    heat_cap: float = 3.0
    rh_threshold: float = 90.0           # [MS]
    heat_threshold_C: float = 35.0       # [MS]
    kappa: dict = field(default_factory=lambda: {"FCR": 0.825, "Arbitrage": 1.10, "Combined": 1.65})


@dataclass
class LossParams:
    units_per_section: int = 4           # [MS]
    # damage fraction: one-inflated Beta [MS]
    beta_a: tuple = (2.0, 1.8, 1.3, 1.6)
    beta_b: tuple = (5.5, 6.5, 11.0, 8.0)
    p_tot0: tuple = (0.080, 0.030, 0.005, 0.020)
    tier_tot_mult: tuple = (1.0, 1.6, 2.6, 4.0)
    p_tot_cap: float = 0.6
    tier_out_mult: tuple = (1.0, 1.25, 1.7, 2.4)
    outage_mean_h: float = 72.0
    outage_sd_h: float = 48.0
    revenue_eur_mwh: float = 20.0        # [v7] EUR per MW and hour of outage, about 175 kEUR per MW-year (v6: 150)
    # insured values per unit, as multiples of the unit value [MS]; PCS = 1.25 x PCS share
    pcs_cost_share: float = 0.14         # [v7] same PCS value in EUR as v6 (0.20 of 19.5 MEUR) on the larger site value
    pcs_contingency: float = 1.25        # [MS]
    ctrl_value_mult: float = 0.35        # [MS]
    bos_value_mult: float = 0.45         # [MS]
    # severity score [MS]
    zeta_h: tuple = (1.55, 0.15, 0.62, 1.4)
    zeta_T: tuple = (1.45, 38.0, 14.0, 1.6)
    zeta_max: float = 3.0
    # common shock [MS]
    shock_sigma: float = 0.12
    shock_stress_p: float = 0.01
    shock_stress_mult: float = 1.75
    shock_nodes: int = 1000
    # FFT [MS] 8192 points; span [ASSUMED] 1.5 x site value -> step ~3.57 kEUR ("about 3.6 kEUR")
    fft_n: int = 8192
    deductible_keur: float = 0.0         # [ASSUMED] per-claim deductible on the combined claim (damage + lost revenue);
                                         #           0 in every result except text.deductible_sensitivity
    span_mult_site: float = 1.5
    # pricing [MS]
    alpha_cvar: float = 0.995
    expense: float = 0.12
    lam: float = 0.30


@dataclass
class EventParams:
    corrective_threshold: float = 0.45   # [MS] H_k threshold
    pm_start_y: float = 2.5              # [MS] preventive visits staggered over years 2.5-3.5
    pm_end_y: float = 3.5
    pm_hazard_factor: float = 0.85       # [ASSUMED] m_c after a verified service visit (all causes)
    defect_sections: tuple = tuple(range(20, 28))   # [ASSUMED] one delivery lot = 8 adjacent containers
    defect_aging_mult: float = 1.5       # [ASSUMED] hidden defect multiplier on the aging rate
    defect_hazard_factor: float = 2.5    # [ASSUMED] m_bat of a diagnosed defect lot (until replaced)
    defect_r_mult: float = 1.35          # [ASSUMED] extra resistance growth of defective cells
    defect_q0_extra: float = 0.02        # [ASSUMED] extra initial capacity loss of defective strings
    defect_replace_age: float = 0.5      # [MS] detected and replaced after the first period
    service_start_y: float = 4.0         # [MS] reactive power / FCR overlay from year 4
    q_pu: float = 0.9                    # [MS]
    q_hours: tuple = (8, 17)             # [earlier version] 08:00-17:00, nine hours
    trend_K: float = 2.0                 # [MS]
    heatwave_K: float = 8.0              # [MS]
    heatwave_weeks: float = 5.0          # [MS]
    heatwave_end_y: tuple = (2.5, 5.5)   # [brief] heatwaves end at years 2.5 and 5.5


@dataclass
class Params:
    plant: PlantParams = field(default_factory=PlantParams)
    aging: AgingParams = field(default_factory=AgingParams)
    thermal: ThermalParams = field(default_factory=ThermalParams)
    hazard: HazardParams = field(default_factory=HazardParams)
    loss: LossParams = field(default_factory=LossParams)
    events: EventParams = field(default_factory=EventParams)
    seed: int = 42                       # [MS] master seed; every random stream is derived from it
    inputs: str = "real"                 # [v7] "real": ISGT 2024 profiles + M5BAT one-second FCR; "synthetic": v6

    @property
    def unit_value_keur(self):
        return self.plant.site_value_eur / self.plant.n_sections / self.loss.units_per_section / 1e3

    @property
    def unit_power_mw(self):
        return self.plant.p_rated_mw / self.loss.units_per_section

    def insured_values_keur(self):
        u = self.unit_value_keur
        L = self.loss
        return np.array([u, L.pcs_contingency * L.pcs_cost_share * u, L.ctrl_value_mult * u, L.bos_value_mult * u])


CAUSES = ("Battery", "PCS", "Controls", "BOS")
DUTIES = ("FCR", "Arbitrage", "Combined")


def v6_params() -> Params:
    """The v6 parameter set with the synthetic hourly inputs (kept for the regression tests)."""
    from dataclasses import replace
    p = Params()
    th = p.thermal
    cooling = dict(th.cooling)
    cooling["standard"] = (5.0,) + tuple(cooling["standard"][1:])
    return replace(p, inputs="synthetic",
                   plant=replace(p.plant, e_rated_mwh=1.08, site_value_eur=19.5e6),
                   aging=replace(p.aging, E_cal=27.63e3, k_cyc=2.80e-3, f_soc_scale=0.41915, f_c_scale=2.01664,
                                 c_rate_exp=0.5, pcs_law="load"),
                   thermal=replace(th, cooling=cooling),
                   loss=replace(p.loss, revenue_eur_mwh=150.0, pcs_cost_share=0.20))
