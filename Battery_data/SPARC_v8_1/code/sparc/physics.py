"""Hourly condition simulation: thermal model, battery aging (weakest-string rule), PCS damage, events.

Vectorized over sections (50) and strings (4); the only sequential part is the hourly recursion of the
capacity loss, because the late-life factor K_i depends on the current state (Appendix A).

Time convention (manuscript Sec. III-C): period k = 1..16 covers ages [0.5(k-1), 0.5k] and is labelled
t = 0.5k.  The condition used to price period k is the state at its start; the exposures (humidity hours,
heat hours, peak cell temperature) are those of period k itself.
"""
from dataclasses import dataclass, field, replace
import numpy as np

from .params import (Params, R_GAS, T_REF_K, HOURS_PER_YEAR, HOURS_PER_PERIOD, N_PERIODS)
from . import inputs as inp


@dataclass(frozen=True)
class Scenario:
    name: str = "Combined"
    duty: str = "Combined"            # FCR | Arbitrage | Combined | Reference
    overlay: str = ""                 # "" | reactive | fcr   (from service_start_y)
    climate: str = "baseline"         # baseline | trend | heatwave
    cooling: str = "standard"         # standard | enhanced | highperf
    aisle_m: float = 0.9
    maintenance: str = ""             # "" | preventive | corrective
    defect: str = ""                  # "" | noaction | replaced
    q_pu: float = None                # reactive power level (default EventParams.q_pu = 0.9)
    q_hours_per_day: float = None     # reactive hours per day from 08:00 (default 9); fractions alternate days
    switch_to: str = ""               # [v7] duty from service_start_y on (a plant that changes market mid-life)
    switch_y: float = None            # [v8] year of the change of duty or of the reactive service (default service_start_y)


@dataclass
class PhysicsResult:
    scenario: Scenario
    q: np.ndarray          # (17, S) weakest-string capacity loss at period starts (index 16 = age 8)
    r: np.ndarray          # (17, S) relative internal resistance
    H_bat: np.ndarray      # (17, S)
    H_pcs: np.ndarray      # (17, S)
    T_hum: np.ndarray      # (16,)   hours with RH > 90 % in the period
    T_heat: np.ndarray     # (16, S) hours with mean cell temperature >= 35 degC
    T_max: np.ndarray      # (16, S) peak cell temperature of the period
    m: np.ndarray          # (16, 4, S) defect / maintenance factors of the condition model
    replaced: np.ndarray   # (16,) sections replaced at the start of each period
    efc_day: float = 0.0
    age_bat: np.ndarray = None   # (17, S) age of the section's battery (years since its strings were renewed)
    age_pcs: np.ndarray = None   # (17, S) age of the section's PCS (years since it was renewed)
    offsets: np.ndarray = None
    extra: dict = field(default_factory=dict)


class Inputs:
    """Cache of the synthetic inputs, built once per process."""

    def __init__(self, params: Params):
        self.T, self.RH = inp.weather_year(params.seed)
        self.offsets09 = inp.placement_offsets()
        self.d15 = None          # duty -> (8760, 4) quarter-hour power (real inputs only)
        self.fcr_lib = None      # (n, 900) one-second FCR detail (real inputs only)
        self.fcr_idx = None
        if params.inputs == "real":
            r = inp.real_dispatch(params)
            self.d15 = {k: v[0] for k, v in r.items()}
            self.dispatch = {k: (v[0].mean(axis=1), v[1].mean(axis=1)) for k, v in r.items()}
            self.fcr_lib, self.fcr_idx = inp.fcr_detail(params)
        elif params.inputs == "synthetic":
            self.dispatch = inp.dispatch_profiles(params)
        else:
            raise ValueError(f"unknown inputs {params.inputs!r}")


def _arr(T_C, E):
    return np.exp(-E / R_GAS * (1.0 / (T_C + 273.15) - 1.0 / T_REF_K))


def h_bat(q, r, ap):
    return np.clip(ap.hbat_wq * q / ap.hbat_qn + ap.hbat_wr * (r - 1.0) / ap.hbat_rn, 0.0, ap.h_clip)


def h_pcs(W, ap):
    return np.clip(1.0 - np.exp(-W / ap.hpcs_scale), 0.0, ap.h_clip)


def _knee(qm, rm, ap):
    return 1.0 + ap.knee_a * np.minimum(qm / ap.knee_q, ap.knee_qnorm_cap) ** ap.knee_exp + ap.knee_r * (rm - 1.0)


def simulate(sc: Scenario, params: Params, inputs: Inputs) -> PhysicsResult:
    ap, th, ev, pl = params.aging, params.thermal, params.events, params.plant
    S, J = pl.n_sections, pl.n_strings
    seed = params.seed
    rng = np.random.default_rng(seed + 10)          # initial state: identical in every scenario
    rng_rep = np.random.default_rng(seed + 11)      # replacement strings
    q = rng.uniform(ap.q0_low, ap.q0_high, (S, J))
    rate_mult = np.exp(ap.string_rate_sigma * rng.standard_normal((S, J)))
    W = ap.W0 * (1.0 + 0.05 * rng.standard_normal(S))
    W_rec = np.zeros((N_PERIODS + 1, S))   # [v8] unclipped converter damage at the start of each period
    install_h = np.zeros((S, J))
    efc = np.zeros((S, J))
    rho = np.ones(S)                 # resistance-growth multiplier (defect)
    defect_mult = np.ones(S)
    m = np.ones((N_PERIODS, 4, S))
    pm_visit_h = np.full(S, -1, dtype=np.int64)
    if sc.defect:
        dsec = np.array(ev.defect_sections)
        defect_mult[dsec] = ev.defect_aging_mult
        rho[dsec] = ev.defect_r_mult
        q[dsec] += ev.defect_q0_extra
    if sc.maintenance == "preventive":
        frac = (np.arange(S) + 0.5) / S
        pm_visit_h = np.round((ev.pm_start_y + (ev.pm_end_y - ev.pm_start_y) * frac) * HOURS_PER_YEAR).astype(np.int64)

    offsets = inp.offsets_for_aisle(inputs.offsets09, sc.aisle_m, params)
    k_cell, dK, d_hw, rise0 = th.cooling[sc.cooling]
    grad = th.string_gradient_K * np.arange(J)
    P_base, soc_base = inputs.dispatch[sc.duty]
    P_comb, soc_comb = inputs.dispatch["Combined"]
    service_h = int(round((ev.service_start_y if sc.switch_y is None else sc.switch_y) * HOURS_PER_YEAR))
    hw_ranges = []
    if sc.climate == "heatwave":
        L = int(round(ev.heatwave_weeks * 7 * 24))
        for e in ev.heatwave_end_y:
            he = int(round(e * HOURS_PER_YEAR))
            hw_ranges.append((he - L, he))

    rec = {k: np.zeros((N_PERIODS + 1, S)) for k in ("q", "r", "H_bat", "H_pcs", "age_bat", "age_pcs")}
    bat_since = np.zeros(S)          # plant age (years) at which the battery / PCS of a section was renewed
    pcs_since = np.zeros(S)
    T_hum = np.zeros(N_PERIODS)
    T_heat = np.zeros((N_PERIODS, S))
    T_max = np.zeros((N_PERIODS, S))
    replaced = np.zeros(N_PERIODS, dtype=int)
    P_prev = 0.0
    s_prev = 0.0
    efc_total = 0.0
    q_mvarh = np.zeros(N_PERIODS)    # reactive energy per section in each period (Mvarh)
    s_max = 0.0                      # largest one-second apparent power (p.u.)

    def state():
        qm = q.max(axis=1)
        rm = 1.0 + ap.r_growth_c * rho * qm
        return qm, rm

    def fresh_strings(i):
        q[i] = rng_rep.uniform(ap.q0_low, ap.q0_high, J)
        efc[i] = 0.0

    for k in range(N_PERIODS):
        h0 = k * HOURS_PER_PERIOD
        idx = np.arange(h0, h0 + HOURS_PER_PERIOD)
        yi = idx % HOURS_PER_YEAR
        # ---------------------------------------------------------- events at the start of the period
        if sc.defect == "replaced" and k == int(round(ev.defect_replace_age / 0.5)):
            for i in ev.defect_sections:
                fresh_strings(i)
                install_h[i] = h0
                bat_since[i] = k * 0.5
                defect_mult[i] = 1.0
                rho[i] = 1.0
            replaced[k] += len(ev.defect_sections)
        if sc.maintenance == "corrective" and k > 0:
            qm, rm = state()
            Hk = np.maximum(h_bat(qm, rm, ap), h_pcs(W, ap))
            for i in np.where(Hk >= ev.corrective_threshold)[0]:
                fresh_strings(i)
                install_h[i] = h0
                bat_since[i] = pcs_since[i] = k * 0.5
                W[i] = ap.W0
                rho[i] = 1.0
                defect_mult[i] = 1.0
                replaced[k] += 1
        if sc.defect:
            live = np.array([i for i in ev.defect_sections if defect_mult[i] != 1.0], dtype=int)
            m[k][0, live] *= ev.defect_hazard_factor
        if sc.maintenance == "preventive":
            done = (pm_visit_h >= 0) & (pm_visit_h < h0)
            m[k][:, done] = ev.pm_hazard_factor
        qm, rm = state()
        rec["q"][k], rec["r"][k] = qm, rm
        rec["H_bat"][k], rec["H_pcs"][k] = h_bat(qm, rm, ap), h_pcs(W, ap)
        W_rec[k] = W
        rec["age_bat"][k], rec["age_pcs"][k] = k * 0.5 - bat_since, k * 0.5 - pcs_since

        # ---------------------------------------------------------- hourly inputs of the period
        P = P_base[yi].copy()
        soc = soc_base[yi].copy()
        Q = np.zeros_like(P)
        late = idx >= service_h
        D15 = inputs.d15
        P4 = D15[sc.duty][yi].copy() if D15 is not None else P[:, None].copy()   # (n, 4) quarter-hours
        if sc.switch_to:
            P_sw, soc_sw = inputs.dispatch[sc.switch_to]
            P[late] = P_sw[yi[late]]
            soc[late] = soc_sw[yi[late]]
            if D15 is not None:
                P4[late] = D15[sc.switch_to][yi[late]]
        if sc.overlay == "fcr":
            P[late] = P_comb[yi[late]]
            soc[late] = soc_comb[yi[late]]
            if D15 is not None:
                P4[late] = D15["Combined"][yi[late]]
        elif sc.overlay == "reactive":
            hod = idx % 24
            day = idx // 24
            q_lvl = ev.q_pu if sc.q_pu is None else sc.q_pu
            hrs = (ev.q_hours[1] - ev.q_hours[0]) if sc.q_hours_per_day is None else sc.q_hours_per_day
            n_h = np.floor(hrs * (day + 1)) - np.floor(hrs * day)        # e.g. 4.5 h/day -> 4 and 5 h, alternating
            on = late & (hod >= ev.q_hours[0]) & (hod < ev.q_hours[0] + n_h)
            # reactive power within the converter rating at the largest quarter-hour active power of the hour
            Q[on] = np.minimum(q_lvl, np.sqrt(np.maximum(1.0 - np.max(P4[on] ** 2, axis=1), 0.0)))
        q_mvarh[k] = float(Q.sum()) * pl.p_rated_mw
        # ---------------------------------------------------------- sub-hourly loading
        # Real inputs: quarter-hour dispatch plus one-second FCR detail (M5BAT).  Throughput, C-rate, Joule
        # heating, charging share and converter loading are hourly means of the one-second values.
        if inputs.fcr_lib is not None:
            c = np.full(len(idx), inp.FCR_SHARE[sc.duty])
            if sc.switch_to:
                c[late] = inp.FCR_SHARE[sc.switch_to]
            if sc.overlay == "fcr":
                c[late] = inp.FCR_SHARE["Combined"]
            sub = inputs.fcr_lib[inputs.fcr_idx[yi]]                 # (n, 4, 900)
            Ps = np.clip(P4[:, :, None] + c[:, None, None] * sub, -1.0, 1.0).astype(np.float32)
            del sub
            # [v8] active-power priority every second: reactive power yields where P and Q would exceed the rating
            Qs = np.minimum(Q.astype(np.float32)[:, None, None], np.sqrt(np.maximum(1.0 - Ps ** 2, 0.0)))
            q_mvarh[k] = float(Qs.sum()) / 3600.0 * pl.p_rated_mw
            ss = np.sqrt(Ps ** 2 + Qs ** 2) / pl.p_rated_mw
            s_max = max(s_max, float(ss.max()))
            del Qs
            s4 = ss.mean(axis=2)                                       # (n, 4) quarter-hour apparent power
            s = s4.mean(axis=1)
            s_nu = (ss ** ap.nu).reshape(len(idx), -1).mean(axis=1)
            absP_s = np.abs(Ps).reshape(len(idx), -1).mean(axis=1)
            P2_s = (Ps ** 2).reshape(len(idx), -1).mean(axis=1)
            chg_s = np.minimum(np.maximum(-Ps, 0.0), 1.0).reshape(len(idx), -1).mean(axis=1)
            del ss, Ps
        else:
            s4 = np.sqrt(P4 ** 2 + (Q ** 2)[:, None]) / pl.p_rated_mw
            s = s4.mean(axis=1)
            s_nu = (s4 ** ap.nu).mean(axis=1)
            absP_s = np.abs(P4).mean(axis=1)
            P2_s = (P4 ** 2).mean(axis=1)
            chg_s = np.minimum(np.maximum(-P4, 0.0), 1.0).mean(axis=1)
        Tamb = inputs.T[yi].copy()
        hw = np.zeros(len(idx), dtype=bool)
        if sc.climate == "trend":
            doy = (idx % HOURS_PER_YEAR) / 24.0
            w = np.maximum(np.cos(2 * np.pi * (doy - 196.0) / 365.0), 0.0) ** 2
            Tamb += ev.trend_K * (idx / HOURS_PER_YEAR / 8.0) * w
        for a, b in hw_ranges:
            hw |= (idx >= a) & (idx < b)
        Tamb[hw] += ev.heatwave_K

        # ---------------------------------------------------------- thermal model
        T_in = Tamb[:, None] + offsets[None, :]
        d = np.clip(dK * np.maximum(T_in - th.T_setpoint_C, 0.0), 0.0, th.derate_max)
        if hw.any():
            d[hw] = np.maximum(d[hw], d_hw)
        T_free = T_in + th.internal_gain_K
        T_air = T_free - (1.0 - d) * np.maximum(T_free - th.T_setpoint_C, 0.0)
        T_air = np.maximum(T_air, th.T_floor_C)
        T_sec = T_air + rise0 + k_cell * P2_s[:, None] * rm[None, :]   # equipment heat + Joule heating ~ P^2 r
        T_str = T_sec[:, :, None] + grad[None, None, :]
        T_mean = T_sec + grad.mean()
        T_hum[k] = np.sum(inputs.RH[yi] > params.hazard.rh_threshold)
        T_heat[k] = np.sum(T_mean >= params.hazard.heat_threshold_C, axis=0)
        T_max[k] = T_str.max(axis=(0, 2))

        # ---------------------------------------------------------- PCS damage (no state feedback)
        Tj = T_mean + ap.Tj_offset + ap.Tj_slope * s[:, None]
        A_pcs = np.exp(-ap.E_pcs / R_GAS * (1.0 / (Tj + 273.15) - 1.0 / (ap.Tj_ref_C + 273.15)))
        dP = np.abs(np.diff(np.concatenate(([P_prev], P)))) / pl.p_rated_mw
        P_prev = P[-1]
        law_w = {"load": (1.0, 0.0, 0.0), "thermal": (0.0, 1.0, 0.0), "cycling": (0.0, 0.0, 1.0),
                 "mixed": (1 / 3, 1 / 3, 1 / 3)}.get(ap.pcs_law)
        if law_w is None:
            raise ValueError(f"unknown pcs_law {ap.pcs_law!r}")
        dW = 0.0
        if law_w[0]:     # load: s^nu with junction-temperature Arrhenius and a ramp term (v6 law)
            dW = dW + law_w[0] * ap.d0 * s_nu[:, None] * A_pcs * (1.0 + ap.eta * dP)[:, None] * ap.b
        if law_w[1]:     # thermal: Arrhenius in junction temperature only
            dW = dW + law_w[1] * ap.d0_thermal * A_pcs * ap.b
        if law_w[2]:     # cycling: quarter-hour junction swings (dTj / Tj_slope)^cyc_exp, LESIT form
            sq = np.concatenate(([s_prev], s4.ravel()))
            swing = (np.abs(np.diff(sq)) ** ap.cyc_exp).reshape(len(idx), -1).sum(axis=1)
            dW = dW + law_w[2] * ap.d0_cycling * swing[:, None] * A_pcs * ap.b
        s_prev = float(s4.ravel()[-1])
        W += dW.sum(axis=0)

        # ---------------------------------------------------------- battery base increments
        A_cal = _arr(T_str, ap.E_cal)
        A_cyc = _arr(T_str, ap.E_cyc)
        f_soc = ap.f_soc_scale * (0.4 + 1.2 * soc)
        crate = absP_s * pl.p_rated_mw / pl.e_rated_mwh
        f_c = ap.f_c_scale * np.minimum(crate, 2.0) ** ap.c_rate_exp
        chg = chg_s
        lt = np.clip(np.exp(ap.E_LT / R_GAS * (1.0 / (T_str + 273.15) - 1.0 / (ap.T_LT_C + 273.15))) - 1.0, 0.0, 1.0)
        f_lt = 1.0 + ap.f_lt_max_extra * chg[:, None, None] * lt
        d_efc = absP_s * pl.p_rated_mw / (2.0 * pl.e_rated_mwh)
        efc_total += d_efc.sum()
        cal_fac = ap.k_cal * A_cal * f_soc[:, None, None]
        cyc_fac = ap.k_cyc * A_cyc * (f_c[:, None, None] * f_lt)

        def increments(inst, efc0, hours_from=0):
            t = (idx[hours_from:, None, None] - inst[None]).astype(float)
            t = np.maximum(t, 0.0)
            dsq_t = np.sqrt(t + 1.0) - np.sqrt(t)
            e_cum = efc0[None] + np.cumsum(d_efc[hours_from:])[:, None, None]
            dsq_e = np.sqrt(e_cum) - np.sqrt(e_cum - d_efc[hours_from:, None, None])
            return (cal_fac[hours_from:] * dsq_t + cyc_fac[hours_from:] * dsq_e) * (rate_mult * defect_mult[:, None])[None]

        base = increments(install_h, efc)
        visits = [(int(v - h0), i) for i, v in enumerate(pm_visit_h) if h0 <= v < h0 + HOURS_PER_PERIOD]
        visits.sort()
        Kc = _knee(qm, rm, ap)[:, None]
        cr = ap.r_growth_c * rho
        a1, qn, qcap, ex, kr = ap.knee_a, ap.knee_q, ap.knee_qnorm_cap, ap.knee_exp, ap.knee_r
        n = HOURS_PER_PERIOD
        vi = 0
        for hh in range(n):
            while vi < len(visits) and visits[vi][0] == hh:
                # preventive visit: the weakest string is replaced by a new one; cells balanced
                i = visits[vi][1]
                j = int(np.argmax(q[i]))
                q[i, j] = rng_rep.uniform(ap.q0_low, ap.q0_high)
                install_h[i, j] = h0 + hh
                inc = increments(install_h, np.zeros_like(efc), hh)   # new string: t and EFC restart at 0
                base[hh:, i, j] = inc[:, i, j]
                efc[i, j] = -d_efc[:hh].sum()          # end-of-period update then gives EFC since install
                qm_i = q[i].max()
                Kc[i, 0] = 1.0 + a1 * min(qm_i / qn, qcap) ** ex + kr * cr[i] * qm_i
                vi += 1
            q += Kc * base[hh]
            qmh = q.max(axis=1)
            Kc[:, 0] = 1.0 + a1 * np.minimum(qmh / qn, qcap) ** ex + kr * cr * qmh
        efc += d_efc.sum()

    qm, rm = state()
    rec["q"][N_PERIODS], rec["r"][N_PERIODS] = qm, rm
    rec["H_bat"][N_PERIODS], rec["H_pcs"][N_PERIODS] = h_bat(qm, rm, ap), h_pcs(W, ap)
    W_rec[N_PERIODS] = W
    rec["age_bat"][N_PERIODS], rec["age_pcs"][N_PERIODS] = N_PERIODS * 0.5 - bat_since, N_PERIODS * 0.5 - pcs_since
    return PhysicsResult(sc, rec["q"], rec["r"], rec["H_bat"], rec["H_pcs"], T_hum, T_heat, T_max, m,
                         replaced, efc_day=efc_total / (N_PERIODS * HOURS_PER_PERIOD / 24.0), offsets=offsets,
                         age_bat=rec["age_bat"], age_pcs=rec["age_pcs"], extra={"q_mvarh": q_mvarh, "s_max": s_max, "W_pcs": W_rec})
