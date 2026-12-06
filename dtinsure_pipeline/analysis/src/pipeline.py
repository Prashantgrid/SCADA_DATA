"""From stored mission profiles to acceleration factors, fleet emulation, expected losses and premiums.
Shared by the central analysis (stage 3) and the probabilistic sensitivity analysis (stage 4)."""
import pickle

import numpy as np

import config as C
import insurance
import mission
import reliability

MECH = mission.MECH


class Stress:
    """Mission profiles of the measured units (cycles per r_jh grid value, operating-temperature histograms)."""

    def __init__(self, path):
        with open(path, "rb") as f:
            S = pickle.load(f)
        self.SN, self.scen, self.grid = S["SN"], S["scen"], S["grid"]
        self.valid_days = S["valid"].sum(axis=1).astype(float)
        # collapse to totals (no day index needed outside stage 2); cycles that start on days without data
        # (gap interpolation) are dropped, exactly as in stage 2
        self.cyc = {}
        for k, v in S["cyc"].items():
            ok = S["valid"][self.SN.index(k[0])][v["day"].astype(int)] if len(v["n"]) else np.zeros(0, bool)
            self.cyc[k] = tuple(v[c].astype(float)[ok] for c in ("dT", "Tmin", "Tmax", "n"))
        self.hist = {k: v.sum(axis=0).astype(float) for k, v in S["hist"].items()}
        self.extra = S["extra"]

    def hist_base(self, s):
        """Operating-temperature histogram of unit s under measured operation (used for random failures)."""
        return self.hist[(s, "base")]

    def rates(self, p, r, sname):
        """Mean damage per valid day, (units, 3)."""
        out = np.zeros((len(self.SN), 3))
        ea = np.exp(-p["Ea_a"] / (mission.TMID + mission.K0))
        for k, s in enumerate(self.SN):
            dT, Tmin, Tmax, n = self.cyc[(s, sname, r)]
            if len(n):
                out[k, 0] = np.sum(n * dT ** p["b1"] * np.exp(-p["b2"] / (Tmin + mission.K0)))
                out[k, 1] = np.sum(n * dT ** p["n_cm"] * np.exp(-p["Ea_s"] / (Tmax + mission.K0)))
            out[k, 2] = self.hist[(s, sname)] @ ea
        return out / self.valid_days[:, None]

    def A(self, p, r, scens):
        """Mechanism acceleration factors relative to the fleet-median measured unit under measured operation."""
        base = self.rates(p, r, "base")
        ref = np.median(base, axis=0)
        return {sn: (base if sn == "base" else self.rates(p, r, sn)) / ref for sn in scens}


class AnnualStress(Stress):
    """Reconstructed annual mission profiles (stage 2b) with the window profiles as fallback.

    base: weighted annual cycles and histogram; ambient-shift scenarios 'ambX': exact level shifts of the annual
    profile; operating-policy scenarios: annual base times their window ratio to the window base (same weather).
    Rates are per day of the year. `amp` (cloud-seasonality amplitude, 0.5-1.5) rescales the base rates by the
    ratio of the stored amplitude variants at the central r_jh (log-linear interpolation)."""

    AMB = {"amb1": 1.0, "amb2": 2.0, "amb4": 4.0, "amb6": 6.0, "amb8": 8.0, "amb10": 10.0, "amb12": 12.0}

    def __init__(self, path_window, path_annual):
        super().__init__(path_window)
        with open(path_annual, "rb") as f:
            A = pickle.load(f)
        self.acyc = {k: tuple(v[:, j].astype(float) for j in range(4)) for k, v in A["cyc"].items()}
        self.ahist = {s: np.asarray(v, float) for s, v in A["hist"].items()}
        self.alt = {k: (tuple(v[0][:, j].astype(float) for j in range(4)), np.asarray(v[1], float))
                    for k, v in A.get("alt", {}).items()}
        self.e_ratio = np.array([A["e_year"][s] / A["e_win"][s] for s in self.SN])
        self.amp = 1.0
        self._amp_cache = {}

    def _annual(self, p, r, shift=0.0, cyc=None, hist=None):
        out = np.zeros((len(self.SN), 3))
        ea = np.exp(-p["Ea_a"] / (mission.TMID + shift + mission.K0))
        for k, s in enumerate(self.SN):
            dT, Tmin, Tmax, n = (cyc or self.acyc)[(s, r)] if cyc is None else cyc[s]
            if len(n):
                out[k, 0] = np.sum(n * dT ** p["b1"] * np.exp(-p["b2"] / (Tmin + shift + mission.K0)))
                out[k, 1] = np.sum(n * dT ** p["n_cm"] * np.exp(-p["Ea_s"] / (Tmax + shift + mission.K0)))
            out[k, 2] = (self.ahist[s] if hist is None else hist[s]) @ ea
        return out / 365.25

    def hist_base(self, s):
        return self.ahist[s]

    def _amp_factor(self, p):
        if abs(self.amp - 1.0) < 1e-9 or not self.alt:
            return 1.0
        key = (self.amp,) + tuple(sorted(p.items()))
        if key not in self._amp_cache:
            rc = C.MISSION["r_jh"][0]
            base = self._annual(p, rc)
            f = {}
            for a in (0.5, 1.5):
                f[a] = np.log(self._annual(p, rc, cyc={s: self.alt[(a, s)][0] for s in self.SN},
                                           hist={s: self.alt[(a, s)][1] for s in self.SN}) / base)
            x = self.amp
            lf = f[0.5] * (1.0 - x) / 0.5 if x < 1.0 else f[1.5] * (x - 1.0) / 0.5
            self._amp_cache = {key: np.exp(lf)}
        return self._amp_cache[key]

    def rates(self, p, r, sname, _wbase=None):
        fac = self._amp_factor(p)
        if sname == "base":
            return self._annual(p, r) * fac
        if sname in self.AMB:
            return self._annual(p, r, shift=self.AMB[sname]) * fac
        wb = Stress.rates(self, p, r, "base") if _wbase is None else _wbase
        return self._annual(p, r) * fac * Stress.rates(self, p, r, sname) / wb

    def A(self, p, r, scens):
        base = self.rates(p, r, "base")
        ref = np.median(base, axis=0)
        wb = Stress.rates(self, p, r, "base")
        return {sn: (base if sn == "base" else self.rates(p, r, sn, _wbase=wb)) / ref for sn in scens}


def load_stress(out_dir):
    """Stress object used by stages 3 and 4: reconstructed year (config.PROFILE = 'annual') or the 36-day window."""
    from pathlib import Path
    out_dir = Path(out_dir)
    if C.PROFILE == "annual" and (out_dir / "annual_profiles.pkl").exists():
        return AnnualStress(out_dir / "mission_profiles.pkl", out_dir / "annual_profiles.pkl")
    return Stress(out_dir / "mission_profiles.pkl")


# ---------------------------------------------------------------- synthetic fleet (smoothed bootstrap)
def build_fleet(SN, theta, beta, e_day, parents, rng, n_units=500, n_plants=10, site_sd=0.7,
                anom_share=0.05, anom_dbeta=(1.0, 3.0), bw_from=None):
    """Synthetic portfolio built from the measured units (parents). Each synthetic unit inherits its parent's
    measured load, curtailment and operating mode, plus a smoothed-bootstrap perturbation of the thermal offset
    and resistance (Silverman bandwidth over healthy parents) and a plant-level temperature offset. A share of
    units carries a cooling degradation (Delta beta) of the kind detected in the SCADA data."""
    pidx = np.array([SN.index(p) for p in parents])
    bidx = pidx if bw_from is None else np.array([SN.index(p) for p in bw_from])
    th, be = np.asarray(theta)[bidx], np.asarray(beta)[bidx]
    silver = lambda x: 0.9 * min(x.std(ddof=1), np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.34) * len(x) ** -0.2
    bw_t, bw_b = silver(th), silver(be)
    par = rng.choice(pidx, n_units)
    plant = np.repeat(np.arange(n_plants), int(np.ceil(n_units / n_plants)))[:n_units]
    site = rng.normal(0.0, site_sd, n_plants)[plant]
    dth = rng.normal(0.0, bw_t, n_units) + site
    dbe = rng.normal(0.0, bw_b, n_units)
    anom = rng.random(n_units) < anom_share
    dbe_a = np.where(anom, rng.uniform(*anom_dbeta, n_units), 0.0)
    return dict(parent=par, plant=plant, dth=dth, dbe=dbe, dbe_a=dbe_a, anom=anom,
                beta_true=np.asarray(beta)[par] + dbe + dbe_a, e_day=np.asarray(e_day)[par],
                bw=(bw_t, bw_b))


def emulate(Am, fleet, sname, dbeta_extra=0.0):
    """Log-linear emulator of fleet acceleration factors (units, 3):
        log A_j = log A_p(s) + g_theta,p * dtheta_j + interp_beta,p(dbeta_j),
    with the temperature gradient from the +1 K scenario and a piecewise-linear beta response from the
    {-0.5, 0, +0.5, +2} K/kW scenarios (linear extrapolation outside)."""
    p = fleet["parent"]
    la = np.log(Am[sname][p])
    g_t = np.log(Am["amb1"][p] / Am["base"][p])
    db = fleet["dbe"] + fleet["dbe_a"] + dbeta_extra
    x = np.array([-0.5, 0.0, 0.5, 2.0])
    Y = np.stack([np.log(Am[s][p] / Am["base"][p]) for s in ("dbetam", "base", "dbeta", "dbeta2")], axis=0)
    out = np.empty_like(la)
    for m in range(3):
        y = Y[:, :, m]                                   # (4, n)
        lo = db < 0
        mid = (db >= 0) & (db <= 0.5)
        hi = db > 0.5
        v = np.empty(len(db))
        v[lo] = y[1, lo] + (y[1, lo] - y[0, lo]) / 0.5 * db[lo]
        v[mid] = y[1, mid] + (y[2, mid] - y[1, mid]) / 0.5 * db[mid]
        v[hi] = y[2, hi] + (y[3, hi] - y[2, hi]) / 1.5 * (db[hi] - 0.5)
        out[:, m] = la[:, m] + g_t[:, m] * fleet["dth"] + v
    return np.exp(out)


# ---------------------------------------------------------------- losses and premiums
def policy_year(A, rp, t0=None, years=1.0, A_past=None):
    lam_r, eta = reliability.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
    t0 = C.RELIAB["t0"][0] if t0 is None else t0
    return reliability.expected_events(t0, t0 + years, A, rp["psi"], lam_r, eta, rp["kappa"], A_past)


def sev_params(cp, pol):
    return dict(pd=np.array(C.COST["pd"][0]) * cp.get("pd_scale", 1.0),
                dt_mean=np.array(C.COST["dt_mean"][0]) * cp.get("dt_scale", 1.0),
                dt_cv=C.COST["dt_cv"][0], cls_p=np.array(C.RELIAB["cls_p"][0]),
                ded=pol["ded"], wait=pol["wait"], price=cp["price"],
                limit=pol.get("limit", np.inf), bi_period=pol.get("bi_period", np.inf))


def expected_loss(Lam, e_day, sev):
    m = insurance.event_moments(sev["pd"], sev["dt_mean"], sev["dt_cv"], sev["cls_p"], sev["ded"], sev["wait"],
                                e_day, sev["price"], sev.get("limit", np.inf), sev.get("bi_period", np.inf))
    return dict(ins=Lam * m["ins"], gu=Lam * m["gu"], ret=Lam * m["ret"], per_event=m)


def central_params():
    mp = {k: C.MISSION[k][0] for k in ("b1", "b2", "n_cm", "Ea_s", "Ea_a")}
    rp = {k: C.RELIAB[k][0] for k in ("lam_bar", "rho_w", "psi", "kappa")}
    cp = dict(price=C.COST["price"][0], pd_scale=1.0, dt_scale=1.0, svc_cost=C.COST["svc_cost"][0],
              svc_eff=C.COST["svc_eff"][0], r_esc=C.COST["r_esc"][0])
    sp = {k: C.SYSTEMIC[k][0] for k in ("sigma_z", "p_E", "k_E")}
    pol = {k: C.POLICY[k][0] for k in C.POLICY}
    return dict(mp=mp, r=C.MISSION["r_jh"][0], w=np.array(C.MISSION["w"][0]), rp=rp, cp=cp, sp=sp, pol=pol,
                anom_share=C.FLEET["anom_share"][0])
