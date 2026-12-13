"""Synthetic inputs: Saxony-like weather, dispatch profiles, and container placement.

DWD station data (Hoyerswerda, Goerlitz) are not reachable from the build machine, so the weather is a
documented synthetic year shaped on the climate of Upper Lusatia: annual mean 9.5 degC, January -1.2 degC,
July 20.3 degC, a larger daily range in summer, multi-day weather anomalies, yearly maximum 32.5 degC
(ASSUMPTIONS A1).  Dispatch profiles are stylised one-year hourly profiles; they replace the authors'
market-dispatch outputs.  All generators derive their streams from Params.seed, so every run gives identical
inputs.
"""
import json
import os
import numpy as np

from .params import HOURS_PER_YEAR, Params

_HERE = os.path.dirname(__file__)


# --------------------------------------------------------------------------------------- weather
def _read_csv(path):
    """Read a CSV with a header row into a dict of float arrays."""
    with open(path) as f:
        head = [c.strip() for c in f.readline().split(",")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {name: data[:, k] for k, name in enumerate(head)}


def weather_year(seed=42):
    """Hourly ambient temperature (degC) and relative humidity (%) for one representative year.

    If the environment variable SPARC_WEATHER_CSV names a file with columns temp_C and rh_pct
    (8,760 hourly rows, e.g. from DWD station records), that measured year is used instead of
    the synthetic one."""
    path = os.environ.get("SPARC_WEATHER_CSV")
    if path:
        w = _read_csv(path)
        T, RH = np.asarray(w["temp_C"], float), np.asarray(w["rh_pct"], float)
        if len(T) != HOURS_PER_YEAR:
            raise ValueError(f"{path}: expected {HOURS_PER_YEAR} hourly rows, got {len(T)}")
        return T, np.clip(RH, 0.0, 100.0)
    rng = np.random.default_rng(seed + 1)
    h = np.arange(HOURS_PER_YEAR)
    doy = h / 24.0
    hod = h % 24
    summer = 0.5 * (1 - np.cos(2 * np.pi * (doy - 15.0) / 365.0))       # 0 mid-Jan, 1 mid-Jul
    t_season = 9.3 - 9.55 * np.cos(2 * np.pi * (doy - 15.0) / 365.0)
    amp_day = 2.4 + 3.9 * summer                                         # half daily range
    t_diurnal = amp_day * np.cos(2 * np.pi * (hod - 15) / 24.0)
    # synoptic anomaly: daily AR(1), stationary sd 3.0 K, interpolated to hours
    nd = 366
    e = rng.standard_normal(nd)
    phi = 0.80
    a = np.zeros(nd)
    for d in range(1, nd):
        a[d] = phi * a[d - 1] + np.sqrt(1 - phi ** 2) * 3.0 * e[d]
    a_h = np.interp(doy, np.arange(nd), a) * (0.80 + 0.75 * summer)   # larger anomalies in summer
    t_noise = 0.4 * rng.standard_normal(HOURS_PER_YEAR)
    T = t_season + t_diurnal + a_h + t_noise
    # humidity from a dew point that follows the daily mean temperature (Magnus formula)
    day = (h // 24).astype(int)
    t_daymean = np.bincount(day, weights=T) / np.bincount(day)
    dep = 2.0 + 3.2 * summer[::24][: len(t_daymean)] + 1.2 * np.abs(rng.standard_normal(len(t_daymean)))
    td_day = t_daymean - dep
    Td = np.interp(doy, np.arange(len(td_day)) + 0.5, td_day)

    def es(x):
        return np.exp(17.62 * x / (243.12 + x))

    RH = np.clip(100.0 * es(Td) / es(T), 15.0, 100.0)
    return T, RH


# --------------------------------------------------------------------------------------- dispatch
def _soc_track(P, e_mwh, eta_rt, soc0, smin=0.05, smax=0.95):
    """Integrate SOC hour by hour, curtailing P where a limit would be crossed. P > 0 discharges."""
    ec = ed = np.sqrt(eta_rt)
    P = P.copy()
    soc = np.empty(len(P))
    s = soc0
    for k in range(len(P)):
        p = P[k]
        if p >= 0:
            de = p / ed
            if s - de / e_mwh < smin:
                de = max(s - smin, 0.0) * e_mwh
                p = de * ed
            s -= de / e_mwh
        else:
            de = -p * ec
            if s + de / e_mwh > smax:
                de = max(smax - s, 0.0) * e_mwh
                p = -de / ec
            s += de / e_mwh
        P[k] = p
        soc[k] = s
    return P, soc


def fcr_signal(seed=42):
    """Hourly mean FCR power (p.u.): AR(1) of hourly mean frequency deviations, zero mean."""
    rng = np.random.default_rng(seed + 2)
    n = HOURS_PER_YEAR
    x = np.zeros(n)
    phi = 0.6
    e = rng.standard_normal(n)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + np.sqrt(1 - phi ** 2) * 0.05 * e[k]
    return np.clip(x, -1, 1)


def arbitrage_raw(seed=42, cycles=(0, 1), depth_scale=1.0, intraday=True):
    """Day-ahead + intraday arbitrage: two partial cycles a day (night->morning, midday->evening) plus small
    intraday trades.  Hourly products spread each charge and discharge over several hours at partial power
    (0.15-0.45 p.u.), as when price spreads are flat across neighbouring hours.  The midday cycle is deeper in
    summer (solar price dip)."""
    rng = np.random.default_rng(seed + 3)
    n = HOURS_PER_YEAR
    P = np.zeros(n)
    windows = (((0, 6), (6, 10)), ((10, 16), (16, 23)))
    for d in range(365):
        s = 0.5 * (1 - np.cos(2 * np.pi * (d - 15) / 365))
        h0 = 24 * d
        depths = (rng.uniform(0.10, 0.55), float(np.clip(rng.uniform(0.25, 0.65) + 0.2 * s, 0, 0.9)))
        for ci, (depth, (wc, wd)) in enumerate(zip(depths, windows)):
            e = depth * depth_scale * 1.08                     # MWh delivered to the grid
            for (a, b), sign, pmax, energy in ((wc, -1, rng.uniform(0.15, 0.35), e / 0.92),
                                               (wd, +1, rng.uniform(0.20, 0.45), e)):
                nh = int(min(np.ceil(energy / pmax), b - a))
                start = rng.integers(a, b - nh + 1)
                if ci in cycles:
                    P[h0 + start:h0 + start + nh] += sign * energy / nh
        for _ in range(rng.integers(1, 3)):                    # intraday buy-then-sell pairs
            u = rng.uniform(0.05, 0.20)
            hb = rng.integers(0, 21)
            hs = rng.integers(hb + 1, 24)
            if intraday:
                P[h0 + hb] -= u
                P[h0 + hs] += u * 0.92
    return np.clip(P, -1, 1)


def _soc_track_dt(P, e_mwh, eta_rt, soc0, dt, smin=0.05, smax=0.95):
    """SOC tracking with a time step dt in hours (P in p.u. of a 1 MW section, > 0 discharges); P is curtailed
    where a limit would be crossed."""
    ec = ed = np.sqrt(eta_rt)
    P = P.copy()
    soc = np.empty(len(P))
    s = soc0
    for k in range(len(P)):
        p = P[k]
        if p >= 0:
            de = p * dt / ed
            if s - de / e_mwh < smin:
                de = max(s - smin, 0.0) * e_mwh
                p = de * ed / dt
            s -= de / e_mwh
        else:
            de = -p * dt * ec
            if s + de / e_mwh > smax:
                de = max(smax - s, 0.0) * e_mwh
                p = -de / ec / dt
            s += de / e_mwh
        P[k] = p
        soc[k] = s
    return P, soc


DERIVED = os.path.join(_HERE, "..", "..", "data", "derived")
FCR_SHARE = {"FCR": 1.0, "Arbitrage": 0.0, "Combined": 0.5}   # FCR commitment per unit of section power


def real_dispatch(params: Params, path=None):
    """Quarter-hour dispatch from data/derived/dispatch15.csv (code/prepare_inputs.py).

    Returns dict duty -> (P4, SOC4), each (8760, 4) in p.u. of section power (P > 0 discharges)."""
    path = path or os.environ.get("SPARC_DISPATCH15_CSV") or os.path.join(DERIVED, "dispatch15.csv")
    d = _read_csv(path)
    pl = params.plant
    out = {}
    for duty in FCR_SHARE:
        P15 = np.clip(np.asarray(d[duty], float), -1, 1)
        if len(P15) != 4 * HOURS_PER_YEAR:
            raise ValueError(f"{path}: expected {4 * HOURS_PER_YEAR} quarter-hour rows for {duty}")
        P15, soc15 = _soc_track_dt(P15, pl.e_rated_mwh, pl.eta_roundtrip, 0.5, 0.25)
        out[duty] = (P15.reshape(HOURS_PER_YEAR, 4), soc15.reshape(HOURS_PER_YEAR, 4))
    return out


def fcr_detail(params: Params, path=None):
    """One-second FCR detail: library (n, 900) of M5BAT deviations from the quarter-hour mean, p.u. of the
    commitment, and a fixed random draw (8760, 4) of library rows for the quarter-hours of the year."""
    path = path or os.environ.get("SPARC_FCR_LIB") or os.path.join(DERIVED, "fcr_residual_lib.npy")
    lib = np.load(path)
    rng = np.random.default_rng(params.seed + 7)
    return lib, rng.integers(0, lib.shape[0], size=(HOURS_PER_YEAR, 4))


def dispatch_profiles(params: Params):
    """Return dict duty -> (P, SOC) for one year, P in p.u. of rated power (positive = discharge).

    If the environment variable SPARC_DISPATCH_CSV names a file with columns FCR, Arbitrage,
    Combined and Reference (8,760 hourly rows of active power in p.u., positive = discharge),
    those measured or optimized schedules are used, and the state of charge is tracked from them."""
    pl = params.plant
    seed = params.seed
    path = os.environ.get("SPARC_DISPATCH_CSV")
    if path:
        d = _read_csv(path)
        out = {}
        for duty in ("FCR", "Arbitrage", "Combined", "Reference"):
            P = np.clip(np.asarray(d[duty], float), -1, 1)
            if len(P) != HOURS_PER_YEAR:
                raise ValueError(f"{path}: expected {HOURS_PER_YEAR} hourly rows for {duty}")
            out[duty] = _soc_track(P, pl.e_rated_mwh, pl.eta_roundtrip, 0.5)
        return out
    fcr = fcr_signal(seed)
    arb = arbitrage_raw(seed)
    out = {}
    # FCR only: SOC managed around 0.5 by a slow recharge term
    P = np.zeros_like(fcr)
    soc = np.zeros_like(fcr)
    s = 0.5
    ec = np.sqrt(pl.eta_roundtrip)
    for k in range(len(fcr)):
        p = fcr[k] + 0.5 * (s - 0.5)
        p = float(np.clip(p, -1, 1))
        s = s - (p / ec if p >= 0 else p * ec) / pl.e_rated_mwh
        s = min(max(s, 0.05), 0.95)
        P[k] = p
        soc[k] = s
    out["FCR"] = (P, soc)
    Pa, soca = _soc_track(arb, pl.e_rated_mwh, pl.eta_roundtrip, 0.10)
    out["Arbitrage"] = (Pa, soca)
    # combined: the arbitrage schedule plus the (SOC-managed) FCR power on top, within the rated power
    Pc, socc = _soc_track(np.clip(Pa + P, -1, 1), pl.e_rated_mwh, pl.eta_roundtrip, 0.10)
    out["Combined"] = (Pc, socc)
    # neutral reference duty (~0.5 equivalent full cycles per day): the same market pattern and power levels
    # as arbitrage, but one cycle a day (the midday->evening cycle) instead of two and no intraday trades
    ref = arbitrage_raw(seed, cycles=(1,), depth_scale=0.88, intraday=False)
    Pr, socr = _soc_track(ref, pl.e_rated_mwh, pl.eta_roundtrip, 0.10)
    out["Reference"] = (Pr, socr)
    return out


def efc_per_day(P, e_mwh=1.08):
    return np.abs(P).sum() / (2 * e_mwh) / (len(P) / 24.0)


# --------------------------------------------------------------------------------------- layout
def placement_offsets():
    with open(os.path.join(_HERE, "placement_offsets.json")) as f:
        return np.array(json.load(f)["offsets_K"], dtype=float)


def offsets_for_aisle(offsets_09, width_m, params: Params):
    """Placement offsets for another aisle width: the aisle part (a fixed share of each offset at the
    code-minimum 0.9 m) decays toward free convection and saturates near 3 m."""
    th = params.thermal
    psi = np.exp(-(width_m - 0.9) / th.aisle_length_m)
    return offsets_09 * (1.0 - th.aisle_fraction + th.aisle_fraction * psi)
