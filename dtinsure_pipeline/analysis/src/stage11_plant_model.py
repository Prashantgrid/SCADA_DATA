"""Stage 11: use cases of the thermal twin in a weather-index (parametric) cover (Section 5.8, Fig. 9, Table G.1).

Heat reaches the insured through two channels. Damage is continuous: temperature level and cycling raise failure
frequency, which the indemnity cover (PD and BI) carries. Output has a threshold: above an internal-temperature onset
the inverter derates, which lowers revenue without physical damage. Such a shortfall is outside the breakdown cover
and invisible to an irradiation index (heat waves are sunny). A generation index whose agreed plant model is
temperature-aware covers it; the twin calibrates the inverter stage of that model at inception, and independently
observed irradiance and ambient temperature drive it.

The field record calibrates the twin; the use cases are scenarios applied to it:
  designs   improved ventilation (beta -0.5 K/kW), as built, poor ventilation (beta +2 K/kW), hot placement
            (theta +3 K), poor ventilation and hot placement together;
  climates  normal, heat wave (+4 K), severe heat (+8 K), extreme heat (+12 K, an ambient of about 42-44 C at a
            site with a 30-32 C dry-season maximum, as in recent Iberian heat waves), as a uniform ambient shift over
            the five-week observation window through the delta model, Eq. (10).
Reported per case: share of energy lost over the period, at midday (10-14 h), on the worst plant day, the mean of the
five worst plant days, and on the worst unit day.
Basis risk of each plant model: error on the actual worst day, largest daily error, and the share of the derating
loss the model registers (day by day, min(model, actual), so errors on different days do not offset).
Derating law (assumed, generic): P_cap = P_rated * min{1, [1 - s (T - T_on)]^+}, with T_on = 70 C, just above the
highest cabinet temperature recorded without derating (69.5 C), and s = 5 % of rated power per K; Table G.1 varies
both. Output lost to derating = sum max(0, P - P_cap) / sum P over on-grid minutes; measured output in power-limited
minutes is a lower bound on available power.

Plant models of the index:
  actual         T = measured cabinet temperature + design change + shift          (what the plant would do)
  DT-informed    T = a_t + theta'_k + beta'_k F_k + shift                           (design identified at inception)
  conventional   T = a_t + median(theta) + median(beta) F_k + shift                 (one nominal response, design-blind)
  irradiation    no temperature dependence (captures none of the derating loss)

Indemnity counterpart: change in the policy-year expected breakdown loss of each synthetic unit with the design change
since commissioning (as stage 7, task T4), and the failure-intensity increase while the heat lasts (climate module).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scada

OUT = scada.ROOT / "out"
P_RATED = 200.0                                   # kW, rated AC power of the SUN2000 units
T_ON, SLOPE = 70.0, 0.05                          # central derating law (assumed)
SENS = [(70.0, 0.025), (75.0, 0.05), (75.0, 0.025)]
CLIMATES = {"normal": 0.0, "heat_wave": 4.0, "severe_heat": 8.0, "extreme_heat": 12.0}
DESIGNS = {"improved_ventilation": (0.0, -0.5), "as_built": (0.0, 0.0), "poor_ventilation": (0.0, 2.0),
           "hot_placement": (3.0, 0.0), "both_defects": (3.0, 2.0)}
SHIFTS = np.arange(0.0, 12.01, 1.0)

# ---------------------------------------------------------------- field record and twin
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
SN = [str(s) for s in TA["SN"]]
M = TA["mask"].astype(bool)
T_meas = np.where(M, TA["Tv"], np.nan)
F = np.where(M, TA["F"], 0.0)
al, th, be = TA["al"], TA["th"], TA["be"]
d = scada.load()
d = d[d.Status.isin(scada.ON_GRID)]
P = d.pivot_table(index=d.Time.dt.floor("min"), columns="SN", values="P", aggfunc="mean")
P = P.reindex(index=pd.to_datetime(TA["time"].astype("datetime64[m]")), columns=SN).to_numpy()
P = np.where(M & np.isfinite(P), P, 0.0)
E_tot = P.sum()
t_max = float(np.nanmax(T_meas))


TIME = pd.to_datetime(TA["time"].astype("datetime64[m]"))
DAY = TIME.normalize()
MIDDAY = np.asarray((TIME.hour >= 10) & (TIME.hour < 14))
day_codes, day_idx = np.unique(DAY.values, return_inverse=True)
E_day = np.zeros((len(day_codes), P.shape[1]))
np.add.at(E_day, day_idx, P)
FULL = E_day.sum(axis=1) > 0.5 * np.median(E_day.sum(axis=1))      # days with a normal production record


def lost_minutes(T, x, T_on=T_ON, s=SLOPE):
    cap = P_RATED * np.clip(1.0 - s * (T + x - T_on), 0.0, 1.0)
    return np.where(M, np.clip(P - cap, 0.0, None), 0.0)


def loss(T, x, T_on=T_ON, s=SLOPE):
    """Plant-level share of energy lost to derating, and per-unit shares."""
    lost = lost_minutes(T, x, T_on, s)
    return float(lost.sum() / E_tot), lost.sum(axis=0) / np.maximum(P.sum(axis=0), 1e-9)


def events(T, x, T_on=T_ON, s=SLOPE):
    """Event-scale shares: midday (10-14 h) plant share, worst plant day, worst unit day."""
    lost = lost_minutes(T, x, T_on, s)
    L_day = np.zeros_like(E_day)
    np.add.at(L_day, day_idx, lost)
    plant_day = L_day.sum(axis=1)[FULL] / E_day.sum(axis=1)[FULL]
    unit_day = (L_day[FULL] / np.maximum(E_day[FULL], 1e-9))[E_day[FULL] > 0.5 * np.median(E_day[FULL])]
    return dict(midday=float(lost[MIDDAY].sum() / P[MIDDAY].sum()), worst_plant_day=float(plant_day.max()),
                top5_plant_days=float(np.sort(plant_day)[-5:].mean()), worst_unit_day=float(unit_day.max()))


def daily(T, x, T_on=T_ON, s=SLOPE):
    """Plant-level share of each full day's output lost to derating."""
    lost = lost_minutes(T, x, T_on, s)
    L_day = np.zeros_like(E_day)
    np.add.at(L_day, day_idx, lost)
    return L_day.sum(axis=1)[FULL] / E_day.sum(axis=1)[FULL]


def basis(Ta, Tm, x):
    """Basis error of a plant model against the actual derating loss: on the actual worst day, the largest daily
    absolute error, and the share of the period's derating loss that the model captures (min(model, actual) summed
    over days, so over- and under-statement on different days do not offset)."""
    da, dm = daily(Ta, x), daily(Tm, x)
    w = int(np.argmax(da))
    return dict(worst_day_actual=float(da[w]), worst_day_model=float(dm[w]), worst_day_error=float(dm[w] - da[w]),
                max_abs_daily_error=float(np.abs(dm - da).max()),
                captured_share=float(np.minimum(dm, da).sum() / da.sum()) if da.sum() > 0 else float("nan"))


def temps(dth, dbe):
    actual = T_meas + dth + dbe * F
    dt = al[:, None] + (th + dth)[None, :] + (be + dbe)[None, :] * F
    cv = al[:, None] + np.median(th) + np.median(be) * F
    return actual, dt, cv


res = dict(P_rated_kW=P_RATED, cabinet_max_recorded_C=t_max, onset_C=T_ON, slope=SLOPE,
           energy_window_MWh=float(E_tot / 60 / 1e3),
           twin_rmse_K=float(np.sqrt(np.nanmean((temps(0, 0)[1] - T_meas)[M] ** 2))),
           conventional_rmse_K=float(np.sqrt(np.nanmean((temps(0, 0)[2] - T_meas)[M] ** 2))))

# ---------------------------------------------------------------- 1. design x climate matrix (central law)
mat = {}
for dn, (dth, dbe) in DESIGNS.items():
    Ta, Td, Tc = temps(dth, dbe)
    mat[dn] = {}
    for cn, x in CLIMATES.items():
        la, ua = loss(Ta, x)
        ld, _ = loss(Td, x)
        lc, _ = loss(Tc, x)
        ev_a, ev_d, ev_c = events(Ta, x), events(Td, x), events(Tc, x)
        mat[dn][cn] = dict(actual=la, dt=ld, conventional=lc, irradiation=0.0, unit_max=float(ua.max()),
                           peak_C=float(np.nanmax(Ta + x)), events_actual=ev_a, events_dt=ev_d, events_conventional=ev_c,
                           basis_dt=basis(Ta, Td, x), basis_conventional=basis(Ta, Tc, x))
res["matrix"] = mat

# sensitivity of the matrix to the derating law
sens = []
for T_on, s in SENS:
    row = dict(onset_C=T_on, slope=s, cells={})
    for dn, (dth, dbe) in DESIGNS.items():
        Ta, Td, Tc = temps(dth, dbe)
        row["cells"][dn] = {cn: dict(actual=loss(Ta, x, T_on, s)[0], dt=loss(Td, x, T_on, s)[0],
                                     conventional=loss(Tc, x, T_on, s)[0],
                                     worst_plant_day=events(Ta, x, T_on, s)["worst_plant_day"])
                            for cn, x in CLIMATES.items() if x > 0}
    sens.append(row)
res["sensitivity"] = sens

# uniform-shift curves for the as-built design (appendix)
Ta, Td, Tc = temps(0, 0)
res["shift_curve"] = [dict(shift_K=float(x), actual=loss(Ta, x)[0], dt=loss(Td, x)[0], conventional=loss(Tc, x)[0])
                      for x in SHIFTS]

# ---------------------------------------------------------------- 2. indemnity counterpart (synthetic portfolio)
import config as C  # noqa: E402
import pipeline as PL  # noqa: E402

CA = np.load(OUT / "central_arrays.npz")
MON = json.loads((OUT / "monitor.json").read_text())
st = PL.load_stress(OUT)
cp0 = PL.central_params()
w, rp = cp0["w"], cp0["rp"]
Am = st.A(cp0["mp"], cp0["r"], st.scen)
fleet = {k: CA[k] for k in ("parent", "plant", "dth", "dbe", "dbe_a", "anom", "e_day")}
par = fleet["parent"]
A_f = PL.emulate(Am, fleet, "base") @ w
assert np.allclose(A_f, CA["A_f"]), "portfolio does not match stage 3"
QU = st.SN.index(MON["night_q"]["unit"])
ok = (~fleet["anom"]) & (par != QU)
lam0 = PL.policy_year(A_f, rp, A_past=A_f)
ind = {}
for dn, (dth, dbe) in DESIGNS.items():
    if dn == "as_built":
        continue
    A_d = PL.emulate(Am, dict(fleet, dth=fleet["dth"] + dth), "base", dbe) @ w
    lam_d = PL.policy_year(A_d, rp, A_past=A_d)
    ind[dn] = dict(premium_change_p10_p50_p90=[float(np.quantile((lam_d / lam0 - 1)[ok], u)) for u in (0.1, 0.5, 0.9)])
import climate as CL  # noqa: E402

Amech = PL.emulate(Am, fleet, "base")
A_na = PL.emulate(Am, fleet, "base", -fleet["dbe_a"]) @ w
LEV = C.CLIMATE["levels"]
E_r, Dh, dTH = C.CLIMATE["E_r"][0], C.CLIMATE["D"][0], C.CLIMATE["dT_H0"][0]
LR = CL.log_ratio_curves(Am)
RC = CL.random_curves(st, E_r)
fac0 = CL.year_factors(Amech, w, par, LR, RC, LEV["today"], Dh, dTH)
p0 = CL.heat_prob(LEV["today"])
ln0, _ = CL.year_lams(A_f, A_na, fac0, p0, rp, 0, fac0, p0)
during = {}
for cn, x in CLIMATES.items():
    facD = CL.year_factors(Amech, w, par, LR, RC, (0.0, 1.0, 0.0), 365.0, x)   # rate multiplier while heat lasts
    _, lD = CL.year_lams(A_f, A_na, facD, p0, rp, 0, fac0, p0)
    during[cn] = float(np.median(lD / ln0 - 1))
ind["failure_intensity_during_heat_median"] = during
HW = json.loads((OUT / "dynamic.json").read_text())["heat_wave"]
ind["check_stage7_during_4K"] = float(HW["during_p10_p50_p90"][HW["dT"].index(4.0)][1])
ind["n_units"] = int(ok.sum())
res["indemnity"] = ind

(OUT / "plant_model.json").write_text(json.dumps(res, indent=1))

print(f"onset {T_ON} C, slope {SLOPE}; recorded max {t_max:.1f} C")
for dn in DESIGNS:
    for cn, v in mat[dn].items():
        e = v["events_actual"]
        print(f"{dn:22s} {cn:13s} period {100*v['actual']:6.3f} DT {100*v['dt']:6.3f} conv {100*v['conventional']:6.3f} | "
              f"midday {100*e['midday']:6.2f} worst day {100*e['worst_plant_day']:6.2f} top5 {100*e['top5_plant_days']:6.2f} "
              f"worst unit-day {100*e['worst_unit_day']:6.2f} | DT worst day {100*v['events_dt']['worst_plant_day']:6.2f} "
              f"conv {100*v['events_conventional']['worst_plant_day']:6.2f} peak {v['peak_C']:.1f}")
for r in sens:
    print(r["onset_C"], r["slope"], {dn: {cn: (round(100 * v["actual"], 3), round(100 * v["worst_plant_day"], 2))
                                          for cn, v in c.items()} for dn, c in r["cells"].items()})
print(json.dumps(ind, indent=1))
print({k: v for k, v in res.items() if k in ("twin_rmse_K", "conventional_rmse_K", "energy_window_MWh")})
