"""Stage 10: does inverter thermal condition reach the output, and hence a weather index? (Section 5.8.)

1. Power-limited operation. Vendor status 513 marks on-grid operation with limited active power. Thermal derating
   would be unit-specific, would occur near full load and would become more frequent as the cabinet heats up.
   Plant-level curtailment (export or set-point limits of the hybrid island system) limits many units in the same
   minute, at power well below rating, whenever irradiance is high. The test reports the limited share by cabinet-
   temperature band, the output while limited, the share of the fleet limited in the same minute, and the
   association of each unit's limited share with load and thermal resistance.
2. Scenario cabinet temperatures. The design and heat scenarios of the paper (cabinet offset +3 K, thermal
   resistance +2 K/kW, both, a +4 K regional heat event) are applied to the measured series with the delta model
   (Eq. (10)): T' = T + dtheta + dbeta * F_tau(P_loss) + dT. Reported: unit peak cabinet temperatures and the share of
   on-grid minutes above the highest recorded value.
The breakdown-layer response to the same scenarios is read from stage 7 (dynamic.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scada

OUT = scada.ROOT / "out"
d = scada.load()
on = d[d.Status.isin(scada.ON_GRID)].copy()
on["lim"] = on.Status == 513
res = {}

# ---------------------------------------------------------------- 1. power-limited operation
day = on[on.P > 50]
bins = [0, 40, 45, 50, 55, 60, 65, 75]
band = pd.cut(day["T"], bins)
tab = day.groupby(band, observed=True).lim.agg(["mean", "size"])
res["limited_share_on_grid"] = float(on.lim.mean())
res["limited_share_by_T_band"] = {str(k): dict(share=float(v["mean"]), minutes=int(v["size"])) for k, v in tab.iterrows()}
lim = on[on.lim]
res["limited_P_median_kW"] = float(lim.P.median())
res["limited_P_p99_kW"] = float(lim.P.quantile(0.99))
res["limited_P_max_kW"] = float(lim.P.max())
res["limited_share_below_180kW"] = float((lim.P < 180).mean())
res["limited_P_q10_q25_q50_q99_kW"] = lim.P.quantile([0.10, 0.25, 0.50, 0.99]).round(1).tolist()
res["limited_P_level_shares"] = {f"{lo}-{hi}kW": float(((lim.P >= lo) & (lim.P < hi)).mean())
                                 for lo, hi in ((80, 92), (108, 120), (138, 147))}
res["status_514_self_derating_records"] = int((d.Status == 514).sum())       # Huawei 0x0202 "On-grid: self-derating"
res["status_codes_present"] = sorted(int(x) for x in d.Status.unique())
res["on_grid_share_P_ge_180kW"] = float((on.P >= 180).mean())
res["daytime_P_gt_50kW_share_of_on_grid"] = float(len(day) / len(on))
hot = on[on["T"] > 65]
res["minutes_T_gt_65C"] = dict(n=int(len(hot)), mean_P_kW=float(hot.P.mean()), units=int(hot.SN.nunique()),
                              share_from_drifting_unit=float((hot.SN == "ES2230160780").mean()))
g = on.groupby("Time").agg(n=("lim", "size"), k=("lim", "sum"))
g = g[g.n >= 12]                                            # minutes with at least 12 units on grid
frac = lim.merge(g, left_on="Time", right_index=True)
frac = frac.k / frac.n                                      # weighted by limited unit-minutes, unit itself included
res["fleet_share_limited_same_minute_q25_q50_q75"] = frac.quantile([0.25, 0.5, 0.75]).round(3).tolist()
gl = g[g.k > 0]
res["per_minute_median_share_limited"] = float((gl.k / gl.n).median())
F = pd.DataFrame(json.loads((OUT / "monitor.json").read_text())["features"]).set_index("SN")
F["lim"] = on.groupby("SN").lim.mean()
X = np.column_stack([np.ones(len(F)), np.log(F.E_day_kWh)])
resid = F.lim - X @ np.linalg.lstsq(X, F.lim, rcond=None)[0]
res["unit_limited_share_range"] = [float(F.lim.min()), float(F.lim.max())]
res["spearman_limited_vs_energy"] = float(spearmanr(F.lim, F.E_day_kWh)[0])
res["spearman_limited_vs_beta_given_energy"] = float(spearmanr(resid, F.beta)[0])
res["spearman_limited_vs_beta_given_energy_p"] = float(spearmanr(resid, F.beta)[1])
res["spearman_limited_vs_theta_given_energy"] = float(spearmanr(resid, F.theta)[0])

# ---------------------------------------------------------------- 2. scenario cabinet temperatures
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
T = np.where(TA["mask"], TA["Tv"], np.nan)
Fl = np.where(TA["mask"], TA["F"], np.nan)                  # filtered converter loss F_tau * P_loss [kW]
t_max = float(np.nanmax(T))
res["cabinet_max_recorded_C"] = t_max
M = TA["mask"].astype(bool)                                  # on-grid cells used by the twin
res["cabinet_share_ge_60C"] = float((T >= 60)[M].mean())
res["cabinet_share_ge_65C"] = float((T >= 65)[M].mean())
res["filtered_loss_p99_kW"] = float(np.nanpercentile(Fl, 99))
SC = {"heat_event_4K": (0.0, 0.0, 4.0), "hot_placement_3K": (3.0, 0.0, 0.0),
      "poor_ventilation_2KkW": (0.0, 2.0, 0.0), "both_defects": (3.0, 2.0, 0.0)}
regular = [i for i, s in enumerate(TA["SN"]) if s not in ("ES2230160780", "ES2230160788")]
sc = {}
for name, (dth, dbe, dT) in SC.items():
    Tp = T + dth + dbe * Fl + dT
    peaks = np.nanmax(Tp, axis=0)
    sc[name] = dict(unit_peak_median_C=float(np.median(peaks[regular])), unit_peak_max_C=float(np.nanmax(peaks)),
                    unit_with_max=str(TA["SN"][int(np.nanargmax(peaks))]),
                    share_minutes_above_recorded_max=float((Tp > t_max)[M].mean()))
res["scenarios"] = sc
res["baseline_peak_regular_median_C"] = float(np.median(np.nanmax(T, axis=0)[regular]))
DJ = json.loads((OUT / "dynamic.json").read_text())
res["breakdown_layer"] = dict(
    heat_4K_intensity_during_median=DJ["heat_wave"]["at_assumed"]["during"][1],
    heat_4K_policy_year_median=DJ["heat_wave"]["at_assumed"]["inyear"][1],
    poor_ventilation_premium_median=DJ["design_defects"]["poor_ventilation"]["dt_premium_change_p10_p50_p90"][1],
    hot_placement_premium_median=DJ["design_defects"]["hot_placement"]["dt_premium_change_p10_p50_p90"][1],
    both_premium_median=DJ["design_defects"]["both"]["dt_premium_change_p10_p50_p90"][1],
    remedy_poor_ventilation_next_year=DJ["design_defects"]["poor_ventilation"]["next_year_loss_change_after_remedy_median"])
(OUT / "weather_layer.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
