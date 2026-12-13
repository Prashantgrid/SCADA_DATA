"""Derive the v7 model inputs from the two raw data sets.

Inputs
  data/isgt_profiles/BESS_PP_2024_15min.csv
      Quarter-hour dispatch of a 5 MW / 10 MWh plant in 2024 (ISGT Europe 2025 profiles): day-ahead, intraday,
      their sum (WSM, wholesale market), FCR, and the aggregate, in MW (positive = discharge).  Half the plant
      power trades, half is committed to FCR (2.5 MW each).
  data/M5BAT_04-2023_RAW.zip  (BESS.csv: one-second grid-meter data, April 2023, RWTH Aachen, CC BY 4.0)
      FCR_P is the FCR power in kW on a 3,000 kW commitment (FCR_control).

Outputs (data/derived/)
  dispatch15.csv      35,040 quarter-hours, p.u. of section power, columns FCR, Arbitrage, Combined
                      FCR       = profile FCR / 2.5 MW, scaled to the metered M5BAT intensity, plus the
                                  SOC management of the commitment (manage_soc)
                      Arbitrage = WSM / 2.5 MW        (trading only, whole plant)
                      Combined  = 0.5 Arbitrage + 0.5 FCR   (the plant as operated)
  fcr_residual_lib.npy  (n, 900) float32: one-second FCR power minus its quarter-hour mean, p.u. of the
                      commitment, for every quarter-hour of April 2023 with an active commitment
  inputs_meta.json    scale factor and summary statistics

The FCR scale is the ratio of mean |quarter-hour FCR power| per unit of commitment: metered (M5BAT, quarter-
hours with an active commitment) over profile.  The profile FCR comes from frequency data at 15 min; the
metered FCR includes the dead band, the droop and the SOC management of a real plant.
"""
import hashlib
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "data" / "isgt_profiles" / "BESS_PP_2024_15min.csv"
ZIP = ROOT / "data" / "M5BAT_04-2023_RAW.zip"
OUT = ROOT / "data" / "derived"
ZIP_SHA = "10605d674dc84ea88af6f19f90da6b5dcedd011f1b158bdcfdb1344f7b41a2b2"
P_TRADE_MW = 2.5
P_FCR_MW = 2.5
SECONDS = 900


def read_m5bat(zip_path=ZIP):
    """FCR power and commitment (kW) from BESS.csv inside the Deflate64 ZIP (needs Info-ZIP unzip)."""
    h = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if h != ZIP_SHA:
        raise ValueError(f"{zip_path}: SHA-256 {h} does not match the published archive")
    raw = subprocess.run(["unzip", "-p", str(zip_path), "BESS.csv"], check=True, capture_output=True).stdout
    df = pd.read_csv(StringIO(raw.decode()), sep=";", usecols=["FCR_P", "FCR_control"])
    return df["FCR_P"].to_numpy(float), df["FCR_control"].to_numpy(float)


def manage_soc(fcr, e_h=2.0, tau_h=4.0, eta_rt=0.92, dt=0.25):
    """SOC management of an FCR commitment, as German FCR plants do with scheduled energy trades: a corrective
    power (s - 0.5) e_h / tau_h, so that the state of charge returns to one half with the time constant tau_h.
    Inputs and outputs in p.u. of the committed power (P > 0 discharges); e_h is the energy in hours of it."""
    ec = np.sqrt(eta_rt)
    P = np.empty_like(fcr)
    soc = np.empty_like(fcr)
    s = 0.5
    for k in range(len(fcr)):
        p = float(np.clip(fcr[k] + (s - 0.5) * e_h / tau_h, -1.0, 1.0))
        s -= (p / ec if p >= 0 else p * ec) * dt / e_h
        P[k], soc[k] = p, s
    return P, soc, P - fcr


def derive(write=True, unscaled=False):
    prof = pd.read_csv(PROFILE, index_col=0)
    if len(prof) != 35040:
        raise ValueError(f"{PROFILE}: expected 35,040 quarter-hours, got {len(prof)}")
    fcr_p, ctl = read_m5bat()
    n_q = len(fcr_p) // SECONDS
    fq = (fcr_p[: n_q * SECONDS] / 3000.0).reshape(n_q, SECONDS)
    active = ctl[: n_q * SECONDS].reshape(n_q, SECONDS).min(axis=1) > 0
    mean_q = fq.mean(axis=1)
    lib = (fq[active] - mean_q[active, None]).astype(np.float32)

    fcr_prof = prof["FCR"].to_numpy() / P_FCR_MW
    scale = float(np.abs(mean_q[active]).mean() / np.abs(fcr_prof).mean())
    fcr_raw = np.clip((1.0 if unscaled else scale) * fcr_prof, -1.0, 1.0)
    fcr, soc_fcr, mgmt = manage_soc(fcr_raw)
    arb = prof["WSM"].to_numpy() / P_TRADE_MW
    comb = 0.5 * arb + 0.5 * fcr
    d15 = pd.DataFrame({"FCR": fcr, "Arbitrage": arb, "Combined": comb})

    # check: the profile aggregate equals trading plus FCR
    agg_err = float(np.abs(prof["Aggregated"] - prof["WSM"] - prof["FCR"]).max())
    meta = {
        "fcr_scale": scale,
        "fcr_scale_numerator_m5bat": float(np.abs(mean_q[active]).mean()),
        "fcr_scale_denominator_profile": float(np.abs(fcr_prof).mean()),
        "quarter_hour_filter": "FCR_control > 0 in every second of the quarter-hour",
        "quarter_hours_active": int(active.sum()),
        "quarter_hours_total": int(n_q),
        "mean_abs_fcr_profile_pu": float(np.abs(fcr_prof).mean()),
        "mean_abs_fcr_m5bat_pu": float(np.abs(mean_q[active]).mean()),
        "mean_abs_residual_pu": float(np.abs(lib).mean()),
        "soc_management_share_of_fcr_throughput": float(np.abs(mgmt).sum() / np.abs(fcr_raw).sum()),
        "fcr_soc_min_max": [float(soc_fcr.min()), float(soc_fcr.max())],
        "aggregate_minus_parts_max_MW": agg_err,
        "efc_per_day_15min": {c: float(np.abs(d15[c]).sum() * 0.25 / (2 * 2.0) / 365) for c in d15},
    }
    if write and unscaled:                 # sensitivity input: FCR profile without the M5BAT scaling
        OUT.mkdir(parents=True, exist_ok=True)
        d15.to_csv(OUT / "dispatch15_unscaled.csv", index=False, float_format="%.10g")
        return d15, lib, meta
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        d15.to_csv(OUT / "dispatch15.csv", index=False, float_format="%.10g")
        np.save(OUT / "fcr_residual_lib.npy", lib)
        (OUT / "inputs_meta.json").write_text(json.dumps(meta, indent=2))
    return d15, lib, meta


if __name__ == "__main__":
    if "--unscaled" in sys.argv:
        derive(write=True, unscaled=True)
    _, lib, meta = derive(write="--check" not in sys.argv)
    print(json.dumps(meta, indent=2))
    print("library", lib.shape)
