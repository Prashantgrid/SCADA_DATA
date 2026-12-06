"""NIST campus PV arrays (Gaithersburg, MD; Boyd 2017, doi:10.18434/M3S67G): ingestion of the one-minute archives.

Three single-inverter arrays: Canopy (PV Powered PVP260kW, 243 kWdc), Ground (PVP260kW, 271 kWdc) and Roof (Satcon
PVS-75, 73 kWdc). Timestamps are EST (UTC-5) without daylight saving. Inverter temperature channels: RTD_C_Avg_10
(air inside the inverter) for Canopy and Ground; InvTempInternalAir_C_Avg, InvTempInverterAir_C_Avg and
InvTempHeatsink_C_Avg for Roof. Values of -999 / NAN are treated as missing.
The raw ZIP archives are read from $NIST_RAW or <DTINSURE_RAW>/NIST_PV_2015_2018/raw.
"""
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import scada

COMMON = ["TIMESTAMP", "AmbTemp_C_Avg", "SEWSAmbientTemp_C_Avg", "SEWSModuleTemp_C_Avg", "SEWSPOAIrrad_Wm2_Avg",
          "RefCell1_Wm2_Avg", "InvPAC_kW_Avg", "InvPDC_kW_Avg", "InvVDCin_Avg", "InvIDCin_Avg", "DoorOpen_Min",
          "WindSpeedAve_ms"]
COLS = {
    "Roof": COMMON + ["InvTempHeatsink_C_Avg", "InvTempInternalAir_C_Avg", "InvTempInverterAir_C_Avg",
                      "InvOpState_Avg", "GeneralFaults1_Max", "GeneralFaults2_Max", "DPCBFaults_Max",
                      "HardwareFaults_Max", "InverterFaults_Max", "TemperatureFaults_Max", "Warnings_Max",
                      "NumActiveFaults_Max", "InvVAR_kVAR_Avg"],
    "Canopy": COMMON + ["RTD_C_Avg_10", "InvOpStatus_Avg", "InvMainFault_Max", "InvDriveFault_Max",
                        "InvVoltageFault_Max", "InvGridFault_Max", "InvTempFault_Max", "InvSystemFault_Max",
                        "InvSystemWarn_Max", "InvPVMStatus_Max"],
    "WS_1": ["TIMESTAMP", "Pyrh1_Wm2_Avg", "AirTemp_C_Avg", "RelHumid_Avg", "WindSpeedAve_ms", "SolarZenith_deg_Avg",
             "Rain_mm_Tot"],
}
COLS["Ground"] = COLS["Canopy"]
TINT = {"Roof": "InvTempInternalAir_C_Avg", "Canopy": "RTD_C_Avg_10", "Ground": "RTD_C_Avg_10"}
RATED_KW = {"Canopy": 260.0, "Ground": 260.0, "Roof": 75.0}
YEARS = (2015, 2016, 2017, 2018)
OUT = scada.ROOT / "data" / "nist"


def raw_dir():
    if "NIST_RAW" in os.environ:
        return Path(os.environ["NIST_RAW"])
    base = Path(os.environ.get("DTINSURE_RAW", scada.DATA / "raw"))
    return base / "NIST_PV_2015_2018" / "raw"


def read_archive(loc, year):
    """One-minute table of the selected columns for one location and year (float32, EST index)."""
    path = raw_dir() / f"onemin-{loc}-{year}.zip"
    want = COLS[loc]
    frames = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
            with z.open(name) as f:
                df = pd.read_csv(f, usecols=lambda c: c in want, na_values=["NAN", "-999", -999], low_memory=False)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"].str.slice(0, 19), errors="coerce")
    df = df.dropna(subset=["TIMESTAMP"]).drop_duplicates("TIMESTAMP").set_index("TIMESTAMP").sort_index()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        df.loc[df[c] <= -998, c] = np.nan
    return df


def load(loc, cache=True):
    """All years of one location, cached as a pickle."""
    OUT.mkdir(parents=True, exist_ok=True)
    pk = OUT / f"{loc}.pkl"
    if cache and pk.exists():
        return pd.read_pickle(pk)
    parts = [read_archive(loc, y) for y in YEARS if (raw_dir() / f"onemin-{loc}-{y}.zip").exists()]
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.to_pickle(pk)
    return df


if __name__ == "__main__":
    import sys
    import time
    for loc in (sys.argv[1:] or ["WS_1", "Roof", "Canopy", "Ground"]):
        t = time.time()
        df = load(loc, cache=False)
        print(loc, df.shape, df.index.min(), df.index.max(), f"{time.time() - t:.0f}s", flush=True)
