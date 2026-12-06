"""SCADA ingestion and cleaning for the Bali (Nusa Penida) string-inverter fleet (Huawei SmartLogger exports).

Raw files: one CSV per inverter inside a .tar.gz (1-min records, 18 inverters, 29 Apr - 3 Jun 2026).
Data rows carry a trailing comma, so an extra empty column is dropped explicitly.
Device status codes follow the Huawei SUN2000 Modbus interface definitions:
 0x0200 (512) on-grid; 0x0201 (513) grid connection, power limited; 0x0202 (514) self-derating;
 0x0000-0x0003 standby states; 0xA000 (40960) standby, no irradiation.
"""
import glob
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

RENAME = {"Temp(degC)": "T", "cos(phi)": "cosphi", "Pac(kW)": "P", "Qac(kVar)": "Q", "Pdc(kW)": "Pdc",
          "InvEfficient(%)": "eff", "fac(Hz)": "f", "Eac(kWh)": "Eday", "Eac Total(kWh)": "Etot"}
ON_GRID = (512, 513)


def read_raw(gz_dir):
    """Read every <n>.gz archive in gz_dir into one long DataFrame."""
    frames = []
    for gz in sorted(glob.glob(str(Path(gz_dir) / "*.gz"))):
        with tarfile.open(gz, "r:gz") as tf:
            for m in tf.getmembers():
                txt = tf.extractfile(m).read().decode("utf-8", "replace").splitlines()
                hdr = [l for l in txt if l.startswith("#Time")][0][1:].split(",")
                sn = [l for l in txt if l.startswith("#INV SN")][0].split(":")[1].strip()
                rows = [l for l in txt if l and not l.startswith("#")]
                df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=hdr + ["_x"],
                                 index_col=False, low_memory=False).drop(columns=["_x"])
                df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
                df["SN"] = sn
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(raw):
    d = raw.rename(columns=RENAME).copy()
    d["I"] = d[["Iac1(A)", "Iac2(A)", "Iac3(A)"]].mean(axis=1)
    d["S"] = np.sqrt(d.P ** 2 + d.Q ** 2)
    d["Ploss"] = (d.Pdc - d.P).clip(lower=0)
    d.loc[d.P <= 0, "Ploss"] = 0.0
    d = d[d["T"] > 5].sort_values(["SN", "Time"]).reset_index(drop=True)
    d["date"] = d.Time.dt.normalize()
    return d


def load(cache=True):
    """Cleaned long table. Raw archives are read from $DTINSURE_RAW or data/raw (clone of the SCADA_DATA repo)."""
    import os
    DATA.mkdir(exist_ok=True)
    pk = DATA / "scada_clean.pkl"
    if cache and pk.exists():
        return pd.read_pickle(pk)
    raw_dir = Path(os.environ.get("DTINSURE_RAW", DATA / "raw"))
    raw = read_raw(raw_dir)
    d = clean(raw)
    d.to_pickle(pk)
    return d


def panel(d, var, index=None):
    """Wide Time x SN panel on a regular 1-min grid."""
    p = d.pivot_table(index="Time", columns="SN", values=var, aggfunc="first")
    if index is None:
        index = pd.date_range(p.index.min().floor("min"), p.index.max().ceil("min"), freq="1min")
    return p.reindex(index)


def loss_panel(d, index, c):
    """Converter loss panel [kW]. Measured Pdc - Pac while exporting; during reactive-only operation
    (P <= 2 kW, S > 20 kVA, device on-grid) Pdc is zero and the losses are drawn from the grid, so the
    fleet loss model P_loss(S) is used instead. Returns (L, qop) with qop the reactive-only mask."""
    from thermal import loss_model
    L = panel(d, "Ploss", index).fillna(0.0).values
    P = panel(d, "P", index).fillna(0.0).values
    S = panel(d, "S", index).fillna(0.0).values
    St = panel(d, "Status", index).isin(ON_GRID).values
    qop = (P <= 2) & (S > 20) & St
    L = L.copy()
    L[qop] = loss_model(S[qop], c)
    return L, qop


def summary(d):
    """Dataset description used in the paper (Table 2)."""
    g = d.groupby("SN")
    on = d[d.Status.isin(ON_GRID)]
    daily = d.groupby(["SN", "date"]).Eday.max()
    out = dict(
        n_units=d.SN.nunique(), start=str(d.Time.min()), end=str(d.Time.max()), n_records=len(d),
        days_per_unit_median=float(g.date.nunique().median()),
        on_grid_share=float(len(on) / len(d)),
        power_limited_share_of_on_grid=float((on.Status == 513).mean()),
        p_max_kw=float(d.P.max()), t_int_max=float(d["T"].max()),
        daily_energy_mean_kwh=float(daily.groupby("SN").mean().mean()),
        daily_energy_cv_units=float(daily.groupby("SN").mean().std() / daily.groupby("SN").mean().mean()),
        lifetime_energy_mwh_min=float(g.Etot.max().min() / 1e3), lifetime_energy_mwh_max=float(g.Etot.max().max() / 1e3),
        q_night_unit=str(d[d.Q.abs() > 50].SN.value_counts().idxmax()),
        q_night_minutes=int((d.Q.abs() > 50).sum()),
    )
    return out
