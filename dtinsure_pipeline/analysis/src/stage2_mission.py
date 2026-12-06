"""Stage 2: mission profiles, relative damage and acceleration factors of the 18 measured units under
measured operation and counterfactual operating scenarios (twin used as a delta model)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import mission
import scada
import thermal

OUT = scada.ROOT / "out"
rng = np.random.default_rng(C.SEED)

d = scada.load()
T = scada.panel(d, "T")
idx = T.index
SN = list(T.columns)
P = scada.panel(d, "P", idx).values
Q = scada.panel(d, "Q", idx).values
TJ = json.loads((OUT / "thermal.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
MA = np.load(OUT / "monitor_arrays.npz", allow_pickle=True)
c_loss = np.array(TJ["loss_model"]["c"])
L, qop = scada.loss_panel(d, idx, c_loss)
tau = TJ["tau_min"]
beta = np.array([TJ["beta"][s] for s in SN])
R_night = MON["night_q"]["R_night_K_per_kW"]
hour = np.asarray(idx.hour + idx.minute / 60.0)
day_index = np.asarray((idx.normalize() - idx.normalize().min()).days)
n_days = int(day_index.max()) + 1
valid = np.zeros((len(SN), n_days), bool)
for k in range(len(SN)):
    valid[k, np.unique(day_index[~np.isnan(T.values[:, k])])] = True

# ---- anomaly component of the drifting unit (weekly parameter drift relative to its first week)
F = thermal.lowpass(L, tau)
ANOM = MON.get("anomaly_unit", "ES2230160780")
ka = SN.index(ANOM)
wk, TH, BE = MA["wk"], MA["TH"], MA["BE"]
mid = wk + 3.0
tday = day_index + hour / 24.0
dth = np.interp(tday, mid, TH[:, ka] - TH[0, ka])
dbe = np.interp(tday, mid, BE[:, ka] - BE[0, ka])
anom = dth + dbe * F[:, ka]

SCEN = {
    "base": {}, "pf95": {"pf": 0.95}, "pf90": {"pf": 0.90},
    "qnight": {"qnight_kvar": C.QNIGHT["kvar"], "qnight_hours": C.QNIGHT["hours"]},
    "noq": {"qnight_kvar": 0.0, "qnight_hours": C.QNIGHT["hours"]},
    "amb1": {"amb": 1.0}, "amb2": {"amb": 2.0}, "amb4": {"amb": 4.0}, "amb6": {"amb": 6.0}, "amb8": {"amb": 8.0}, "amb10": {"amb": 10.0}, "amb12": {"amb": 12.0},
    "cap160": {"cap_kw": 160.0}, "cap142": {"cap_kw": 142.5},
    "dbeta": {"dbeta": 0.5}, "dbeta2": {"dbeta": 2.0}, "dbetam": {"dbeta": -0.5}, "healthy": {},
}
GRID = C.GRID_RJH
cyc, hist, extra = {}, {}, {}
for k, s in enumerate(SN):
    for sname, sc in SCEN.items():
        sc = dict(sc)
        if sname == "healthy" and k == ka:
            sc["detrend"] = anom
        T2, L2, op2, ex = mission.transform(sc, T.values[:, k], P[:, k], Q[:, k], L[:, k], qop[:, k], beta[k],
                                            tau, c_loss, R_night, hour)
        ok = valid[k][day_index]
        op2 = op2 & ok
        T2 = np.where(ok, T2, np.nan)
        extra[(s, sname)] = ex
        for r in GRID:
            pr = mission.profile(T2, L2 * ok, op2, day_index, n_days, r, thr=C.MISSION["thr"][0])
            c = pr["cyc"]
            cyc[(s, sname, r)] = {kk: (v.astype(np.float32) if kk != "day" else v.astype(np.int16)) for kk, v in c.items()}
            hist[(s, sname)] = pr["hist"].astype(np.float32)
    print(s, "cycles(base, r=5):", len(cyc[(s, "base", 5.0)]["n"]))

with open(OUT / "mission_profiles.pkl", "wb") as f:
    pickle.dump(dict(cyc=cyc, hist=hist, extra=extra, SN=SN, scen=list(SCEN), grid=GRID, valid=valid, n_days=n_days), f)


# ---------------- central acceleration factors
def params_central():
    m = C.MISSION
    return dict(b1=m["b1"][0], b2=m["b2"][0], n_cm=m["n_cm"][0], Ea_s=m["Ea_s"][0], Ea_a=m["Ea_a"][0])


def daily_damage(p, r, sname):
    out = np.zeros((len(SN), 3, n_days))
    for k, s in enumerate(SN):
        out[k] = mission.damage(dict(cyc={kk: v.astype(float) if kk != "day" else v.astype(int)
                                          for kk, v in cyc[(s, sname, r)].items()},
                                     hist=hist[(s, sname)].astype(float)), p, n_days)
    return out


p0, r0 = params_central(), C.MISSION["r_jh"][0]
w = np.array(C.MISSION["w"][0])
Dd = {sn: daily_damage(p0, r0, sn) for sn in SCEN}


def rate(D, days_mask):
    """Mean damage per valid day, per unit and mechanism."""
    num = (D * days_mask[:, None, :]).sum(axis=2)
    return num / days_mask.sum(axis=1)[:, None]


base_rate = rate(Dd["base"], valid)
Dref = np.median(base_rate, axis=0)                      # fleet-median reference per mechanism
A = {sn: rate(Dd[sn], valid) / Dref for sn in SCEN}      # (units, mechanisms)
Acomb = {sn: A[sn] @ w for sn in SCEN}

# ---------------- day-block bootstrap (common days for all units) -> sampling uncertainty of A
B = 2000
Ab = np.zeros((B, len(SN)))
for b in range(B):
    dd = rng.integers(0, n_days, n_days)
    cnt = np.bincount(dd, minlength=n_days)
    vm = valid * cnt[None, :]
    r_ = (Dd["base"] * vm[:, None, :]).sum(axis=2) / np.maximum(vm.sum(axis=1), 1)[:, None]
    Ab[b] = (r_ / np.median(r_, axis=0)) @ w
from scipy.stats import spearmanr
rho_b = np.array([spearmanr(Ab[b], Acomb["base"])[0] for b in range(B)])

res = dict(
    SN=SN, w=w.tolist(), r_jh=r0, Dref=Dref.tolist(),
    A={sn: {s: dict(zip(mission.MECH, np.round(A[sn][k], 4).tolist()), comb=round(float(Acomb[sn][k]), 4))
            for k, s in enumerate(SN)} for sn in SCEN},
    A_base_ci=dict(zip(SN, np.round(np.quantile(Ab, [0.05, 0.95], axis=0).T, 4).tolist())),
    A_base_boot_sd=dict(zip(SN, np.round(Ab.std(axis=0), 4).tolist())),
    rank_spearman_boot=dict(median=float(np.median(rho_b)), p05=float(np.quantile(rho_b, 0.05))),
    extra={f"{s}|{sn}": v for (s, sn), v in extra.items()},
    n_cycles_base={s: int(len(cyc[(s, "base", r0)]["n"])) for s in SN},
    valid_days={s: int(valid[k].sum()) for k, s in enumerate(SN)},
)
(OUT / "mission.json").write_text(json.dumps(res, indent=1))
tab = pd.DataFrame({sn: Acomb[sn] for sn in SCEN}, index=SN).round(3)
print(tab.to_string())
print("mechanism A (base):")
print(pd.DataFrame(A["base"], index=SN, columns=mission.MECH).round(3).to_string())
print("bootstrap rank rho median/p05:", res["rank_spearman_boot"])
