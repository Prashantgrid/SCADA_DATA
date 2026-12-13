"""One-off calibration of the quantities the manuscript leaves unspecified.

Targets (Table III of the manuscript, year 8 = state at the start of period 16, plant means):
    H_bat: FCR 0.338, Arbitrage 0.8406, Combined 0.8565   (capacity 0.921 / 0.809 / 0.806)
    H_pcs: FCR 0.0306, Arbitrage 0.1025, Combined 0.1032
Fitted: the scales of the bounded stress factors f_SOC and f_C (battery), and the activation energy of the
PCS Arrhenius factor A_pcs.  Nothing in the hazard or loss layers is calibrated.  The resulting values are
frozen in params.py; run `python -m sparc.calibrate` to reproduce them.
"""
import json
import time
from dataclasses import replace
import numpy as np

from .params import Params, v6_params
from .physics import Inputs, Scenario, simulate

TARGET_HBAT = {"FCR": 0.3380, "Arbitrage": 0.8406, "Combined": 0.8565}
TARGET_HPCS = {"FCR": 0.0306, "Arbitrage": 0.1025, "Combined": 0.1032}
IDX_Y8 = 15


def _run(params, inputs, duty):
    return simulate(Scenario(name=duty, duty=duty), params, inputs)


def battery(params: Params, inputs: Inputs, iters=6, verbose=True):
    x = np.log([params.aging.f_soc_scale, params.aging.f_c_scale])
    duties = list(TARGET_HBAT)
    tgt = np.array([TARGET_HBAT[d] for d in duties])
    w = np.array([1.0, 0.5, 1.0])

    def resid(x):
        p = replace(params, aging=replace(params.aging, f_soc_scale=float(np.exp(x[0])), f_c_scale=float(np.exp(x[1]))))
        h = np.array([_run(p, inputs, d).H_bat[IDX_Y8].mean() for d in duties])
        return (h - tgt) * w, h

    for it in range(iters):
        r0, h0 = resid(x)
        if verbose:
            print(f"  battery iter {it}: scales {np.exp(x).round(4)}  H_bat {h0.round(4)}")
        if np.max(np.abs(h0 - tgt)) < 0.004:
            break
        Jm = np.zeros((3, 2))
        for j in range(2):
            dx = np.zeros(2)
            dx[j] = 0.05
            Jm[:, j] = (resid(x + dx)[0] - r0) / 0.05
        step = np.linalg.lstsq(Jm, -r0, rcond=None)[0]
        x = x + np.clip(step, -0.7, 0.7)
    return float(np.exp(x[0])), float(np.exp(x[1]))


def pcs(params: Params, inputs: Inputs, verbose=True):
    """Bisection on E_pcs so that the mean of the arbitrage and combined H_pcs hits its target."""
    target = 0.5 * (TARGET_HPCS["Arbitrage"] + TARGET_HPCS["Combined"])
    lo, hi = 0.0, 150e3

    def f(E):
        p = replace(params, aging=replace(params.aging, E_pcs=E))
        return np.mean([_run(p, inputs, d).H_pcs[IDX_Y8].mean() for d in ("Arbitrage", "Combined")])

    for it in range(18):
        mid = 0.5 * (lo + hi)
        v = f(mid)
        if verbose:
            print(f"  pcs iter {it}: E_pcs {mid / 1e3:.2f} kJ/mol  H_pcs(arb,comb mean) {v:.4f}")
        if v > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 100.0:
            break
    return 0.5 * (lo + hi)


def main():
    t0 = time.time()
    params = v6_params()
    inputs = Inputs(params)
    print("Calibrating battery stress-factor scales ...")
    fs, fc = battery(params, inputs)
    params = replace(params, aging=replace(params.aging, f_soc_scale=fs, f_c_scale=fc))
    print("Calibrating PCS activation energy ...")
    E = pcs(params, inputs)
    params = replace(params, aging=replace(params.aging, E_pcs=E))
    out = {"f_soc_scale": fs, "f_c_scale": fc, "E_pcs_J_per_mol": E, "check": {}}
    for d in TARGET_HBAT:
        r = _run(params, inputs, d)
        out["check"][d] = {"capacity": float(1 - r.q[IDX_Y8].mean()), "H_bat": float(r.H_bat[IDX_Y8].mean()),
                           "H_pcs": float(r.H_pcs[IDX_Y8].mean()), "r": float(r.r[IDX_Y8].mean()),
                           "target_H_bat": TARGET_HBAT[d], "target_H_pcs": TARGET_HPCS[d]}
    out["seconds"] = time.time() - t0
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
