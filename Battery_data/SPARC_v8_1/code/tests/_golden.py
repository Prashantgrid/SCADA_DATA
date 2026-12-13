"""Year-8 values of Table III, used for the golden-value regression test.

Regenerate the golden file after an intended model change with
    python3 tests/_golden.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sparc.params import N_PERIODS  # noqa: E402

GOLDEN_PATH = os.path.join(HERE, "golden_table3.json")
Y8 = N_PERIODS - 1


def table3_values(eng, phys):
    p = eng.params
    age = eng.summarize(eng.ref_rates(Y8))
    out = {}
    for d in ("FCR", "Arbitrage", "Combined"):
        ph = phys[d]
        c = eng.summarize(eng.cond_rates(ph, Y8))
        cl = eng.summarize(eng.ref_rates(Y8, kappa=p.hazard.kappa[d]))
        out[d] = {"capacity": float(1 - ph.q[Y8].mean()), "H_bat": float(ph.H_bat[Y8].mean()),
                  "H_pcs": float(ph.H_pcs[Y8].mean()), "p_f": c["p_f"], "EL": c["EL"], "premium": c["premium"],
                  "R": c["R"], "gap_age_pct": 100 * (c["R"] / age["R"] - 1),
                  "gap_class_pct": 100 * (c["R"] / cl["R"] - 1)}
    return out


if __name__ == "__main__":
    from sparc.params import v6_params
    from sparc.physics import Inputs, simulate
    from sparc.experiments import SCENARIOS, make_engine
    P = v6_params()
    inputs = Inputs(P)
    eng = make_engine(P, inputs)
    phys = {d: simulate(SCENARIOS[d], P, inputs) for d in ("FCR", "Arbitrage", "Combined")}
    vals = table3_values(eng, phys)
    with open(GOLDEN_PATH, "w") as f:
        json.dump(vals, f, indent=1)
    print(json.dumps(vals, indent=1))
