"""LaTeX rows of Table 8 (learning from claims) and Table F.1 (prior sensitivity), rounded once from the stored
replications of stage 9 (out/learning_arrays.npz, out/learning.json)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scada

OUT = scada.ROOT / "out"
LA = np.load(OUT / "learning_arrays.npz")
LJ = json.loads((OUT / "learning.json").read_text())
YEARS = list(LA["years"])
GLMS = ("glm_energy", "glm_flex", "glm_energy_temp", "glm_hybrid")
NAMES = {"reference": "reference", "age_only": "age only", "energy_throughput": "energy throughput",
         "threshold": "threshold, $\\times3$ above $A=1.3$", "attenuated": "attenuated, $A^{0.3}$",
         "hidden_frailty": "hidden frailty", "fan_TRH": "fan temperature--humidity law",
         "mixed_thermal_fan": "mixed thermal/fan"}
SCHEMES = list(LA["schemes"])
fmt = lambda x, d=1: f"{x:.{d}f}".replace("-", "$-$")


def mean_err(p, s):
    return 100 * LA[f"E_{p}_{s}"].mean(axis=1)                         # (years,)


rows, M = [], {}
for p, nm in NAMES.items():
    E = {s: mean_err(p, s) for s in SCHEMES}
    M[p] = E
    g = LA[f"G_{p}"][:, :, 0].mean(axis=1)
    cells = [fmt(E["class"][0]), fmt(E["dt_full"][0]), fmt(E["dt_mmr"][0])]
    for y in (1, 5, 10):
        i = YEARS.index(y)
        cells += [fmt(min(E[s][i] for s in GLMS)), fmt(E["dt_bayes"][i]), fmt(g[i], 2)]
    rows.append(nm + " & " + " & ".join(cells) + r"\\")
# maximum regret over processes against the best scheme for the same process and history length
reg = {}
for i, y in enumerate(YEARS):
    A = np.array([[M[p][s][i] for s in SCHEMES] for p in NAMES])
    R = A - A.min(axis=1, keepdims=True)
    reg[y] = {s: R[:, j].max() for j, s in enumerate(SCHEMES)}
cells = [fmt(reg[1]["class"]), fmt(reg[1]["dt_full"]), fmt(reg[1]["dt_mmr"])]
for y in (1, 5, 10):
    cells += [fmt(min(reg[y][s] for s in GLMS)), fmt(reg[y]["dt_bayes"]), ""]
rows.append("maximum regret & " + " & ".join(cells) + r"\\")
print("% Table 8")
print("\n".join(rows))
print("% Table F.1")
ps = LJ["prior_sensitivity"]
for p, nm in (("reference", "reference"), ("age_only", "age only"), ("energy_throughput", "energy throughput"),
              ("fan_TRH", "fan law")):
    cells = [fmt(100 * ps[sg][p][y]["error"]) for sg in ps for y in ("1", "5", "10")]
    print(nm + " & " + " & ".join(cells) + r"\\")
print("% regret by year (all schemes)")
for y in YEARS:
    print(int(y), {str(s): round(float(v), 2) for s, v in reg[y].items()})
