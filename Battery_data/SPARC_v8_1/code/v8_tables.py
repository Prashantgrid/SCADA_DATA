"""Table rows of the v8 manuscript from results_v8/*.json.  Run: python3 v8_tables.py"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results_v8"
MS = Path(__file__).resolve().parents[1] / "manuscript"
M = json.loads((RES / "main.json").read_text())
B = json.loads((RES / "robustness.json").read_text())
LAWS = ("load", "thermal", "cycling")
L, W = M["ladder"], M["wear"]


def gap(s, x):
    return 100.0 * (s - x) / s


def sg(v):
    r = int(round(v))
    return f"$-${abs(r)}" if r < 0 else (f"+{r}" if r > 0 else "0")


def cell(vals):
    return f"{sg(vals[0])} [{sg(min(vals))}, {sg(max(vals))}]"


def g8(case, t, key="year8"):
    out = []
    for l in LAWS:
        y = L[l][case][key]
        out.append(gap(y["section"]["EL"], y[t]["EL"]) if key == "year8" else gap(y["section"], y[t]))
    return out


NAMES = {"FCR": "FCR", "Arbitrage": "Trading", "Combined": "Combined"}
rows = []
for d in ("FCR", "Arbitrage", "Combined"):
    w = W["load"][d]
    hp = "/".join(f"{W[l][d]['H_pcs'][-1]:.2f}" for l in LAWS)
    s = L["load"][d]["year8"]["section"]
    rows.append(f"{NAMES[d]} & {w['efc_day']:.2f} & {w['capacity'][-1]:.2f} & {w['H_bat'][-1]:.2f} & {hp} & "
                f"{s['EL']:.1f} & {s['premium']:.1f} & {cell(g8(d, 'age'))} & {cell(g8(d, 'age', 'year8_EL_d25'))} \\\\")
(MS / "v8_duty_rows.tex").write_text("\n".join(rows) + "\n")

CASES = [("FCR>Arbitrage@2", "FCR, trading from year 2"), ("FCR>Arbitrage@4", "FCR, trading from year 4"),
         ("FCR>Arbitrage@6", "FCR, trading from year 6"), ("Arbitrage>FCR@2", "Trading, FCR from year 2"),
         ("Arbitrage>FCR@4", "Trading, FCR from year 4"), ("Arbitrage>FCR@6", "Trading, FCR from year 6"),
         None,
         ("Q0.33", "Reactive 0.33 p.u."), ("Q0.6", "Reactive 0.6 p.u."), ("Q0.9", "Reactive 0.9 p.u."),
         ("Defect-NoAction", "Defect lot in service"), ("Defect-Replaced", "Defect lot replaced"),
         ("Preventive", "Preventive visits"), ("Preventive-NoCredit", "\\quad no rate credit")]
rows = []
for c in CASES:
    if c is None:
        rows.append("\\midrule")
        continue
    key, lab = c
    s = L["load"][key]["year8"]["section"]["EL"]
    rows.append(f"{lab} & {s:.1f} & {cell(g8(key, 'age'))} & {cell(g8(key, 'duty'))} & {cell(g8(key, 'history'))} & "
                f"{cell(g8(key, 'wear_history'))} & {cell(g8(key, 'plant'))} \\\\")
(MS / "v8_case_rows.tex").write_text("\n".join(rows) + "\n")


def pr(a):
    return f"{sg(np.percentile(a, 5))} to {sg(np.percentile(a, 95))}"


rows = []
for l in LAWS:
    r = B[l]
    ages = [pr([x[d]["gap_age"] for x in r]) for d in ("FCR", "Arbitrage", "Combined")]
    duty = pr([x["FCR>Arbitrage@4"]["gap_duty"] for x in r])
    hist = pr([x["FCR>Arbitrage@4"]["gap_history"] for x in r])
    q = [x["Q0.9"]["rise_vs_combined"] for x in r]
    rows.append(f"{l.capitalize()} & {ages[0]} & {ages[1]} & {ages[2]} & {duty} & {hist} & "
                f"{np.percentile(q, 5):.0f} to {np.percentile(q, 95):.0f} \\\\")
(MS / "v8_rob_rows.tex").write_text("\n".join(rows) + "\n")

SET = {"known": "Known model", "free level": "Free level per cause",
       "free level and gamma": "Free level, free $\\gamma^{\\mathrm{abs}}_{\\mathrm{pcs}}$"}
KIND = {"ground_up": "Ground up", "paid_d25": "Above \\EUR{25,000}"}
SIZES = (100, 1000, 3000)
rows = []
for setting, lab in SET.items():
    for j, (kind, klab) in enumerate(KIND.items()):
        d = M["law_selection"][kind][setting]["right law"]
        cells = ["/".join(f"{a:.2f}" for a in d[str(N)]) for N in SIZES]
        rows.append(f"{lab if j == 0 else ''} & {klab} & " + " & ".join(cells) + " \\\\")
rows.append("\\midrule")
rows.append("\\multicolumn{5}{l}{\\emph{Duty effect revealed, free level per cause}} \\\\")
for kind, klab in KIND.items():
    d = M["law_selection"][kind]["free level"]["duty effect"]
    cells = ["/".join(f"{a:.2f}" for a in d[str(N)]) for N in SIZES]
    rows.append(f" & {klab} & " + " & ".join(cells) + " \\\\")
(MS / "v8_sel_rows.tex").write_text("\n".join(rows) + "\n")
# wear-history tariff under an assumed law: largest gap (signed) over the six switches
CX = {"load": "Load", "thermal": "Thermal", "cycling": "Cycling"}
rows = []
for lt, lab in CX.items():
    cells = []
    for la in CX:
        g = np.array(M["wear_history_cross_law"][f"true {lt}, assumed {la}"]["gaps"])
        v = g[np.argmax(np.abs(g))]
        cells.append(("$-$" if v < 0 else "+") + f"{abs(v):.1f}")
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
(MS / "v8_cross_rows.tex").write_text("\n".join(rows) + "\n")
for f in ("v8_duty_rows", "v8_case_rows", "v8_rob_rows", "v8_sel_rows", "v8_cross_rows"):
    print((MS / f"{f}.tex").read_text())
