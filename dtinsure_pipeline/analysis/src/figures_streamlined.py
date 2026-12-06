"""Regenerate the streamlined paper's figures and tables from included results.

No raw SCADA, missing intermediate arrays, or new simulation are required.
The inherited numerical pipeline and its random streams are unchanged.
"""
from pathlib import Path
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
FIG = ROOT / "figures"
PAPER = ROOT.parent / "paper"
TABLES = PAPER / "tables"
FIG.mkdir(exist_ok=True)
TABLES.mkdir(exist_ok=True)

BLUE, ORANGE, PURPLE = "#2466A8", "#C86C31", "#7861A6"
INK, GREY, PALE = "#343A40", "#777D84", "#CCD1D6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.65,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.axisbelow": True, "grid.color": "#E5E8EB",
    "grid.linewidth": 0.55, "legend.frameon": False,
    "lines.linewidth": 1.6, "pdf.fonttype": 42,
    "savefig.dpi": 250,
})

def read(name):
    return json.loads((OUT / (name + ".json")).read_text())

def read_learning():
    """Use unrounded stored replications before formatting learning results."""
    l = read("learning")
    a = np.load(OUT / "learning_arrays.npz")
    schemes = list(a["schemes"])
    for proc, summary in l["processes"].items():
        summary["mean"] = {
            str(s): a[f"E_{proc}_{s}"].mean(axis=1).tolist() for s in schemes
        }
        summary["gamma_mean"] = a[f"G_{proc}"][:, :, 0].mean(axis=1).tolist()
    for i, year in enumerate(l["years"]):
        errors = np.array([[v["mean"][str(s)][i] for s in schemes]
                           for v in l["processes"].values()])
        regrets = errors - errors.min(axis=1, keepdims=True)
        l["regret"][str(year)]["max_regret"] = {
            str(s): float(regrets[:, j].max()) for j, s in enumerate(schemes)
        }
    return l

def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / (name + ".png"), bbox_inches="tight", pad_inches=0.04)
    shutil.copyfile(FIG / (name + ".pdf"), PAPER / "figures" / (name + ".pdf"))
    plt.close(fig)
    print(name)

def field():
    th, annual, mission, mon = [read(n) for n in ("thermal", "annual", "mission", "monitor")]
    sn = sorted(annual["A_annual"], key=lambda k: annual["A_annual"][k])
    a = np.array([annual["A_annual"][s] for s in sn])
    aw = np.array([mission["A"]["base"][s]["comb"] for s in sn])
    ci = np.array([mission["A_base_ci"][s] for s in sn]) * (a / aw)[:, None]
    err = np.array([th["holdout"]["rmse_units"][s] for s in sn])
    col = [ORANGE if s == mon["anomaly_unit"] else PURPLE if s == mon["night_q"]["unit"] else BLUE for s in sn]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.17, wspace=0.18)
    y = np.arange(len(sn))
    ax, bx = axes
    ax.hlines(y, 0, err, color=PALE, linewidth=0.9)
    ax.scatter(err, y, c=col, s=24, edgecolors="white", linewidths=0.5, zorder=4)
    ax.axvline(th["holdout"]["rmse"], color=BLUE, linestyle="--", linewidth=1.1)
    ax.axvline(th["holdout"]["naive_rmse"], color=GREY, linestyle=":", linewidth=1.1)
    ax.set_yticks(y, labels=[s[-4:] for s in sn])
    ax.set_ylim(-0.65, len(sn) - 0.35)
    ax.set_xlim(0, 4.8)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Held-out temperature RMSE (K)")
    ax.set_ylabel("Inverter serial (last four digits)")
    ax.set_title("a  Conditional temperature validation", pad=12)
    ax.grid(axis="x")
    handles = [
        Line2D([], [], color=BLUE, linestyle="--", label="Pooled twin: 1.59 K"),
        Line2D([], [], color=GREY, linestyle=":", label="Pooled no-load: 1.98 K"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.2)
    bx.hlines(y, ci[:, 0], ci[:, 1], color=PALE, linewidth=3.2, zorder=2)
    bx.scatter(a, y, c=col, s=28, edgecolors="white", linewidths=0.5, zorder=4)
    bx.axvline(1, color=GREY, linewidth=0.9, linestyle="--")
    bx.set_xlim(0.25, 2.65)
    bx.set_xticks([0.5, 1, 1.5, 2, 2.5])
    bx.set_xlabel("Relative thermal-stress factor $A_k$")
    bx.set_title("b  Within-class condition differences", pad=12)
    bx.grid(axis="x")
    handles = [
        Line2D([], [], color=ORANGE, marker="o", linestyle="none", label="Thermal drift (0780)"),
        Line2D([], [], color=PURPLE, marker="o", linestyle="none", label="Night reactive service (0788)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=2, fontsize=8)
    save(fig, "fig2_field")

def allocation():
    s = read("psa")["summary"]
    rows = [
        ("Class rate", "mis_age", GREY),
        ("Experience, 5 years", "mis_exp5", GREY),
        ("GLM, energy", "mis_yield", GREY),
        ("GLM, flexible energy", "mis_yield3", GREY),
        ("GLM, energy + temperature", "mis_prodtemp", GREY),
        ("DT, full weight", "mis_twin", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(3.53, 2.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.97, bottom=0.17)
    for i, (name, key, col) in enumerate(rows):
        v = s[key]
        lo, mid, hi = [100 * v[q] for q in ("p05", "p50", "p95")]
        yy = 2 * i
        ax.hlines(yy, lo, hi, color=col, linewidth=2, alpha=0.5)
        ax.scatter([mid], [yy], color=col, s=34, edgecolors="white", linewidths=0.6, zorder=4)
        ax.text(0.15, yy - 0.58, name, ha="left", va="center", color=INK, fontsize=7.7)
        ax.text(hi + 0.55, yy, f"{mid:.1f}%", va="center", fontsize=8, color=col)
    ax.set_ylim(11.0, -1.45)
    ax.set_xlim(0, 29)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_xlabel("Allocation error (% of total premium)")
    save(fig, "fig3_allocation")

def credibility_learning():
    d, l = read("dynamic"), read_learning()
    c = d["credibility"]
    a = np.array(c["alpha"])
    r = np.array([c["max_regret_at"][str(float(x))] for x in a]) * 100
    yy = np.array(l["years"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.76, bottom=0.31, wspace=0.28)
    ax.plot(a, r, color=BLUE, linewidth=2)
    k = int(np.argmin(r))
    ax.scatter([a[k]], [r[k]], color=ORANGE, s=45, edgecolors="white", zorder=4)
    ax.axvline(a[k], color=GREY, linestyle="--", linewidth=0.9)
    ax.annotate("Weight 0.55; regret 5.3 points", xy=(a[k], r[k]), xytext=(0.5, 11.8),
                ha="center", fontsize=7.6, arrowprops={"arrowstyle": "-", "color": GREY})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 13)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Credibility weight on DT relativity")
    ax.set_ylabel("Maximum regret (percentage points)")
    ax.set_title("a  Fixed weight before claims", pad=36)
    ax.grid()
    glms = ["glm_energy", "glm_flex", "glm_energy_temp", "glm_hybrid"]
    rr = np.array([[100 * l["regret"][str(int(y))]["max_regret"][s] for y in yy] for s in glms])
    bx.fill_between(yy, rr.min(axis=0), rr.max(axis=0), color=PALE, alpha=0.55,
                    label="Claims-fitted GLMs (range)")
    styles = [
        ("dt_full", "DT, full weight", ORANGE, ":"),
        ("dt_mmr", "DT, fixed weight 0.55", PURPLE, "--"),
        ("dt_bayes", "DT, Bayesian update", BLUE, "-"),
    ]
    for key, label, col, ls in styles:
        v = [100 * l["regret"][str(int(y))]["max_regret"][key] for y in yy]
        bx.plot(yy, v, color=col, linestyle=ls, marker="o", markersize=3.8,
                markeredgecolor="white", markeredgewidth=0.6, label=label)
    bx.set_xscale("log")
    bx.set_xticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
    bx.minorticks_off()
    bx.set_xlim(0.9, 22)
    bx.set_ylim(0, 24)
    bx.set_xlabel("Simulated exposure years")
    bx.set_ylabel("Maximum regret (percentage points)")
    bx.set_title("b  Adapting as claims accumulate", pad=36)
    bx.grid()
    cpy = l["claims_per_year_reference"]
    top = bx.secondary_xaxis("top", functions=(lambda y: y * cpy, lambda c: c / cpy))
    top.set_xticks(np.array([1, 2, 5, 10, 20]) * cpy,
                  labels=[str(round(y * cpy)) for y in [1, 2, 5, 10, 20]])
    top.set_xlabel("Expected claims (reference process)", fontsize=7.5)
    top.minorticks_off()
    handles, labels = bx.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=2, fontsize=7.5, columnspacing=1.3)
    save(fig, "fig4_credibility_learning")

def weather():
    m = read("plant_model")["matrix"]
    designs = ["improved_ventilation", "as_built", "poor_ventilation", "hot_placement", "both_defects"]
    labels = ["Improved\ncooling", "As built", "Poor\ncooling", "Hot\nplacement", "Both\ndefects"]
    x = np.arange(5)
    data = [m[d]["extreme_heat"] for d in designs]
    ref = np.array([100 * v["basis_dt"]["worst_day_actual"] for v in data])
    dt = np.array([100 * v["basis_dt"]["worst_day_model"] for v in data])
    cv = np.array([100 * v["basis_conventional"]["worst_day_model"] for v in data])
    e_dt = np.array([100 * v["basis_dt"]["max_abs_daily_error"] for v in data])
    e_cv = np.array([100 * v["basis_conventional"]["max_abs_daily_error"] for v in data])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.15))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.30, wspace=0.27)
    ax.bar(x, ref, width=0.55, color=PALE, edgecolor="white", label="Reference scenario")
    ax.scatter(x, dt, marker="D", color=BLUE, s=27, edgecolors="white", linewidths=0.5, zorder=4,
               label="DT-informed model")
    ax.scatter(x, cv, marker="x", color=ORANGE, s=30, linewidths=1.2, zorder=4,
               label="Conventional model")
    for i, val in enumerate(ref):
        ax.text(i, max(val, dt[i]) + 0.45, f"{val:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_title("a  Loss on the reference worst day", pad=10)
    ax.set_ylabel("Daily plant energy lost (%)")
    ax.set_ylim(0, 12.8)
    bx.bar(x - 0.16, e_cv, width=0.3, color=ORANGE, alpha=0.75, label="Conventional model")
    bx.bar(x + 0.16, e_dt, width=0.3, color=BLUE, label="DT-informed model")
    for i, val in enumerate(e_dt):
        bx.text(i + 0.16, val + 0.3, f"{val:.1f}", ha="center", fontsize=7.8, color=BLUE)
    bx.text(4 - 0.16, e_cv[-1] + 0.3, f"{e_cv[-1]:.1f}", ha="center", fontsize=8, color=ORANGE)
    bx.set_title("b  Maximum daily derating error", pad=10)
    bx.set_ylabel("Absolute error (percentage points)")
    bx.set_ylim(0, 12.8)
    for aa in (ax, bx):
        aa.set_xticks(x, labels=labels)
        aa.set_xlim(-0.55, 4.55)
        aa.set_yticks([0, 3, 6, 9, 12])
        aa.grid(axis="y")
    handles = [Patch(facecolor=PALE, label="Reference scenario"),
               Line2D([], [], marker="D", color=BLUE, linestyle="none", label="DT-informed model"),
               Line2D([], [], marker="x", color=ORANGE, linestyle="none", label="Conventional model")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.015), ncol=3,
               fontsize=8, columnspacing=1.2)
    save(fig, "fig5_weather")

NAMES = [
    ("reference", "Reference"),
    ("age_only", "Age only"),
    ("energy_throughput", "Energy throughput"),
    ("threshold", "Threshold"),
    ("attenuated", "Attenuated"),
    ("hidden_frailty", "Hidden frailty"),
    ("fan_TRH", "Fan law"),
    ("mixed_thermal_fan", "Mixed thermal/fan"),
]
CHECK_NAMES = {
    "reference": "model (central)",
    "age_only": "age only (no stress effect)",
    "energy_throughput": "energy throughput, elasticity 1",
    "threshold": "threshold: x3 above A = 1.3",
    "attenuated": "attenuated thermal link, A^0.3",
    "hidden_frailty": "model x hidden batch frailty (sd 0.5)",
    "fan_TRH": "cooling-fan T-RH law (Wang et al.)",
    "mixed_thermal_fan": "half model, half fan T-RH law",
}
def tables():
    d, l, p = read("dynamic"), read_learning(), read("plant_model")
    c = d["credibility"]
    extra = d["benchmarks_extra"]
    # The inherited output uses a process-indexed table for static oracle GLMs.
    checks = read("checks")
    rows = []
    for key, name in NAMES:
        bx = extra["processes_refitted"][key]
        vals = [c["error_at_zero"][key], c["error_at_one"][key], c["error_at_minimax"][key],
                checks["misspecification"][CHECK_NAMES[key]]["yield"],
                bx["yield_cubic"], bx["production_temperature"]]
        rows.append(name + " & " + " & ".join(f"{100*v:.1f}" for v in vals[:3])
                    + f" & {100*c['best_error'][key]:.1f} ({c['best_alpha'][key]:.2f}) & "
                    + " & ".join(f"{100*v:.1f}" for v in vals[3:]) + r"\\")
    text = r"""\begin{table*}[t]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Static allocation error (\%) for all eight risk processes. The DT weight is fixed across processes;
best DT selects a process-specific weight after the fact, shown in parentheses. GLMs are refitted to each
process's true expected losses. The reference row uses a different twin-noise draw from the parameter study.}
\label{tab:processes}
\begin{tabularx}{\textwidth}{@{}Xrrrrrrr@{}}
\toprule
Process & Class & Full DT & DT 0.55 & Best DT ($\alpha^*$) & GLM energy & GLM cubic & GLM energy + temp.\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\end{table*}
"""
    (TABLES / "processes.tex").write_text(text)
    rows = []
    glms = ["glm_energy", "glm_flex", "glm_energy_temp", "glm_hybrid"]
    for key, name in NAMES:
        s = l["processes"][key]
        vals = []
        for year in [5, 10]:
            iy = l["years"].index(year)
            vals += [f"{100*min(s['mean'][g][iy] for g in glms):.1f}",
                     f"{100*s['mean']['dt_bayes'][iy]:.1f}", f"{s['gamma_mean'][iy]:.2f}"]
        rows.append(name + " & " + " & ".join(vals) + r"\\")
    text = r"""\begin{table*}[t]
\centering\footnotesize
\setlength{\tabcolsep}{5pt}
\caption{Learning comparison for all eight processes: mean allocation error (\%) and posterior mean exponent
over 400 replications. Best GLM is selected after the fact from four claims-fitted plans using their mean errors.
Both schemes receive the same claims; years denote constant-frequency exposure.}
\label{tab:learn}
\begin{tabularx}{\textwidth}{@{}Xrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Five exposure years} & \multicolumn{3}{c}{Ten exposure years}\\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Process & Best GLM & Bayesian DT & $\bar\gamma$ & Best GLM & Bayesian DT & $\bar\gamma$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\end{table*}
"""
    (TABLES / "learning.tex").write_text(text)
    designs = [("improved_ventilation", "Improved ventilation"), ("as_built", "As built"),
               ("poor_ventilation", "Poor ventilation"), ("hot_placement", "Hot placement"), ("both_defects", "Both defects")]
    rows = []
    for key, name in designs:
        cells = p["matrix"][key]
        worst = [100 * cells[c]["events_actual"]["worst_plant_day"] for c in ["heat_wave", "severe_heat", "extreme_heat"]]
        eh = cells["extreme_heat"]
        other = [100 * z["cells"][key]["extreme_heat"]["worst_plant_day"] for z in p["sensitivity"][:2]]
        vals = [f"{v:.2f}" for v in worst] + [f"{100*eh['actual']:.2f}",
                f"{100*eh['basis_dt']['captured_share']:.0f}", f"{100*eh['basis_conventional']['captured_share']:.0f}"] + [f"{v:.2f}" for v in other]
        rows.append(name + " & " + " & ".join(vals) + r"\\")
    text = r"""\begin{table*}[t]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Derating scenarios under the central law: worst-day loss (\% of daily plant energy),
five-week loss (\% of total energy) and day-by-day capture (\%). The final columns vary one derating-law input
for the 12 K scenario. Central onset is 70\,\textdegree C and slope 5\%/K.}
\label{tab:plantmodel}
\begin{tabularx}{\textwidth}{@{}Xrrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Worst plant day} & Period & \multicolumn{2}{c}{Capture, 12 K} & \multicolumn{2}{c}{12 K worst day}\\
\cmidrule(lr){2-4}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Design & 4 K & 8 K & 12 K & 12 K & DT & Conv. & Slope 2.5\%/K & Onset 75\,\textdegree C\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\end{table*}
"""
    (TABLES / "weather.tex").write_text(text)

if __name__ == "__main__":
    field()
    allocation()
    credibility_learning()
    weather()
    tables()
