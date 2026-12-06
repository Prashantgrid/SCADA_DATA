"""Publication figures, version 2: compact rows in the body-text typeface.

Style rules (one system for every figure):
  * TeX Gyre Termes (Times), 8 pt labels, regular-weight panel titles "(a) ...";
  * blue (#1f5fad, the twin stage of Fig. 2) = the digital twin / proposed method, in every figure;
  * grey = existing practice, other units, measured context;
  * burnt orange (#c2581f, field-data stage of Fig. 2) = the failed unit ...0780;
  * teal (#1a9a6c) = the night reactive-power unit ...0788;
  * full-width figures are one row, about 2 in tall; at most four legend entries per panel; few printed numbers.
Palette validated with the dataviz validator (blue/orange/teal: all checks pass; grey is context, not a series hue).
Reads the stored pipeline outputs only. Usage: python src/figures_v2.py [name ...]
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcheck  # noqa: E402
import scada  # noqa: E402

OUT = scada.ROOT / "out"
FIG = scada.ROOT / "figures_v2"
FIG.mkdir(exist_ok=True)

DT, DT_L = "#1f5fad", "#9dbbe3"            # twin: dark and light step
FAIL, NIGHTQ = "#c2581f", "#1a9a6c"        # unit ...0780 (drift, failed); unit ...0788 (night reactive power)
CTX, CTX_L, CTX_LL = "#8a8984", "#c9c7c0", "#e2e0da"
INK, INK2 = "#1a1a1a", "#4a4946"
SEQ_BLUE = ["#c9daf1", "#7fa6db", "#1f5fad"]
GREY_SEQ = ["#efeeea", "#d6d4ce", "#b3b1aa", "#8a8984", "#5c5b57"]
DIV = mpl.colors.LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])

mpl.rcParams.update({
    "font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2, "axes.linewidth": 0.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe7",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.5,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25, "legend.handletextpad": 0.4,
    "axes.titleweight": "normal", "axes.titlepad": 4, "lines.linewidth": 1.1, "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.04,
    "figure.constrained_layout.wspace": 0.04, "figure.constrained_layout.hspace": 0.04,
})
W1, W2, H = 3.49, 7.22, 2.0      # column width, text width [in] (elsarticle 5p: 252 pt, 522 pt); row height
ISSUES = {}


def save(fig, name):
    issues = figcheck.check(fig)
    ISSUES[name] = issues
    print(f"[{name}] layout issues: {len(issues)}")
    for i in issues:
        print("   ", i)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig)


def short(s):
    return s[-4:]


def ylabels_rows(ax, labels, pad_top=-0.6, pad_bot=0.45):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 1 + pad_bot, pad_top)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


TJ = json.loads((OUT / "thermal.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
MJ = json.loads((OUT / "mission.json").read_text())
CJ = json.loads((OUT / "central.json").read_text())
PJ = json.loads((OUT / "psa.json").read_text())
DJ = json.loads((OUT / "dynamic.json").read_text())
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
MA = np.load(OUT / "monitor_arrays.npz", allow_pickle=True)
SN = list(TA["SN"])
ANOM, QUNIT = MON["anomaly_unit"], MON["night_q"]["unit"]
TIME = pd.to_datetime(TA["time"].astype("datetime64[m]"))


def unit_colour(s, default=DT):
    return FAIL if s == ANOM else (NIGHTQ if s == QUNIT else default)


# ===================================================================== Fig. 3: thermal twin validation (one row)
def fig_twin():
    d = scada.load()
    P = scada.panel(d, "P", TIME)
    Tv, pred, test = TA["Tv"], TA["pred_test"], TA["test"]
    fig = plt.figure(figsize=(W2, H), layout="constrained")
    left, mid, right = fig.subfigures(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.0)
    # (a) three held-out days: small power strip above temperature
    u = "ES2230160606"
    k = SN.index(u)
    t0 = pd.Timestamp("2026-05-27 05:00")
    sel = (TIME >= t0) & (TIME < t0 + pd.Timedelta(days=3))
    a0, a1 = left.subplots(2, 1, sharex=True, height_ratios=[0.32, 1.0])
    a0.fill_between(TIME[sel], 0, P[u].values[sel], color=CTX_L, lw=0)
    a0.set_ylim(0, 220)
    a0.set_yticks([0, 200])
    a0.set_ylabel("kW", labelpad=1)
    a0.grid(False)
    a0.tick_params(labelbottom=False, length=0, axis="x")
    a0.set_title(f"(a) Held-out days, inverter …{short(u)}")
    a1.plot(TIME[sel], Tv[sel, k], color=CTX, lw=1.6, label="measured")
    a1.plot(TIME[sel], np.where(test[sel, k], pred[sel, k], np.nan), color=DT, lw=0.9, label="twin")
    a1.set_ylabel("Cabinet temp. (°C)")
    a1.set_ylim(18, 64)
    a1.set_yticks([20, 30, 40, 50, 60])
    a1.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    a1.xaxis.set_major_locator(mpl.dates.DayLocator())
    a1.legend(loc="upper right", ncol=2, columnspacing=1.0)
    # (b) hold-out RMSE of each inverter, ranked; fleet values with and without the load term
    ax = mid.subplots()
    ho = TJ["holdout"]
    r_t = np.array([ho["rmse_units"][s] for s in SN])
    o = np.argsort(r_t)
    x = np.arange(1, len(SN) + 1)
    ax.scatter(x, r_t[o], s=14, c=[unit_colour(SN[i]) for i in o], edgecolor="white", linewidth=0.4, zorder=3)
    ax.axhline(ho["naive_rmse"], color=CTX, lw=0.9, ls=(0, (3, 2)), label="fleet, no load term")
    ax.axhline(ho["rmse"], color=DT, lw=0.9, label="fleet, twin")
    ax.legend(loc="upper left", handlelength=1.6)
    for s, txt in ((ANOM, "drift"), (QUNIT, "night Q")):
        i = list(o).index(SN.index(s))
        ax.text(x[i] - 0.6, r_t[SN.index(s)], f"…{short(s)} {txt}", ha="right", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, len(SN) + 1)
    ax.set_xticks([1, 6, 12, 18])
    ax.set_ylim(0, 5)
    ax.set_xlabel("Inverters, ranked by error")
    ax.set_ylabel("Hold-out RMSE (K)")
    ax.set_title("(b) Error by inverter")
    # (c) converter-loss model
    ax = right.subplots()
    on = d[d.Status.isin(scada.ON_GRID) & (d.P > 2) & (d.Pdc > 0)].sample(40000, random_state=1)
    ax.hexbin(on.S, (on.Pdc - on.P), gridsize=40, extent=(0, 215, 0, 6), mincnt=1,
              cmap=mpl.colors.ListedColormap(GREY_SEQ[1:]), bins="log", linewidths=0)
    s_ = np.linspace(0, 215, 100)
    c = TJ["loss_model"]["c"]
    ax.plot(s_, c[0] + c[1] * s_ + c[2] * s_ ** 2, color=DT, lw=1.3)
    ax.text(8, 5.6, f"one-minute records (grey)\nquadratic fit (blue), $R^2$ = {TJ['loss_model']['r2']:.2f}",
            fontsize=7, color=INK, va="top")
    ax.set_xlim(0, 220)
    ax.set_ylim(0, 6)
    ax.set_xlabel("Apparent power (kVA)")
    ax.set_ylabel("Converter loss (kW)")
    ax.set_title("(c) Converter-loss model")
    save(fig, "fig3_twin")


# ===================================================================== Fig. 4: condition factor (single column)
def _annual_mech():
    import pipeline as PL
    st = PL.load_stress(OUT)
    pc = PL.central_params()
    Am = st.A(pc["mp"], pc["r"], ["base"])["base"]
    return st.SN, Am, Am @ pc["w"]


def fig_condition():
    """A_k = sum_m w_m A_k,m, so each bar is A_k and its segments are the weighted mechanism contributions."""
    import pipeline as PL
    sn_, Am, Ac = _annual_mech()
    assert list(sn_) == SN
    w = PL.central_params()["w"]
    Aw = np.array([MJ["A"]["base"][s]["comb"] for s in SN])
    ci = np.array([MJ["A_base_ci"][s] for s in SN]) * (Ac / Aw)[:, None]
    contrib = Am * w[None, :]
    fig, ax = plt.subplots(figsize=(W1, 2.75), layout="constrained")
    o = np.argsort(Ac)[::-1]
    y = np.arange(len(SN))
    segs = [(0, "#174a87", "bond wire"), (1, "#5b8fd1", "solder"), (2, "#b9cfee", "non-cycling wear")]
    left = np.zeros(len(SN))
    for m, col, lab in segs:
        ax.barh(y, contrib[o, m], left=left, height=0.7, color=col, edgecolor="white", linewidth=0.5, label=lab,
                zorder=2)
        left += contrib[o, m]
    ax.hlines(y, ci[o, 0], ci[o, 1], color=INK, lw=0.6, zorder=3)
    ax.plot(Ac[o], y, "|", color=INK, ms=3.5, mew=0.6, zorder=3)
    for j, i in enumerate(o):
        if SN[i] in (ANOM, QUNIT):
            col, txt = (FAIL, "failed") if SN[i] == ANOM else (NIGHTQ, "night Q")
            xe = ci[i, 1] + 0.07
            ax.plot(xe, j, "o", ms=3.4, color=col, mec="white", mew=0.4, zorder=4)
            ax.text(xe + 0.07, j, txt, va="center", ha="left", fontsize=7, color=INK)
    ax.axvline(1, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y, [short(SN[i]) for i in o], fontsize=7)
    ax.set_ylim(len(SN) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 2.75)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5])
    ax.set_xlabel("Condition factor $A_k$ (1 = reference unit)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.0, columnspacing=0.9)
    save(fig, "fig4_condition")


# ===================================================================== panels of Figs. 5-7
MK = dict(glm=dict(marker="D", ms=3.4, color=CTX, mec="white", mew=0.4, ls="none"),
          glmt=dict(marker="^", ms=4.0, color=CTX, mec="white", mew=0.4, ls="none"),
          cls=dict(marker="s", ms=3.6, mfc="white", mec=CTX, mew=0.9, ls="none"))


def _range_row(ax, y, q, col=DT):
    lo, med, hi = q
    ax.hlines(y, lo, hi, color=col, lw=2.2, alpha=0.45, zorder=2)
    ax.plot(med, y, "o", ms=4.2, color=col, mec="white", mew=0.5, zorder=4)


def panel_opmode(ax):
    RP = DJ["reactive_power"]
    rows = [("pf95", "PF 0.95, day"), ("pf90", "PF 0.90, day"), ("qnight", "85 kvar, night")]
    for i, (k, _) in enumerate(rows):
        _range_row(ax, i, np.array(RP[k]["dt_change_p10_p50_p90"]) * 100)
        ax.plot(np.median(RP[k]["yield_change_p10_p50_p90"]) * 100, i + 0.27, **MK["glm"], zorder=4)
        ax.plot(0, i - 0.27, **MK["cls"], zorder=4)
    ylabels_rows(ax, [r[1] for r in rows])
    ax.axvline(0, color=CTX, lw=0.6)
    ax.set_xlim(-2, 26)
    ax.set_xlabel("Change in expected loss at renewal (%)")
    ax.set_title("(a) Reactive-power operation")


def panel_defects(ax):
    DD = DJ["design_defects"]
    rows = [("hot_placement", "+3 K cabinet offset"), ("poor_ventilation", "+2 K/kW resistance"),
            ("both", "both")]
    for i, (k, _) in enumerate(rows):
        _range_row(ax, i, np.array(DD[k]["dt_premium_change_p10_p50_p90"]) * 100)
        ax.plot(DD[k]["glm_energy_temperature_change_median"] * 100, i + 0.27, **MK["glmt"], zorder=4)
        ax.plot(DD[k]["glm_energy_change"] * 100, i + 0.27, **MK["glm"], zorder=4)
        ax.plot(0, i - 0.27, **MK["cls"], zorder=4)
    ylabels_rows(ax, [r[1] for r in rows])
    ax.axvline(0, color=CTX, lw=0.6)
    ax.set_xlim(-5, 112)
    ax.set_xlabel("Change in modelled expected loss (%)")
    ax.set_title("(b) Cooling and placement defects")


def panel_regret(ax):
    cr = DJ["credibility"]
    al = np.array(cr["alpha"])
    reg = np.array([np.array(v) - min(v) for v in cr["error"].values()]) * 100
    for r_ in reg:
        ax.plot(al, r_, color=CTX_L, lw=0.8, zorder=2)
    env = reg.max(axis=0)
    ax.plot(al, env, color=INK, lw=1.4, zorder=3)
    am = cr["minimax_regret_alpha"]
    j = int(np.argmin(np.abs(al - am)))
    ax.plot(am, env[j], "o", ms=4.2, color=DT, mec="white", mew=0.5, zorder=4)
    ax.text(am, env[j] + 1.3, fr"$\alpha^\dagger$ = {am:.2f}", ha="center", va="bottom", fontsize=7.2, color=DT)
    ax.text(0.80, 9.6, "worst case", fontsize=7, color=INK, ha="center", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 12.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0\nclass rate", "0.25", "0.5", "0.75", "1\nDT only"])
    ax.set_xlabel(r"Credibility weight $\alpha$", labelpad=1)
    ax.set_ylabel("Regret (pp of premium)")
    ax.set_title("(a) Weight on the twin")


def panel_alloc(ax):
    psa = pd.read_csv(OUT / "psa_draws.csv")
    rows = [("DT, full weight", "mis_twin"), ("DT, weight 0.55", "mis_twin055"),
            ("regression, energy + temp.", "mis_prodtemp"),
            ("regression, flexible energy", "mis_yield3"), ("regression, energy", "mis_yield"),
            ("experience rating", "mis_exp5"), ("class rate", "mis_age")]
    for i, (lab, k) in enumerate(rows):
        lo, med, hi = np.quantile(psa[k], [0.05, 0.5, 0.95]) * 100
        col = DT if i < 2 else CTX
        ax.hlines(i, lo, hi, color=col if i == 0 else CTX_L, lw=2.2, alpha=0.55 if i == 0 else 1, zorder=2)
        ax.plot(med, i, "o", ms=4.2, color=col, mec="white", mew=0.5, zorder=3)
        if i in (0, len(rows) - 1):
            ax.annotate(f"{med:.1f}%", (med, i), xytext=(0, 4.2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.get_yticklabels()[0].set_color(DT)
    ax.get_yticklabels()[1].set_color(DT)
    ax.set_ylim(len(rows) - 0.45, -0.75)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 26)
    ax.set_xlabel("Premium allocated to the wrong units (%)")
    ax.set_title("(b) Premium allocation, 2,000 scenarios")


def panel_heat(ax):
    hw = DJ["heat_wave"]
    xT = np.array(hw["dT"])
    for key, ls in (("during", "-"), ("inyear", (0, (3, 1.5)))):
        q = np.array(hw[f"{key}_p10_p50_p90"]) * 100
        ax.fill_between(xT, q[:, 0], q[:, 2], color=DT_L, alpha=0.5, lw=0)
        ax.plot(xT, q[:, 1], color=DT, ls=ls, lw=1.2)
    ax.axvline(4, color=CTX, lw=0.7, ls=(0, (2, 2)))
    ax.text(4.12, 39, "+4 K scenario", fontsize=7, color=INK2, va="top", ha="left")
    ax.set_xlim(0, 8)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_ylim(-1, 40)
    ax.set_xlabel("42-day heat anomaly (K)")
    ax.set_ylabel("Change (%)", labelpad=1)
    ax.set_title("(a) Regional heat event")


def panel_payout(ax):
    PP = DJ["parametric"]
    x = np.array(PP["curve_x"])
    G = np.array(PP["curve_portfolio_frac"]) * 100
    q = np.array(PP["curve_unit_frac_p10_p50_p90"]) * 100
    SC = {k: np.array(v) * 100 for k, v in PP["structure_curves"].items()}
    ax.fill_between(x, q[:, 0], q[:, 2], color=DT_L, alpha=0.5, lw=0)
    ax.plot(x, G, color=DT, lw=1.6, label="DT loss curve")
    ax.step(x, SC["stepped"], where="post", color=INK, lw=0.9, label="stepped")
    ax.plot(x, SC["linear"], color=CTX, lw=0.9, ls=(0, (3, 1.5)), label="linear")
    ax.step(x, SC["binary"], where="post", color=CTX, lw=0.9, label="binary")
    ax.set_xlim(0, 8)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_ylim(0, 5.4)
    ax.set_xlabel("Heat index (K)")
    ax.set_ylabel("Payout (% of annual loss)", labelpad=1)
    ax.legend(loc="upper left", handlelength=1.4)
    ax.set_title("(b) Payout structures")


def panel_basis(ax):
    P = DJ["parametric"]["basis_risk_unit"]
    for i, k in enumerate(("binary", "linear", "stepped")):
        v = [P[f"{k}_limit"] * 100, P[f"{k}_generation"] * 100, P[f"{k}_dt"] * 100]
        ax.hlines(i, v[2], v[0], color=CTX_L, lw=1.0, zorder=1)
        ax.plot(v[0], i, "o", ms=4.2, mfc="white", mec=CTX, mew=1.0, zorder=3, label="by limit" if i == 0 else None)
        ax.plot(v[1], i, "o", ms=4.2, color=CTX, mec="white", mew=0.5, zorder=3,
                label="by generation" if i == 0 else None)
        ax.plot(v[2], i, "o", ms=4.2, color=DT, mec="white", mew=0.5, zorder=4,
                label="by DT relativity" if i == 0 else None)
        if k == "stepped":
            for vv in (v[0], v[2]):
                ax.annotate(f"{vv:.0f}%", (vv, i), xytext=(0, -5), textcoords="offset points", ha="center",
                            va="top", fontsize=7, color=INK)
    ax.plot(P["curve_dt"] * 100, 3, "D", ms=3.6, color=DT, mec="white", mew=0.5, zorder=4)
    ax.set_yticks(range(4), ["binary", "linear", "stepped", "DT curve"])
    ax.set_ylim(3.55, -0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 48)
    ax.set_xlabel("Expected-loss payout mismatch (%)")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    ax.set_title("(c) Payout allocation")


# ===================================================================== Fig. 5: what the twin sees (one row)
def fig_sees():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 1.95), layout="constrained", width_ratios=[1, 1.05])
    panel_opmode(a)
    panel_defects(b)
    hk = [mpl.lines.Line2D([], [], color=DT, marker="o", ms=4.2, mec="white", mew=0.5, lw=2.2, alpha=0.8),
          mpl.lines.Line2D([], [], **MK["glm"]), mpl.lines.Line2D([], [], **MK["glmt"]),
          mpl.lines.Line2D([], [], **MK["cls"])]
    fig.legend(hk, ["DT: median, P10–P90 of units", "regression, E", "regression, E + T",
                    "class rate and experience rating"],
               loc="outside lower center", ncol=4, handlelength=1.2, columnspacing=1.4)
    save(fig, "fig5_sees")


# ===================================================================== Fig. 6: how much to trust the twin (one row)
def fig_trust():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 1.97), layout="constrained", width_ratios=[1, 1.2])
    panel_regret(a)
    panel_alloc(b)
    save(fig, "fig6_trust")


# ===================================================================== Fig. 7: parametric extension (one row)
def fig_param():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 1.97), layout="constrained", width_ratios=[1, 1, 1.05])
    panel_heat(a)
    panel_payout(b)
    panel_basis(c)
    save(fig, "fig7_param")


# ===================================================================== Appendix A: condition monitoring (one row)
def fig_monitor():
    fig, axs = plt.subplots(1, 3, figsize=(W2, H), layout="constrained", width_ratios=[1, 1.05, 1.0])
    BE, wk = MA["BE"], MA["wk"] + 3.5
    start = pd.Timestamp(MON["cusum"]["start_date"])
    wd = [start + pd.Timedelta(days=float(v)) for v in wk]
    ka, kq = SN.index(ANOM), SN.index(QUNIT)
    ax = axs[0]
    for k, s in enumerate(SN):
        if s not in (ANOM, QUNIT):
            ax.plot(wd, BE[:, k], color=CTX_L, lw=0.7)
    ax.plot(wd, np.nanmedian(BE, axis=1), color=INK2, lw=1.2)
    ax.plot(wd, BE[:, ka], color=FAIL, lw=1.4, marker="o", ms=2.8)
    ax.text(wd[-1], BE[-1, ka] + 0.25, f"…{short(ANOM)}", fontsize=7, color=INK, ha="center", va="bottom")
    ax.set_ylabel("Thermal resistance (K/kW)")
    ax.set_ylim(2.5, 8.6)
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mpl.dates.DayLocator(bymonthday=[5, 15, 25]))
    ax.set_title("(a) Weekly thermal resistance")
    ax = axs[1]
    ONLINE = np.load(OUT / "monitor_online_arrays.npz")
    ud = ONLINE["ud"]
    dd = [start + pd.Timedelta(days=float(v)) for v in ud]
    cu = ONLINE["cusum"]
    for k, s in enumerate(SN):
        if s not in (ANOM, QUNIT):
            ax.plot(dd, cu[:, k], color=CTX_L, lw=0.7)
    ax.plot(dd, cu[:, kq], color=NIGHTQ, lw=1.3)
    ax.plot(dd, cu[:, ka], color=FAIL, lw=1.4)
    h = MON["cusum"]["h"]
    ax.axhline(h, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ref_end = start + pd.Timedelta(days=MON["cusum"]["ref_days"])
    ax.axvspan(dd[0], ref_end, color=CTX_LL, alpha=0.6, lw=0, gid="ignore")
    ax.text(dd[0] + pd.Timedelta(days=0.6), 46, "reference", fontsize=7, color=INK2, va="top")
    ax.text(dd[0] + pd.Timedelta(days=0.6), h + 1.2, "alarm threshold", fontsize=7, color=INK2)
    aq = start + pd.Timedelta(days=MON["cusum"]["alarm_day"][QUNIT])
    al = start + pd.Timedelta(days=MON["cusum"]["alarm_day"][ANOM])
    i_q = int(np.argmax(cu[:, kq] > 30))
    ax.text(dd[i_q] - pd.Timedelta(days=1.0), 30, f"…{short(QUNIT)}\nnight Q\n{aq:%d %b}", fontsize=7, color=INK,
            ha="right", va="center")
    i_a = int(np.argmax(cu[:, ka] > 14))
    ax.text(dd[i_a] + pd.Timedelta(days=3.0), 12, f"…{short(ANOM)}\nalarm\n{al:%d %b}", fontsize=7, color=INK,
            ha="left", va="center")
    ax.set_ylim(0, 48)
    ax.set_ylabel("CUSUM (standardised)")
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mpl.dates.DayLocator(bymonthday=[1, 15]))
    ax.set_title("(b) CUSUM of daily residuals")
    ax = axs[2]
    nq = MON["night_q"]
    CK = json.loads((OUT / "checks.json").read_text())
    v = MA["up_vals"]
    xx = np.arange(1, len(v) + 1)
    lo_, hi_ = CK["night_uplift"]["ci95_two_night_blocks"]
    x1 = len(v) + 0.5
    ax.fill_between([0.5, x1], lo_, hi_, color=NIGHTQ, alpha=0.15, lw=0)
    ax.scatter(xx, v, s=11, color=NIGHTQ, edgecolor="white", linewidth=0.4, zorder=3)
    ax.hlines(nq["uplift_mean"], 0.5, x1, color=NIGHTQ, lw=1.2)
    ax.hlines(nq["twin_pred_median_beta"], 0.5, x1, color=CTX, lw=0.9, ls=(0, (3, 2)))
    ax.hlines(nq["twin_pred_day_beta"], 0.5, x1, color=CTX, lw=0.9, ls=(0, (1, 1.5)))
    xt = len(v) + 1.0
    ax.text(xt, nq["uplift_mean"], f"measured\n{nq['uplift_mean']:.1f} K", va="center", fontsize=7, color=INK)
    ax.text(xt, nq["twin_pred_median_beta"] + 0.3, "twin, fleet\ncooling", va="center", fontsize=7, color=INK2)
    ax.text(xt, nq["twin_pred_day_beta"] - 0.5, "twin, unit's\nday cooling", va="center", fontsize=7, color=INK2)
    ax.set_ylim(0, 17)
    ax.set_xlim(0.5, len(v) + 6.8)
    ax.set_xticks([1, 6, 12, 18])
    ax.set_xlabel(f"Night (inverter …{short(QUNIT)})")
    ax.set_ylabel("Warmer than peers (K)", labelpad=1)
    ax.set_title("(c) Night uplift at 85 kvar")
    save(fig, "figA1_monitor")


# ===================================================================== Appendix B: condition-factor diagnostics
def fig_stress():
    with open(OUT / "mission_profiles.pkl", "rb") as f:
        S = pickle.load(f)
    Ac = np.array([MJ["A"]["base"][s]["comb"] for s in SN])
    fig, axs = plt.subplots(1, 3, figsize=(W2, H), layout="constrained", width_ratios=[1, 1.08, 1.0])
    ax = axs[0]
    lo, hi = SN[int(np.argmin(Ac))], SN[int(np.argmax(np.where(np.array(SN) == ANOM, -1, Ac)))]
    med = SN[int(np.argsort(Ac)[len(Ac) // 2])]
    for s, col, lab in ((hi, SEQ_BLUE[2], "most stressed"), (med, SEQ_BLUE[1], "median"),
                        (lo, SEQ_BLUE[0], "least stressed")):
        cy = S["cyc"][(s, "base", 5.0)]
        vd = S["valid"][SN.index(s)].sum()
        x = np.sort(cy["dT"].astype(float))[::-1]
        n = np.cumsum(cy["n"].astype(float)[np.argsort(cy["dT"])[::-1]]) / vd
        ax.step(x, n, where="post", color=col, lw=1.3, label=f"{lab} (…{short(s)})")
    ax.set_yscale("log")
    ax.set_xlabel("Junction swing of a cycle (K)")
    ax.set_ylabel("Cycles per day ≥ swing")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 75)
    ax.set_ylim(1e-2, 300)
    ax.set_title("(a) Rainflow spectra")
    ax = axs[1]
    feat = pd.DataFrame(MON["features"]).set_index("SN")
    e = feat.loc[SN, "E_day_kWh"].values
    th = feat.loc[SN, "theta"].values
    sc = ax.scatter(e, Ac, c=th, cmap=DIV, vmin=-3, vmax=3, s=22, edgecolor=INK2, linewidth=0.3, zorder=3)
    ka, kq = SN.index(ANOM), SN.index(QUNIT)
    ax.text(e[ka] - 22, Ac[ka], f"…{short(ANOM)}", ha="right", va="center", fontsize=7, color=INK)
    ax.text(e[kq], Ac[kq] + 0.13, f"…{short(QUNIT)}", ha="center", va="bottom", fontsize=7, color=INK)
    cb = fig.colorbar(sc, ax=ax, pad=0.01, aspect=20, ticks=[-3, 0, 3])
    cb.set_label("Cabinet offset $\\theta_k$ (K)", labelpad=1)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, length=2)
    ax.set_xlabel("Median daily energy (kWh)")
    ax.set_ylabel("Condition factor $A_k$")
    ax.set_xlim(480, 1080)
    ax.set_ylim(0.3, 2.6)
    ax.set_title("(b) Condition factor and load")
    ax = axs[2]
    sc_ = CJ["measured"]["scenario_A"]
    base = np.array(sc_["base"])
    lab = [("pf95", "PF 0.95, day"), ("pf90", "PF 0.90, day"), ("qnight", "85 kvar, night"), ("amb2", "ambient +2 K")]
    rng_ = np.random.default_rng(1)
    for i, (k, _) in enumerate(lab):
        r = np.array(sc_[k]) / base
        keep = np.array([s != QUNIT for s in SN]) if k == "qnight" else np.ones(len(SN), bool)
        ax.scatter(r[keep], i + rng_.uniform(-0.17, 0.17, keep.sum()), s=8, color=DT, alpha=0.7,
                   edgecolor="none", zorder=3)
        m = np.median(r[keep])
        ax.vlines(m, i - 0.3, i + 0.3, color=INK, lw=1.3, zorder=4)
        ax.text(max(r[keep].max(), 1.03) + 0.04, i, f"×{m:.2f}", va="center", fontsize=7, color=INK2)
    ax.axvline(1, color=CTX, lw=0.6)
    ylabels_rows(ax, [t for _, t in lab])
    ax.set_xlim(0.85, 2.1)
    ax.set_xlabel("$A_k$ relative to measured operation")
    ax.set_title("(c) Operating mode (dots: units)")
    save(fig, "figB1_stress")


# ===================================================================== Appendix C: temporal representativeness (NIST)
def fig_seasons():
    NJ = json.loads((OUT / "nist.json").read_text())
    WR = pd.read_csv(OUT / "nist_windows.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, H), layout="constrained", width_ratios=[1, 1.0, 1.05])
    ax = axs[0]
    WR["mid"] = pd.to_datetime(WR.start) + pd.Timedelta(days=18)
    WR["m"] = WR["mid"].dt.month
    ax.axvspan(4.5, 5.6, color=CTX_LL, alpha=0.8, lw=0, gid="ignore")
    ax.text(5.05, 0.14, "Bali\nwindow", ha="center", va="bottom", fontsize=7, color=INK2)
    for mech, mk, col, lab in (("arrh", "s", INK2, "non-cycling wear"), ("bond", "v", DT, "bond wire"),
                               ("solder", "^", CTX, "solder")):
        g = np.exp(0.5 * (np.log(WR[f"sf_{mech}_C"]) + np.log(WR[f"sf_{mech}_G"])))
        mm = g.groupby(WR.m).median()
        ax.plot(mm.index, mm.values, "-", marker=mk, color=col, ms=3, lw=1.0, label=lab)
    ax.axhline(1, color=CTX, lw=0.6)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.set_ylim(0.12, 7)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax.set_xlim(0.5, 12.5)
    ax.set_xlabel("Month at window centre")
    ax.set_ylabel("Damage, window ÷ year")
    ax.legend(loc="upper left", ncol=1, handlelength=1.4)
    ax.set_title("(a) Five-week window vs its year")
    ax = axs[1]
    ann = {int(y): v["logratio"] for y, v in NJ["annual"].items()}
    WR["ratio"] = np.exp(WR.err_rel + WR.year.map(ann))
    ax.scatter(WR["mid"], WR["ratio"], s=5, color=CTX_L, edgecolor="none", label="five-week windows")
    for y, lr in ann.items():
        ax.plot([pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")], [np.exp(lr)] * 2, color=DT, lw=2.0,
                solid_capstyle="butt", label="calendar year" if y == min(ann) else None)
    ax.axhline(1, color=CTX, lw=0.6)
    ax.set_ylabel("Stress ratio between units")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 1.5, 2, 3], ["0.5", "1", "1.5", "2", "3"])
    ax.set_ylim(0.45, 4.2)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.legend(loc="upper left", markerscale=2)
    ax.set_title("(b) Between-unit stress ratio")
    ax = axs[2]
    R = NJ["recon"]
    rows = [("non-cycling wear", R["abs"]["arrh"]), ("solder", R["abs"]["solder"]), ("bond wire", R["abs"]["bond"]),
            ("ratio between units", R["rel"])]
    for i, (lab, v) in enumerate(rows):
        e0, e1 = 100 * (np.exp(v["win"]["median"]) - 1), 100 * (np.exp(v["rec"]["median"]) - 1)
        ax.hlines(i, min(e0, e1), max(e0, e1), color=CTX_L, lw=1.0, zorder=1)
        ax.plot(e0, i, "o", ms=4.2, mfc="white", mec=CTX, mew=1.0, zorder=2, label="one window" if i == 0 else None)
        ax.plot(e1, i, "o", ms=4.2, color=DT, mec="white", mew=0.5, zorder=3, label="rebuilt year" if i == 0 else None)
    ylabels_rows(ax, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Median error vs measured year (%)")
    ax.legend(loc="lower right")
    ax.set_title("(c) Seasonal reconstruction")
    save(fig, "figC1_seasons")


# ===================================================================== Appendix D (optional): unit rates, portfolio
def fig_rates():
    """Distribution of unit rates in the 500-unit portfolio: DT tariff vs energy GLM, against the class rate (= 1)."""
    CA = np.load(OUT / "central_arrays.npz")
    r = CA["T_twin"] / CA["T_twin"].mean()
    g = CA["T_yield"] / CA["T_yield"].mean()
    bins = np.arange(0.4, 2.31, 0.05)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 1.95), layout="constrained", sharex=True)
    for ax, v, col, lab in ((a1, r, DT, "DT rate"), (a2, g, CTX, "energy regression rate")):
        ax.hist(v, bins=bins, color=col, edgecolor="white", linewidth=0.4, zorder=2)
        ax.axvline(1, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=3)
        ax.set_ylim(0, 125)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="x", visible=False)
        p10, p90 = np.quantile(v, [0.1, 0.9])
        ax.text(2.28, 118, f"{lab}\nP90/P10 = {p90 / p10:.2f}", fontsize=7, color=INK, ha="right", va="top")
    a1.text(1.02, 118, "class rate", fontsize=7, color=INK2, ha="left", va="top")
    a2.set_xlim(0.4, 2.3)
    a2.set_xlabel("Unit rate ÷ class rate")
    fig.supylabel("Units", fontsize=8)
    save(fig, "figD1_rates")


# ===================================================================== Appendix E: PRCC heat map (single column)
def fig_psa():
    """PRCC as a shaded table: only |PRCC| >= 0.3 is shown; warm = the input raises the result, cool = lowers it."""
    prcc = PJ["prcc"]
    outs = [("rank_rho", "unit\nranking"), ("premium_p90_p10", "premium\nspread"), ("pure_mean", "premium\nlevel"),
            ("mis_twin", "DT\nerror"), ("mis_yield", "regression\nerror"), ("br_stepped_dt", "payout\nmismatch")]
    lab = {"r_jh": "junction rise $r_{jh}$", "b1": "cycle exponent $b_1$", "n_cm": "Coffin–Manson $n$",
           "Ea_s": "solder activation", "Ea_a": "non-cycling activation $E_a$",
           "w_bond": "bond-wire weight", "w_solder": "solder weight",
           "lam_bar": r"base failure rate $\bar\lambda$", "rho_w": r"wear-out share $\rho_w$",
           "psi": r"thermally driven share $\psi$", "kappa": r"Weibull shape $\kappa$",
           "pd_scale": "repair cost", "dt_scale": "downtime", "price": "energy price",
           "sigma_z": r"shared frailty $\sigma_z$", "p_E": "serial-defect probability", "k_E": "serial-defect size",
           "anom_share": "share of faulty units", "E_r": "heat sensitivity $E_r$", "D": "heat-season days",
           "dT_H0": "heat anomaly", "cloud_amp": "cloud seasonality", "sigma_win": r"window-to-year error $\sigma_w$"}
    ins = list(lab)
    M = np.array([[prcc[o][i] for i in ins] for o, _ in outs]).T
    keep = np.abs(M).max(axis=1) >= 0.3
    M = M[keep]
    ins_k = [lab[i] for i, k in zip(ins, keep) if k]
    warm = ["#f6dccd", "#eab08f", "#d9804f"]
    cool = ["#dde6f2", "#b3c6e0", "#7f9cc6"]
    fig, ax = plt.subplots(figsize=(W1, 2.55), layout="constrained")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if abs(v) < 0.3:
                continue
            step = 0 if abs(v) < 0.5 else (1 if abs(v) < 0.75 else 2)
            ax.add_patch(mpl.patches.Rectangle((j - 0.47, i - 0.42), 0.94, 0.84, color=(warm if v > 0 else cool)[step],
                                               lw=0, zorder=1))
            ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=7, color=INK,
                    gid="ondata", zorder=2)
    for i in range(M.shape[0] + 1):
        ax.axhline(i - 0.5, color="#ecebe7", lw=0.5, zorder=0)
    ax.set_xlim(-0.5, M.shape[1] - 0.5)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    ax.set_xticks(range(len(outs)), [t for _, t in outs], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ins_k)), ins_k, fontsize=7.2)
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0, pad=2)
    save(fig, "figE1_psa")


# ===================================================================== approved review layout (original section order)
def fig_results():
    """Premium allocation and finite-scenario credibility choice."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.45), layout="constrained", width_ratios=[1.52, 1.0])
    panel_alloc(a)
    a.set_title("(a) Premium allocation, 2,000 scenarios")
    panel_regret(b)
    b.set_title("(b) Weight on the twin")
    save(fig, "fig5_results")


def fig_paramalloc():
    fig, ax = plt.subplots(figsize=(W1, 2.15), layout="constrained")
    panel_basis(ax)
    ax.set_title("Indexed payout allocation")
    save(fig, "fig7_parametric")


def fig_change():
    """Fig. 6: (a) reactive power, (b) cooling defects, (c) heat event, (d) payout structures."""
    fig = plt.figure(figsize=(W2, 2.12), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[2.2, 1.9], wspace=0.0)
    a, b = left.subplots(1, 2)
    c, d = right.subplots(1, 2, width_ratios=[0.95, 1.0])
    panel_opmode(a)
    a.set_title("(a) Operating mode")
    a.set_xlabel("Change in expected loss (%)")
    panel_defects(b)
    b.set_title("(b) Cooling defects")
    b.set_xlabel("Change in expected loss (%)")
    b.set_yticks(range(3), ["+3 K offset", "+2 K/kW resistance", "both"])
    hk = [mpl.lines.Line2D([], [], color=DT, marker="o", ms=4.2, mec="white", mew=0.5, lw=2.2, alpha=0.8),
          mpl.lines.Line2D([], [], **MK["glm"]), mpl.lines.Line2D([], [], **MK["glmt"]),
          mpl.lines.Line2D([], [], **MK["cls"])]
    left.legend(hk, ["full DT, P10–P90", "energy", "energy + temp.", "class"],
                loc="outside lower center", ncol=4, handlelength=1.2, columnspacing=1.0)
    panel_heat(c)
    c.set_title("(c) Regional heat event")
    panel_payout(d)
    d.set_title("(d) Heat-index payouts")
    save(fig, "fig6_change")


if __name__ == "__main__":
    ALL = ["twin", "condition", "sees", "trust", "param", "monitor", "stress", "seasons", "rates", "psa"]
    for w in sys.argv[1:] or ALL:
        globals()[f"fig_{w}"]()
    bad = {k: len(v) for k, v in ISSUES.items() if v}
    print("figures with layout issues:", bad if bad else "none")
