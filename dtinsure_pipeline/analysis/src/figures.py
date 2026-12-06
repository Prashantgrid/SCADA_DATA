"""Publication figures (vector PDF + PNG preview): main-text Figs. 1 and 3-9 (Fig. 2 is TikZ in the manuscript) and
appendix Figs. A.1, B.1, C.1, E.1. Functions of earlier versions (field, stress, pricing, capital, decisions, psa) are
kept but not run by default.

Layout rules: at most two panels per row in full-width figures; three-panel figures are single-column stacks;
legends sit in empty regions or outside the plot area; every figure passes figcheck (no text collisions, no
legend or label covering data) before it is saved. Colour-blind-safe categorical order validated with the dataviz
palette validator (blue, orange, aqua, violet; worst adjacent CVD dE 9.2).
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
import figcheck
import scada

OUT = scada.ROOT / "out"
FIG = scada.ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, MUTED, GRID, CTX = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#c9c7c0"
SEQ = ["#b7d3f6", "#86b6ef", "#5598e7", "#256abf", "#104281"]          # sequential blue (ordinal steps)
DIV_NEG, DIV_MID, DIV_POS = "#2a78d6", "#f0efec", "#e34948"

mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.35,
    "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 6, "figure.dpi": 150,
    "figure.constrained_layout.h_pad": 0.06, "figure.constrained_layout.w_pad": 0.06,
    "figure.constrained_layout.hspace": 0.06, "figure.constrained_layout.wspace": 0.06,
})
W1, W2 = 3.49, 7.22     # column and text width of the elsarticle 5p layout [in]
ISSUES = {}


def save(fig, name):
    issues = figcheck.check(fig)
    ISSUES[name] = issues
    print(f"[{name}] layout issues: {len(issues)}")
    for i in issues:
        print("   ", i)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.03, dpi=220)
    plt.close(fig)


def short(s):
    return s[-4:]


def label_box(ax, x, y, s, **kw):
    """Text with a white halo so that it stays readable where it sits close to grid lines."""
    kw.setdefault("fontsize", 7.3)
    kw.setdefault("color", INK2)
    return ax.text(x, y, s, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), **kw)


TJ = json.loads((OUT / "thermal.json").read_text())
MON = json.loads((OUT / "monitor.json").read_text())
MJ = json.loads((OUT / "mission.json").read_text())
CJ = json.loads((OUT / "central.json").read_text())
PJ = json.loads((OUT / "psa.json").read_text())
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
MA = np.load(OUT / "monitor_arrays.npz", allow_pickle=True)
CA = np.load(OUT / "central_arrays.npz")
SN = list(TA["SN"])
ANOM, QUNIT = MON["anomaly_unit"], MON["night_q"]["unit"]
time = pd.to_datetime(TA["time"].astype("datetime64[m]"))


# ======================================================================= Fig. 3 — thermal twin (full width, 2 rows)
def fig_twin():
    d = scada.load()
    P = scada.panel(d, "P", time)
    Tv, pred, test = TA["Tv"], TA["pred_test"], TA["test"]
    fig = plt.figure(figsize=(W2, 4.25), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.25], hspace=0.04)
    # (a) three held-out days of a typical unit: power (small) above temperature
    u = "ES2230160606"
    k = SN.index(u)
    t0 = pd.Timestamp("2026-05-27 05:00")
    sel = (time >= t0) & (time < t0 + pd.Timedelta(days=3))
    ax0, ax1 = top.subplots(2, 1, sharex=True, height_ratios=[0.8, 1.6])
    ax0.fill_between(time[sel], 0, P[u].values[sel], color=BLUE, alpha=0.25, lw=0)
    ax0.plot(time[sel], P[u].values[sel], color=BLUE, lw=0.7)
    ax0.set_ylabel("AC power\n(kW)")
    ax0.set_ylim(0, 220)
    ax0.set_yticks([0, 100, 200])
    ax0.tick_params(labelbottom=False)
    ax0.set_title(f"a  Measured and predicted cabinet temperature on held-out days (inverter …{short(u)})")
    ax1.plot(time[sel], Tv[sel, k], color=INK2, lw=0.9, label="measured")
    ax1.plot(time[sel], np.where(test[sel, k], pred[sel, k], np.nan), color=ORANGE, lw=1.2, label="twin prediction")
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_ylim(20, 66)
    ax1.set_yticks([20, 30, 40, 50, 60])
    ax1.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    ax1.xaxis.set_major_locator(mpl.dates.DayLocator())
    ax1.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    # (b) hold-out RMSE per unit
    ax2, ax3 = bot.subplots(1, 2, width_ratios=[1, 1.05])
    ho = TJ["holdout"]
    r_t = np.array([ho["rmse_units"][s] for s in SN])
    order = np.argsort(r_t)
    y = np.arange(len(SN))
    ax2.hlines(y, 0, r_t[order], color=CTX, lw=0.9)
    cols = [ORANGE if SN[i] == ANOM else (VIOLET if SN[i] == QUNIT else BLUE) for i in order]
    ax2.scatter(r_t[order], y, s=18, c=cols, zorder=3, edgecolor="white", linewidth=0.6)
    base = ho["naive_rmse_excl_worst"]
    ax2.axvline(base, color=MUTED, lw=0.9, ls=(0, (3, 2)))
    ax2.text(base + 0.1, 1.0, "same twin without\nits load term", color=INK2, fontsize=7.3, va="center")
    ax2.set_yticks(y)
    ax2.set_yticklabels([short(SN[i]) for i in order], fontsize=7)
    ax2.set_ylabel("Inverter (last 4 digits of serial)")
    ax2.set_xlabel("Error on days not used for fitting, RMSE (K)")
    ax2.set_xlim(0, 5.6)
    ax2.set_ylim(-0.7, len(SN) - 0.3)
    ax2.grid(axis="y", visible=False)
    ax2.set_title("b  Prediction error of each inverter")
    for s, txt in ((ANOM, "thermal drift"), (QUNIT, "reactive power at night")):
        i = order.tolist().index(SN.index(s))
        ax2.text(r_t[SN.index(s)] + 0.18, i, txt, va="center", fontsize=7.3, color=INK2)
    # (c) loss model
    on = d[d.Status.isin(scada.ON_GRID) & (d.P > 2) & (d.Pdc > 0)].sample(40000, random_state=1)
    ax3.hexbin(on.S, (on.Pdc - on.P), gridsize=45, extent=(0, 215, 0, 6), mincnt=1,
               cmap=mpl.colors.ListedColormap(SEQ), bins="log", linewidths=0)
    s_ = np.linspace(0, 215, 100)
    c = TJ["loss_model"]["c"]
    ax3.plot(s_, c[0] + c[1] * s_ + c[2] * s_ ** 2, color=ORANGE, lw=1.5, label=f"quadratic fit, $R^2$ = {TJ['loss_model']['r2']:.2f}")
    ax3.scatter([], [], marker="h", s=30, color=SEQ[3], label="one-minute records\n(darker = more records)")
    ax3.legend(loc="upper left")
    ax3.set_xlabel("Apparent power (kVA)")
    ax3.set_ylabel("Converter loss, DC in − AC out (kW)")
    ax3.set_xlim(0, 220)
    ax3.set_ylim(0, 6.5)
    ax3.set_title("c  Converter loss against apparent power")
    save(fig, "fig3_twin")


# ======================================================================= Fig. 4 — condition monitoring (single column)
def fig_monitor():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.55), layout="constrained", width_ratios=[1, 1.05, 1.05])
    BE, wk = MA["BE"], MA["wk"] + 3.5
    start = pd.Timestamp(MON["cusum"]["start_date"])
    wd = [start + pd.Timedelta(days=float(x)) for x in wk]
    ka, kq = SN.index(ANOM), SN.index(QUNIT)
    # (a) weekly thermal resistance
    ax = axs[0]
    first = True
    for k, s in enumerate(SN):
        if s in (ANOM, QUNIT):
            continue
        ax.plot(wd, BE[:, k], color=CTX, lw=0.8, label="16 regular inverters" if first else None)
        first = False
    ax.plot(wd, np.nanmedian(BE, axis=1), color=INK2, lw=1.4, label="fleet median")
    ax.plot(wd, BE[:, ka], color=ORANGE, lw=1.8, marker="o", ms=3.5, label=f"inverter …{short(ANOM)}")
    ax.set_ylabel("Thermal resistance\n(K per kW of loss)")
    ax.set_ylim(2.5, 8.9)
    ax.legend(loc="upper left", ncol=1)
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mpl.dates.DayLocator(bymonthday=[5, 15, 25]))
    ax.set_title("a  Weekly thermal resistance")
    # (b) CUSUM
    ax = axs[1]
    ud = MA["ud"]
    dd = [start + pd.Timedelta(days=float(x)) for x in ud]
    cu = MA["cusum"]
    for k, s in enumerate(SN):
        if s in (ANOM, QUNIT):
            continue
        ax.plot(dd, cu[:, k], color=CTX, lw=0.8)
    ax.plot(dd, cu[:, kq], color=VIOLET, lw=1.5)
    ax.plot(dd, cu[:, ka], color=ORANGE, lw=1.8)
    h = MON["cusum"]["h"]
    ax.axhline(h, color=INK2, lw=0.9, ls=(0, (3, 2)))
    ref_end = start + pd.Timedelta(days=MON["cusum"]["ref_days"])
    ax.axvspan(dd[0], ref_end, color=GRID, alpha=0.7, lw=0, gid="ignore")
    ax.text(dd[0] + pd.Timedelta(days=0.7), 46, "reference:\nfirst two\nweeks", fontsize=7.0, color=INK2, va="top")
    ax.text(dd[0] + pd.Timedelta(days=0.7), h + 1.5, "alarm threshold", fontsize=7.3, color=INK2)
    aq = start + pd.Timedelta(days=MON["cusum"]["alarm_day"][QUNIT])
    al = start + pd.Timedelta(days=MON["cusum"]["alarm_day"][ANOM])
    i_q = int(np.argmax(cu[:, kq] > 34))
    i_q2 = int(np.argmax(cu[:, kq] > 24))
    ax.annotate(f"…{short(QUNIT)}: night Q\nfrom {aq:%d %b}", xy=(dd[i_q2], 24), xytext=(dd[0] + pd.Timedelta(days=0.7), 27),
                fontsize=7.0, color=INK2, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=1))
    i_a = int(np.argmax(cu[:, ka] > 12))
    ax.text(dd[i_a] + pd.Timedelta(days=1.0), 11, f"…{short(ANOM)}:\ndrift,\nalarm\n{al:%d %b}",
            fontsize=7.0, color=INK2, ha="left", va="center")
    ax.set_ylim(0, 48)
    ax.set_ylabel("CUSUM statistic\n(standardised residuals)")
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mpl.dates.DayLocator(bymonthday=[1, 15]))
    ax.set_title("b  CUSUM of daily residuals")
    # (c) reactive power at night
    ax = axs[2]
    nq = MON["night_q"]
    CK = json.loads((OUT / "checks.json").read_text())
    v = MA["up_vals"]
    x = np.arange(1, len(v) + 1)
    lo_, hi_ = CK["night_uplift"]["ci95_two_night_blocks"]
    ax.fill_between([0, len(v) + 0.5], lo_, hi_, color=VIOLET, alpha=0.18, lw=0)
    ax.scatter(x, v, s=16, color=VIOLET, edgecolor="white", linewidth=0.5, zorder=3)
    x1 = len(v) + 0.5
    ax.hlines(nq["uplift_mean"], 0, x1, color=VIOLET, lw=1.4)
    ax.hlines(nq["twin_pred_median_beta"], 0, x1, color=INK2, lw=0.9, ls=(0, (3, 2)))
    ax.hlines(nq["twin_pred_day_beta"], 0, x1, color=MUTED, lw=0.9, ls=(0, (3, 2)))
    xt = len(v) + 1.2
    ax.text(xt, nq["uplift_mean"], f"measured,\nmean {nq['uplift_mean']:.1f} K", va="center", fontsize=7.3,
            color=INK)
    ax.text(xt, nq["twin_pred_median_beta"] + 0.2, "twin, fleet-\ntypical cooling", va="center", fontsize=7.3,
            color=INK2)
    ax.text(xt, nq["twin_pred_day_beta"] - 0.6, "twin, this unit's\ndaytime cooling", va="center",
            fontsize=7.3, color=INK2)
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlim(0, len(v) + 7.5)
    ax.set_xticks([1, 6, 12, 18])
    ax.set_xlabel(f"Night (inverter …{short(QUNIT)})")
    ax.set_ylabel("Cabinet warmer than\npeers at night (K)")
    ax.set_title("c  Night uplift at 85 kvar")
    save(fig, "figA1_monitor")


# ======================================================================= Fig. 5 — stress and acceleration (2 x 2)
def fig_stress():
    with open(OUT / "mission_profiles.pkl", "rb") as f:
        S = pickle.load(f)
    Ac = np.array([MJ["A"]["base"][s]["comb"] for s in SN])
    fig = plt.figure(figsize=(W2, 5.2), layout="constrained")
    rows_ = fig.subfigures(2, 1, hspace=0.03)
    axs = np.array([rows_[0].subplots(1, 2), rows_[1].subplots(1, 2, width_ratios=[1, 1.08])])
    # (a) cycle spectra
    ax = axs[0, 0]
    lo, hi = SN[int(np.argmin(Ac))], SN[int(np.argmax(np.where(np.array(SN) == ANOM, -1, Ac)))]
    med = SN[int(np.argsort(Ac)[len(Ac) // 2])]
    for s, col, lab in ((hi, ORANGE, "most stressed"), (med, INK2, "median"), (lo, AQUA, "least stressed")):
        c = S["cyc"][(s, "base", 5.0)]
        vd = S["valid"][SN.index(s)].sum()
        x = np.sort(c["dT"].astype(float))[::-1]
        n = np.cumsum(c["n"].astype(float)[np.argsort(c["dT"])[::-1]]) / vd
        ax.step(x, n, where="post", color=col, lw=1.5, label=f"{lab} inverter (…{short(s)})")
    ax.set_yscale("log")
    ax.set_xlabel("Junction temperature swing of a cycle (K)")
    ax.set_ylabel("Cycles per day at least this large")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 75)
    ax.set_ylim(1e-2, 300)
    ax.set_title("a  Junction-temperature cycle spectra")
    # (b) acceleration by mechanism
    ax = axs[0, 1]
    order = np.argsort(Ac)
    y = np.arange(len(SN))
    ci = np.array([MJ["A_base_ci"][s] for s in SN])
    mech = {m: np.array([MJ["A"]["base"][s][m] for s in SN]) for m in ("bond", "solder", "arrh")}
    ax.hlines(y, ci[order, 0], ci[order, 1], color=BLUE, lw=2.6, alpha=0.3)
    for m, col, mk, lab in (("bond", ORANGE, "v", "bond wire"), ("solder", AQUA, "^", "solder"),
                            ("arrh", VIOLET, "s", "non-cycling wear")):
        ax.scatter(mech[m][order], y, s=13, marker=mk, color=col, edgecolor="none", label=lab, zorder=3)
    ax.scatter(Ac[order], y, s=28, color=BLUE, edgecolor="white", linewidth=0.6, zorder=4,
               label="all mechanisms (bar: 90% CI)")
    ax.axvline(1, color=MUTED, lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.12, 5)
    ax.set_xticks([0.2, 0.5, 1, 2, 4])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels([short(SN[i]) for i in order], fontsize=7)
    ax.set_ylim(-0.7, len(SN) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Acceleration factor (median inverter = 1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, markerscale=1.3, columnspacing=1.0)
    ax.set_title("b  Acceleration by failure mechanism")
    # (c) drivers
    ax = axs[1, 0]
    feat = pd.DataFrame(MON["features"]).set_index("SN")
    e = feat.loc[SN, "E_day_kWh"].values
    th = feat.loc[SN, "theta"].values
    sc = ax.scatter(e, Ac, c=th, cmap=mpl.colors.LinearSegmentedColormap.from_list("d", [DIV_NEG, DIV_MID, DIV_POS]),
                    vmin=-3, vmax=3, s=40, edgecolor=INK2, linewidth=0.4, zorder=3)
    ka, kq = SN.index(ANOM), SN.index(QUNIT)
    ax.text(e[ka] - 22, Ac[ka], f"…{short(ANOM)} thermal drift", ha="right", va="center", fontsize=7.3, color=INK2)
    ax.text(e[kq], Ac[kq] + 0.13, f"…{short(QUNIT)} night reactive\npower (not in fit)", ha="center", va="bottom",
            fontsize=7.3, color=INK2)
    cb = fig.colorbar(sc, ax=ax, pad=0.01, aspect=25)
    cb.set_label("Cabinet temperature offset (K)")
    cb.outline.set_linewidth(0.4)
    ax.set_xlabel("Median daily energy (kWh)")
    ax.set_ylabel("Acceleration factor")
    keep = np.array([x != QUNIT for x in SN])
    X = np.column_stack([np.ones(keep.sum()), np.log(e[keep]), th[keep], feat.loc[SN, "beta"].values[keep]])
    yv = np.log(Ac[keep])
    cf = np.linalg.lstsq(X, yv, rcond=None)[0]
    r2 = 1 - np.var(yv - X @ cf) / np.var(yv)
    ax.text(0.03, 0.97, f"energy, offset and thermal resistance\nexplain {100 * r2:.0f}% of the variance",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.3, color=INK)
    ax.set_xlim(480, 1080)
    ax.set_ylim(0.3, 2.6)
    ax.set_title("c  Acceleration against daily energy")
    # (d) operating policies
    ax = axs[1, 1]
    sc_ = CJ["measured"]["scenario_A"]
    base = np.array(sc_["base"])
    lab = [("pf95", "power factor 0.95, by day"), ("pf90", "power factor 0.90, by day"),
           ("qnight", "85 kvar at night"), ("amb2", "ambient +2 K"),
           ("cap160", "export cap 160 kW"), ("cap142", "export cap 142.5 kW")]
    rng_ = np.random.default_rng(1)
    for i, (k, t) in enumerate(lab):
        r = np.array(sc_[k]) / base
        keep = np.array([x != QUNIT for x in SN]) if k == "qnight" else np.ones(len(SN), bool)
        ax.scatter(r[keep], i + rng_.uniform(-0.17, 0.17, keep.sum()), s=11, color=BLUE, alpha=0.8,
                   edgecolor="none", zorder=3, label="one inverter" if i == 0 else None)
        m = np.median(r[keep])
        ax.vlines(m, i - 0.32, i + 0.32, color=INK, lw=1.6, zorder=4, label="median" if i == 0 else None)
        ax.text(max(r[keep].max(), 1.03) + 0.04, i, f"×{m:.2f}", va="center", fontsize=7.3, color=INK2)
    ax.axvline(1, color=MUTED, lw=0.9)
    ax.set_yticks(range(len(lab)))
    ax.set_yticklabels([t for _, t in lab])
    ax.set_ylim(len(lab) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.6, 2.25)
    ax.set_xlabel("Change in acceleration factor (× measured)")
    ax.legend(loc="lower right")
    ax.set_title("d  Acceleration under operating policies")
    save(fig, "fig5_stress")


# ======================================================================= Fig. 6 — seasons and years (single column)
def fig_seasons():
    NJ = json.loads((OUT / "nist.json").read_text())
    WR = pd.read_csv(OUT / "nist_windows.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.55), layout="constrained", width_ratios=[1, 1.0, 1.12])
    # (a) one window vs the year, NIST
    ax = axs[0]
    WR["mid"] = pd.to_datetime(WR.start) + pd.Timedelta(days=18)
    WR["m"] = WR["mid"].dt.month
    ax.axvspan(4.5, 5.6, color=CTX, alpha=0.5, lw=0, gid="ignore")
    ax.text(5.05, 0.135, "Bali\nrecord", ha="center", va="bottom", fontsize=7.0, color=INK2)
    for mech, col, lab in (("arrh", VIOLET, "non-cycling wear"), ("bond", ORANGE, "bond wire"), ("solder", AQUA, "solder")):
        g = np.exp(0.5 * (np.log(WR[f"sf_{mech}_C"]) + np.log(WR[f"sf_{mech}_G"])))
        med = g.groupby(WR.m).median()
        ax.plot(med.index, med.values, "-o", color=col, ms=3.5, lw=1.4, label=lab)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2])
    ax.set_yticklabels(["0.25", "0.5", "1", "2"])
    ax.set_ylim(0.12, 6.5)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_xlim(0.5, 12.5)
    ax.set_xlabel("Month at the centre of a five-week window")
    ax.set_ylabel("Damage rate,\nwindow ÷ full year")
    ax.legend(loc="upper left", ncol=1, handlelength=1.4)
    ax.set_title("a  Five-week window vs its year")
    # (b) between-unit ratio: windows vs years
    ax = axs[1]
    ann = {int(y): v["logratio"] for y, v in NJ["annual"].items()}
    WR["ratio"] = np.exp(WR.err_rel + WR.year.map(ann))
    ax.scatter(WR["mid"], WR["ratio"], s=8, color=CTX, edgecolor="none", label="single five-week windows")
    for y, lr in ann.items():
        ax.plot([pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")], [np.exp(lr)] * 2, color=BLUE, lw=2.4,
                solid_capstyle="butt", label="full calendar year" if y == min(ann) else None)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.text(0.02, 0.97, "full-year ratio:\n" + ", ".join(f"{np.exp(lr):.2f} ({y})" for y, lr in ann.items()),
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color=INK)
    ax.set_ylabel("Stress ratio, canopy ÷\nground inverter")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 1.5, 2])
    ax.set_yticklabels(["0.5", "1", "1.5", "2"])
    ax.set_ylim(0.45, 4.2)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.set_title("b  Between-unit stress ratio")
    # (c) reconstruction error
    ax = axs[2]
    R = NJ["recon"]
    rows = [("non-cycling wear", R["abs"]["arrh"]), ("solder", R["abs"]["solder"]), ("bond wire", R["abs"]["bond"]),
            ("ratio between units", R["rel"])]
    for i, (lab, v) in enumerate(rows):
        e0, e1 = 100 * (np.exp(v["win"]["median"]) - 1), 100 * (np.exp(v["rec"]["median"]) - 1)
        ax.plot([e0, e1], [i, i], color=CTX, lw=2.0, zorder=1)
        ax.scatter([e0], [i], s=30, color=MUTED, zorder=2, label="one window" if i == 0 else None)
        ax.scatter([e1], [i], s=30, color=BLUE, zorder=3, label="rebuilt year" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Median error vs measured year (%)")
    ax.legend(loc="lower right")
    ax.set_title("c  Seasonal reconstruction")
    save(fig, "figC1_seasons")


# ======================================================================= Fig. 7 — pricing and benchmark tariffs (2 x 2)
def fig_pricing():
    fig = plt.figure(figsize=(W2, 5.2), layout="constrained")
    axs = np.array([sf.subplots(1, 2) for sf in fig.subfigures(2, 1, hspace=0.03)])
    lc = CJ["lifecycle"]
    ax = axs[0, 0]
    traj = lc["pure_premium_trajectory"]
    yrs = np.arange(1, 11)
    ends = np.array([traj[str(q)][-1] for q in range(5)], float)
    ypos = ends.copy()
    for _ in range(80):
        for q in range(1, 5):
            gap = ypos[q] - ypos[q - 1]
            if gap < 30:
                ypos[q] += (30 - gap) / 2
                ypos[q - 1] -= (30 - gap) / 2
    names = ["least stressed fifth", "2nd fifth", "3rd fifth", "4th fifth", "most stressed fifth"]
    for q in range(5):
        ax.plot(yrs, traj[str(q)], color=SEQ[q], lw=1.6, marker="o", ms=3)
        ax.text(10.4, ypos[q], f"{names[q]} ($\\bar A$ = {lc['A_quintile_means'][str(q)]:.2f})", va="center",
                fontsize=7.3, color=INK2)
    ax.set_xlim(0.5, 16.3)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_ylim(0, 400)
    ax.set_xlabel("Policy year (fleet is 3.5 years old at the start)")
    ax.set_ylabel("Expected insured loss\n(€ per inverter-year)")
    ax.set_title("a  Expected insured loss by stress quintile")
    ax = axs[0, 1]
    p = np.sort(CA["prem_dt"])
    age = CA["prem_age"][0]
    x = np.arange(1, len(p) + 1) / len(p) * 100
    ax.fill_between(x, p, age, where=p < age, color=ORANGE, alpha=0.2, lw=0, label="age-only premium above model premium")
    ax.fill_between(x, p, age, where=p >= age, color=BLUE, alpha=0.15, lw=0, label="age-only premium below model premium")
    ax.plot(x, p, color=BLUE, lw=1.8, label="twin-based premium")
    ax.plot([0, 100], [age, age], color=ORANGE, lw=1.4, label=f"age-only tariff, €{age:.0f} (same total)")
    ax.set_xlabel("Inverters ranked by twin-based premium (%)")
    ax.set_ylabel("Annual premium (€ per inverter)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 1.45 * p.max())
    ax.set_title("b  Deviations from the age-only tariff")
    ax = axs[1, 0]
    cm = CJ["comparators"]
    PA = np.load(OUT / "psa_arrays.npz")
    rows = [("age-only tariff", cm["age"]["misalloc"], PA["mis_age"], ORANGE),
            ("experience rating\n(5 yr of plant claims)", cm["experience5"]["misalloc"], PA["mis_exp5"], MUTED),
            ("yield-based tariff\n(priced on energy)", cm["yield_"]["misalloc"], PA["mis_yield"], AQUA),
            ("twin-based tariff", cm["twin"]["misalloc"], PA["mis_twin"], BLUE)]
    for i, (t, c0, arr, col) in enumerate(rows):
        lo, med, hi = np.quantile(arr, [0.05, 0.5, 0.95]) * 100
        ax.hlines(i, lo, hi, color=col, lw=2.6, alpha=0.45)
        ax.plot(med, i, "o", color=col, ms=6, mec="white", mew=0.6, zorder=3)
        ax.plot(c0 * 100, i, "D", color=INK, ms=3.8, zorder=4)
        ax.text(hi + 0.6, i, f"{med:.1f}%", va="center", fontsize=7.3, color=INK2)
    hk = [mpl.lines.Line2D([], [], color=INK, marker="D", ls="none", ms=3.8),
          mpl.lines.Line2D([], [], color=MUTED, marker="o", ms=5, mec="white", lw=2.6, alpha=0.8)]
    ax.legend(hk, ["central model", "median and 90% range over 2,000 parameter draws"], loc="upper center",
              bbox_to_anchor=(0.45, -0.2), ncol=2, columnspacing=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 38)
    ax.set_xlabel("Allocation error (% of total premium)")
    ax.set_title("c  Premium-allocation error by rating method")
    ax = axs[1, 1]
    adv = cm["adverse"]
    lab = [("age", "age-only tariff", ORANGE), ("experience5", "experience rating", MUTED),
           ("yield", "yield-based tariff", AQUA)]
    for i, (k, t, col) in enumerate(lab):
        v = adv[k]
        ax.barh(i, v["loss_ratio_stayers"] - 1, left=1, height=0.5, color=col)
        ax.text(v["loss_ratio_stayers"] + 0.01, i, f"{v['loss_ratio_stayers']:.2f}\n{100*v['share_leaving']:.0f}% of units leave",
                va="center", fontsize=7.3, color=INK2)
    ax.axvline(1, color=INK2, lw=0.9)
    ax.set_yticks(range(len(lab)))
    ax.set_yticklabels([t for _, t, _ in lab])
    ax.set_ylim(len(lab) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.95, 1.65)
    ax.set_xlabel("Loss ratio of remaining units")
    ax.set_title("d  Selection effects under competition")
    save(fig, "fig7_pricing")


# ======================================================================= Fig. 8 — capital and climate (2 x 2)
def fig_capital():
    PA = np.load(OUT / "psa_arrays.npz")
    fig = plt.figure(figsize=(W2, 5.1), layout="constrained")
    axs = np.array([sf.subplots(1, 2) for sf in fig.subfigures(2, 1, hspace=0.03)])
    ax = axs[0, 0]
    for L, col, lab in ((CA["loss_ind"], MUTED, "inverters independent"),
                        (CA["loss_ins"], BLUE, "correlated, central parameters"),
                        (PA["loss_pred"], ORANGE, "+ parameter uncertainty")):
        x = np.sort(L / 1e3)
        pexc = 1 - np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, np.maximum(pexc, 1e-6), color=col, lw=1.6, label=lab)
        ax.plot([np.quantile(L / 1e3, 0.995)], [0.005], "o", color=col, ms=5, zorder=4)
    ax.axhline(0.005, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(258, 0.0062, "1-in-200-year loss", ha="right", va="bottom", fontsize=7.3, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xlim(0, 260)
    ax.set_xlabel("Annual insured loss of 500 inverters (k€)")
    ax.set_ylabel("Probability of a larger loss")
    ax.legend(loc="upper right")
    ax.set_title("a  Annual loss distribution")
    ax = axs[0, 1]
    pr = CJ["pricing"]
    cp = PJ["capital_predictive"]
    steps = [("inverters independent", pr["capital_independent"]["scr"]),
             ("+ shared frailty and weather", pr["capital_no_regime_no_heat"]["scr"]),
             ("+ regional heat seasons", pr["capital_no_regime"]["scr"]),
             ("+ serial defects (batch)", pr["capital"]["scr"]),
             ("+ parameter uncertainty", cp["predictive"]["scr"])]
    prev = 0
    for i, (t, v) in enumerate(steps):
        col = MUTED if i == 0 else (ORANGE if i == 4 else BLUE)
        ax.barh(i, (v - prev) / 1e3, left=prev / 1e3, color=col, height=0.55)
        lab_ = f"{v/1e3:.1f}" if i == 0 else f"{v/1e3:.1f} ({(v - prev)/1e3:+.1f})".replace("-", "−")
        ax.text(max(v, prev) / 1e3 + 2, i, lab_, va="center", fontsize=7.3, color=INK2)
        prev = v
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([t for t, _ in steps])
    ax.set_ylim(len(steps) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 140)
    ax.set_xlabel("99.5% loss capital K = 1-in-200-year loss − mean (k€)")
    ax.set_title("b  Contributions to 99.5% loss capital")
    ax = axs[1, 0]
    cl = CJ["climate"]
    yrs = np.arange(1, 11)
    today = np.array(cl["today"]["loss_path"]) / 1e3
    ax.plot(yrs, today, color=INK2, lw=1.6, marker="o", ms=3, label="present climate (premium basis)")
    for lv, col, lab in (("2C", ORANGE, "2 °C level (+1 K)"), ("4C", "#b8322f", "4 °C level (+3 K)")):
        L_ = np.array(cl[lv]["loss_path"]) / 1e3
        ax.fill_between(yrs, today, L_, color=col, alpha=0.15, lw=0)
        ax.plot(yrs, L_, color=col, lw=1.6, marker="o", ms=3,
                label=f"{lab}: +{100*cl[lv]['shortfall_10yr_pct']:.0f}% over 10 yr")
    ax.set_xticks([1, 4, 7, 10])
    ax.set_ylim(0, 140)
    ax.set_xlabel("Policy year")
    ax.set_ylabel("Expected insured loss (k€ per year)")
    ax.legend(loc="upper left")
    ax.set_title("c  Expected loss against a present-climate premium")
    ax = axs[1, 1]
    lv_lab = [("today", "present"), ("2C", "2 °C level"), ("4C", "4 °C level")]
    xpos = np.arange(3)
    wdt = 0.34
    for j, (yr, col) in enumerate(((1, SEQ[1]), (10, SEQ[3]))):
        reg = np.array([cl[l][f"y{yr}_regional"]["scr"] / 1e3 for l, _ in lv_lab])
        div = np.array([cl[l][f"y{yr}_diversified"]["scr"] / 1e3 for l, _ in lv_lab])
        xx = xpos + (j - 0.5) * wdt
        ax.bar(xx, reg, width=wdt * 0.92, color=col, label=f"policy year {yr}, one heat region")
        ax.plot(xx, div, "D", color=INK, ms=3.8, zorder=4, label="same, five heat regions" if j == 1 else None)
    ax.set_xticks(xpos)
    ax.set_xticklabels([t for _, t in lv_lab])
    ax.set_xlabel("Warming level (stress test)")
    ax.set_ylabel("99.5% loss capital K (k€)")
    h_, l_ = ax.get_legend_handles_labels()
    o_ = [l_.index(x) for x in ("policy year 1, one heat region", "policy year 10, one heat region",
                                 "same, five heat regions")]
    ax.legend([h_[i] for i in o_], [l_[i] for i in o_], loc="upper left")
    ax.set_ylim(0, 230)
    ax.grid(axis="x", visible=False)
    ax.set_title("d  Loss capital by policy year and warming level")
    save(fig, "fig8_capital_climate")


# ======================================================================= Fig. 9 — decisions (single column)
def fig_decisions():
    fig, ax = plt.subplots(figsize=(W1, 2.45), layout="constrained")
    B = CA["cur_B"]
    ax.plot(B, CA["cur_dt"] / 1e3, color=BLUE, lw=1.8, label="ranked by twin")
    ax.plot(B, CA["cur_or"] / 1e3, color=INK2, lw=0.9, ls=(0, (3, 2)), label="perfect information")
    ax.plot(B, CA["cur_rnd"] / 1e3, color=ORANGE, lw=1.6, label="random choice")
    ax.axhline(0, color=INK2, lw=0.6)
    sv = CJ["service"]["summary"]
    ax.annotate(f"best: {sv['B_dt']} services,\n+€{sv['net_dt']/1e3:.1f}k per year", (sv["B_dt"], sv["net_dt"] / 1e3),
                xytext=(48, 3.3), fontsize=7.3, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(0, 200)
    ax.set_ylim(-8, 5.5)
    ax.set_xlabel("Inverters serviced per year (of 500)")
    ax.set_ylabel("Net value (k€ per year)")
    ax.legend(loc="upper right")
    save(fig, "fig9_decisions")


# ======================================================================= Fig. 10 — PSA (single column, inputs as rows)
def fig_psa():
    prcc = PJ["prcc"]
    outs = [("rank_rho", "ranking"), ("premium_p90_p10", "premium spread"), ("pure_mean", "premium level"),
            ("scr_over_mean", "capital ÷ mean"), ("mis_twin", "twin allocation error"),
            ("clim_short_2C", "+2 °C shortfall"), ("voi_per_unit", "value of service")]
    lab = {"r_jh": "junction rise $r_{jh}$", "b1": "cycle exponent $b_1$", "n_cm": "Coffin–Manson $n$",
           "Ea_s": "solder activation", "Ea_a": "non-cycling activation $E_a$",
           "w_bond": "bond-wire weight", "w_solder": "solder weight",
           "lam_bar": "base failure rate $\\bar\\lambda$", "rho_w": "wear-out share $\\rho_w$",
           "psi": "thermally driven share $\\psi$", "kappa": "Weibull shape $\\kappa$",
           "pd_scale": "repair cost", "dt_scale": "downtime", "price": "energy price", "svc_cost": "service cost",
           "svc_eff": "service effect", "r_esc": "fault escalation", "sigma_z": "shared frailty $\\sigma_z$",
           "p_E": "serial-defect probability", "k_E": "serial-defect size", "anom_share": "share of faulty units",
           "E_r": "heat sensitivity $E_r$", "D": "heat-season days", "dT_H0": "heat anomaly",
           "cloud_amp": "cloud seasonality", "sigma_win": "window-to-year error $\\sigma_w$"}
    ins = list(lab)
    M = np.array([[prcc[o][i] for i in ins] for o, _ in outs]).T          # inputs x outputs
    keep = np.abs(M).max(axis=1) >= 0.3
    M = M[keep]
    ins_k = [lab[i] for i, k in zip(ins, keep) if k]
    fig, ax = plt.subplots(figsize=(W1, 4.4), layout="constrained")
    cmap = mpl.colors.LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if abs(M[i, j]) >= 0.3:
                ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.4,
                        color="white" if abs(M[i, j]) > 0.7 else INK, gid="ondata")
    ax.set_xticks(range(len(outs)))
    ax.set_xticklabels([t for _, t in outs], rotation=90)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ins_k)))
    ax.set_yticklabels(ins_k)
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, location="bottom", fraction=0.04, pad=0.02, aspect=30)
    cb.set_label("Partial rank correlation\n(red: the input raises the result)")
    cb.outline.set_linewidth(0.4)
    save(fig, "fig10_psa")


# ======================================================================= Fig. 1 — underwriting blind spot
def fig_bathtub():
    """The authors' original concept figure, redrawn with wear-out curves from the calibrated virtual-age model."""
    import reliability as RL
    import config as C
    with mpl.rc_context({"font.family": "Liberation Serif", "font.size": 9, "axes.grid": False}):
        lc = CJ["lifecycle"]["A_quintile_means"]
        A_lo, A_hi = lc["0"], lc["4"]
        rp = {k: C.RELIAB[k][0] for k in ("lam_bar", "rho_w", "psi", "kappa")}
        lam_r, eta = RL.calibrate(rp["lam_bar"], rp["rho_w"], rp["kappa"], C.RELIAB["horizon"][0])
        k_, psi = rp["kappa"], rp["psi"]
        hw = lambda t: (k_ / eta) * (np.maximum(t, 1e-9) / eta) ** (k_ - 1)
        lam = lambda t, A: lam_r + (1 - psi) * hw(t) + psi * A * hw(A * t)
        t = np.linspace(0.0, 15, 600)
        ymax_ = lam(15.0, A_hi) * 1.12
        infant = (0.84 * ymax_ - lam_r) * np.exp(-t / 0.42)   # illustrative early-failure branch
        ref = lam(t, 1.0) + infant
        tt = t[t >= 0.4]
        hi, lo = lam(tt, A_hi), lam(tt, A_lo)
        NAVY, RED, BLU = "#1f2d4e", "#e63946", "#3a6ea5"
        fig, ax = plt.subplots(figsize=(5.6, 3.45))
        ax.axvspan(0, 5, color="#e3e3e3", lw=0, zorder=0, gid="ignore")
        ax.axvspan(5, 10, facecolor="#f3f3f3", hatch="////", edgecolor="#dcdcdc", lw=0, zorder=0, gid="ignore")
        refx = lam(tt, 1.0)
        ax.fill_between(tt, refx, hi, where=hi >= refx, color="#f8d4d8", lw=0, zorder=1,
                        label="Expected loss above the age-based rate")
        ax.fill_between(tt, lo, refx, color="#d6e2ee", lw=0, zorder=1, label="Expected loss below the age-based rate")
        ax.plot(t, ref, color=NAVY, lw=2.0, zorder=3, label="Reference age-based failure intensity")
        ax.plot(tt, hi, color=RED, lw=1.8, ls=(0, (4, 2)), zorder=3,
                label=f"Higher-stress unit (most-stressed quintile, $\\bar A$={A_hi:.2f})")
        ax.plot(tt, lo, color=BLU, lw=1.8, ls=(0, (4, 2)), zorder=3,
                label=f"Lower-stress unit (least-stressed quintile, $\\bar A$={A_lo:.2f})")
        ymax = hi[-1] * 1.12
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, 15)
        ax.text(2.5, ymax * 0.84, "standard warranty\n(illustrative)", ha="center", color="#6b6b6b", fontsize=8.5)
        ax.text(7.5, ymax * 0.84, "warranty extension\n(illustrative)", ha="center", color="#6b6b6b", fontsize=8.5)
        ax.text(7.5, ymax * 0.955, "range addressed by condition-aware rating",
                ha="center", style="italic", fontsize=8.8, color=INK)
        ax.text(1.55, lam_r + 0.055, "infant\nmortality", ha="center", color=NAVY, fontsize=9)
        ax.text(6.4, lam(6.4, 1.0) + 0.006, "useful life", ha="center", color=NAVY, fontsize=8.5)
        ax.text(11.6, lam(11.6, 1.0) + 0.012, "wear-out", ha="center", color=NAVY, fontsize=9, rotation=17)
        ax.text(7.6, lam(11.0, A_hi) + 0.012, "higher-stress units:\nexpected loss underestimated", ha="center",
                va="bottom", color=RED, fontsize=8.8)
        ax.text(12.0, lam(12.0, A_lo) - 0.03, "lower-stress units:\npotential cross-subsidisation", ha="center",
                color=BLU, fontsize=8.3)
        x0 = 14.35
        ax.annotate("", xy=(x0, lam(x0, A_hi)), xytext=(x0, lam(x0, A_lo)),
                    arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.9))
        ax.text(x0 - 0.42, 0.5 * (lam(x0, A_hi) + lam(x0, A_lo)) + 0.012, "unobserved stress\nheterogeneity",
                rotation=90, ha="center", va="center", fontsize=7, color="#333333")
        # study window
        ax.annotate("", xy=(3.5, ymax * 0.025), xytext=(13.5, ymax * 0.025),
                    arrowprops=dict(arrowstyle="|-|", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(6.2, ymax * 0.04, "this study: age 3.5 yr + 10-yr horizon", ha="center", fontsize=7, color=INK2)
        ax.set_xlabel("Operating time (years)")
        ax.set_ylabel("Failure intensity")
        ax.set_yticks([])
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(True)
        h, l = ax.get_legend_handles_labels()
        order = [2, 3, 4, 0, 1]
        ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                  fontsize=7.3, frameon=True, framealpha=1, edgecolor="#cccccc", handlelength=2.2, columnspacing=1.0)
        save(fig, "fig1_bathtub")



# ======================================================================= main-text figures of the insurance paper
def _annual_mech():
    """Mechanism acceleration factors of the 18 measured units over the reconstructed year (central parameters)."""
    import pipeline as PL
    st = PL.load_stress(OUT)
    pc = PL.central_params()
    Am = st.A(pc["mp"], pc["r"], ["base"])["base"]
    return st.SN, Am, Am @ pc["w"]


def fig_field():
    """Fig. 2: field SCADA -> twin -> condition factor (full width)."""
    d = scada.load()
    P = scada.panel(d, "P", time)
    Tv, pred, test = TA["Tv"], TA["pred_test"], TA["test"]
    fig = plt.figure(figsize=(W2, 3.55), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.32, 1.0], wspace=0.03)
    top, bot = left.subfigures(2, 1, height_ratios=[1.12, 1.0], hspace=0.03)
    # (a) held-out days of a typical unit
    u = "ES2230160606"
    k = SN.index(u)
    t0 = pd.Timestamp("2026-05-27 05:00")
    sel = (time >= t0) & (time < t0 + pd.Timedelta(days=3))
    ax0, ax1 = top.subplots(2, 1, sharex=True, height_ratios=[0.55, 1.5])
    ax0.fill_between(time[sel], 0, P[u].values[sel], color=BLUE, alpha=0.25, lw=0)
    ax0.plot(time[sel], P[u].values[sel], color=BLUE, lw=0.7)
    ax0.set_ylabel("kW")
    ax0.set_ylim(0, 230)
    ax0.set_yticks([0, 200])
    ax0.tick_params(labelbottom=False)
    ax0.set_title(f"a  AC power and cabinet temperature, held-out days (…{short(u)})")
    ax1.plot(time[sel], Tv[sel, k], color=INK2, lw=0.9, label="measured")
    ax1.plot(time[sel], np.where(test[sel, k], pred[sel, k], np.nan), color=ORANGE, lw=1.2, label="twin")
    ax1.set_ylabel("°C")
    ax1.set_ylim(22, 68)
    ax1.set_yticks([30, 40, 50, 60])
    ax1.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    ax1.xaxis.set_major_locator(mpl.dates.DayLocator())
    ax1.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    # (b) RMSE summary: twin vs the same model without its load term
    ax = bot.subplots()
    ho = TJ["holdout"]
    CK = json.loads((OUT / "checks.json").read_text())
    rows = [("hold-out, all 18 units", ho["rmse"], ho["naive_rmse"]),
            ("hold-out, drifting unit excluded", ho["rmse_excl_worst"], ho["naive_rmse_excl_worst"])]
    rows += [(f"rolling origin, day {r['origin_day']}", r["rmse_excl_flagged"], r["naive_excl_flagged"])
             for r in CK["rolling_origin"]]
    for i, (t, a, b) in enumerate(rows):
        ax.plot([a, b], [i, i], color=CTX, lw=1.6, zorder=1)
        ax.plot(b, i, "o", color=MUTED, ms=5, mec="white", mew=0.5, zorder=2, label="no load term" if i == 0 else None)
        ax.plot(a, i, "o", color=BLUE, ms=6, mec="white", mew=0.5, zorder=3, label="twin" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(1.0, 2.5)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("RMSE on days not used for fitting (K)")
    ax.legend(loc="center right", ncol=1)
    ax.set_title("b  Prediction error")
    # (c) condition factor by mechanism, reconstructed year
    sn_, Am, Ac = _annual_mech()
    assert list(sn_) == SN
    Aw = np.array([MJ["A"]["base"][s]["comb"] for s in SN])
    ci = np.array([MJ["A_base_ci"][s] for s in SN]) * (Ac / Aw)[:, None]
    ax = right.subplots()
    order = np.argsort(Ac)
    y = np.arange(len(SN))
    ax.hlines(y, ci[order, 0], ci[order, 1], color=BLUE, lw=2.6, alpha=0.3)
    for m, col, mk, lab in ((0, ORANGE, "v", "bond wire"), (1, AQUA, "^", "solder"), (2, VIOLET, "s", "non-cycling")):
        ax.scatter(Am[order, m], y, s=13, marker=mk, color=col, edgecolor="none", label=lab, zorder=3)
    ax.scatter(Ac[order], y, s=30, color=BLUE, edgecolor="white", linewidth=0.6, zorder=4,
               label="condition factor $A_k$ (bar: 90% CI)")
    ax.axvline(1, color=MUTED, lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.14, 5.2)
    ax.set_xticks([0.2, 0.5, 1, 2, 4])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_yticks(y)
    lab_ = []
    for i in order:
        s = short(SN[i])
        lab_.append(s + (" (drift, failed)" if SN[i] == ANOM else (" (night Q)" if SN[i] == QUNIT else "")))
    ax.set_yticklabels(lab_, fontsize=7)
    ax.set_ylim(-0.7, len(SN) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Damage rate relative to the median unit")
    ax.set_ylabel("Inverter (last 4 digits of serial)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2, markerscale=1.2, columnspacing=0.8,
              handletextpad=0.3)
    ax.set_title("c  Condition factor of the 18 inverters")
    save(fig, "fig2_field")


def fig_condition():
    """Fig. 4: condition factor of the 18 measured inverters by mechanism (single column)."""
    sn_, Am, Ac = _annual_mech()
    assert list(sn_) == SN
    Aw = np.array([MJ["A"]["base"][s]["comb"] for s in SN])
    ci = np.array([MJ["A_base_ci"][s] for s in SN]) * (Ac / Aw)[:, None]
    fig, ax = plt.subplots(figsize=(W1, 3.75), layout="constrained")
    order = np.argsort(Ac)
    y = np.arange(len(SN))
    ax.hlines(y, ci[order, 0], ci[order, 1], color=BLUE, lw=2.8, alpha=0.3)
    for m, col, mk, lab in ((0, ORANGE, "v", "bond wire"), (1, AQUA, "^", "solder"), (2, VIOLET, "s", "non-cycling wear")):
        ax.scatter(Am[order, m], y, s=15, marker=mk, color=col, edgecolor="none", label=lab, zorder=3)
    ax.scatter(Ac[order], y, s=34, color=BLUE, edgecolor="white", linewidth=0.6, zorder=4,
               label="condition factor $A_k$ (bar: 90% CI)")
    ax.axvline(1, color=MUTED, lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.14, 5.2)
    ax.set_xticks([0.2, 0.5, 1, 2, 4])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_yticks(y)
    lab_ = []
    for i in order:
        s = short(SN[i])
        lab_.append(s + (" (drift, failed)" if SN[i] == ANOM else (" (night Q)" if SN[i] == QUNIT else "")))
    ax.set_yticklabels(lab_, fontsize=7.2)
    ax.set_ylim(-0.7, len(SN) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Damage rate relative to the median inverter")
    ax.set_ylabel("Inverter (last 4 digits of serial)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=2, markerscale=1.2, columnspacing=0.8,
              handletextpad=0.3)
    save(fig, "fig4_condition")


def fig_insurance():
    """Fig. 3: pooled vs DT unit rates and allocation error of the four schemes (full width)."""
    fig = plt.figure(figsize=(W2, 2.75), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.0, 1.08])
    pi = CA["pi"]
    r = pi / pi.mean()
    o = np.argsort(r)
    x = np.arange(1, len(r) + 1) / len(r) * 100
    ty = CA["T_yield"] / CA["T_yield"].mean()
    ax.fill_between(x, r[o], 1, where=r[o] < 1, color=ORANGE, alpha=0.18, lw=0, label="class rate above unit risk")
    ax.fill_between(x, r[o], 1, where=r[o] >= 1, color=BLUE, alpha=0.14, lw=0, label="class rate below unit risk")
    ax.scatter(x, ty[o], s=3, color=AQUA, alpha=0.55, edgecolor="none", zorder=2, label="GLM energy rate")
    ax.plot(x, r[o], color=BLUE, lw=1.8, zorder=3, label="DT-based rate")
    ax.plot([0, 100], [1, 1], color=ORANGE, lw=1.4, zorder=3, label="class rate")
    p10, p90 = np.quantile(r, [0.1, 0.9])
    ax.set_xlabel("Units ranked by DT-based rate (%)")
    ax.set_ylabel("Rate relative to class (–)")
    ax.set_ylim(0, 3.0)
    ax.set_xlim(0, 100)
    h, l = ax.get_legend_handles_labels()
    ordr = [l.index(s) for s in ("DT-based rate", "GLM energy rate", "class rate", "class rate above unit risk",
                                  "class rate below unit risk")]
    ax.legend([h[i] for i in ordr], [l[i] for i in ordr], loc="upper left", markerscale=3)
    ax.set_title("a  Unit rates in the 500-unit portfolio")
    cm = CJ["comparators"]
    PA = np.load(OUT / "psa_arrays.npz")
    BX = json.loads((OUT / "dynamic.json").read_text())["benchmarks_extra"]["central"]
    rows = [("class rate on sum insured", cm["age"]["misalloc"], PA["mis_age"], ORANGE),
            ("experience rating (5 yr claims)", cm["experience5"]["misalloc"], PA["mis_exp5"], VIOLET),
            ("GLM, energy", cm["yield_"]["misalloc"], PA["mis_yield"], AQUA),
            ("GLM, flexible energy", BX["yield_cubic"], PA["mis_yield3"], AQUA),
            ("GLM, energy + temperature", BX["production_temperature"], PA["mis_prodtemp"], MUTED),
            ("DT-based (proposed)", cm["twin"]["misalloc"], PA["mis_twin"], BLUE)]
    for i, (t, c0, arr, col) in enumerate(rows):
        lo, med, hi = np.quantile(arr, [0.05, 0.5, 0.95]) * 100
        ax2.hlines(i, lo, hi, color=col, lw=2.8, alpha=0.4)
        ax2.plot(med, i, "o", color=col, ms=6.5, mec="white", mew=0.6, zorder=3)
        ax2.plot(c0 * 100, i, "D", color=INK, ms=3.8, zorder=4)
        ax2.text(hi + 0.7, i, f"{med:.1f}%", va="center", fontsize=7.5, color=INK)
    hk = [mpl.lines.Line2D([], [], color=INK, marker="D", ls="none", ms=3.8),
          mpl.lines.Line2D([], [], color=MUTED, marker="o", ms=5.5, mec="white", lw=2.6, alpha=0.8)]
    ax2.legend(hk, ["central model", "median and 90% range, 2,000 scenarios"], loc="upper center",
               bbox_to_anchor=(0.32, -0.25), ncol=2, columnspacing=1.0)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r_[0] for r_ in rows])
    ax2.set_ylim(len(rows) - 0.4, -0.6)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(0, 34)
    ax2.set_xlabel("Allocation error $E_{\\mathrm{alloc}}$ (% of total premium)")
    ax2.set_title("b  Allocation error: DT vs benchmark tariffs")
    save(fig, "fig5_insurance")


def fig_dynamic():
    """Fig. 6: response to changing risk, reactive power and heat wave (full width)."""
    DJ = json.loads((OUT / "dynamic.json").read_text())
    DA = np.load(OUT / "dynamic_arrays.npz")
    fig = plt.figure(figsize=(W2, 2.75), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.12, 1.0])
    rows = [("pf95", "power factor 0.95\nby day"), ("pf90", "power factor 0.90\nby day"),
            ("qnight", "85 kvar\nat night")]
    rng_ = np.random.default_rng(3)
    for i, (s, t) in enumerate(rows):
        v = DA[f"rp_dt_{s}"] * 100
        ax.scatter(v, i - 0.08 + rng_.uniform(-0.17, 0.17, len(v)), s=3, color=BLUE, alpha=0.28, edgecolor="none",
                   zorder=2, label="DT-based, one unit" if i == 0 else None)
        lo, med, hi = np.quantile(v, [0.1, 0.5, 0.9])
        ax.hlines(i - 0.08, lo, hi, color=INK, lw=1.4, zorder=3, label="DT-based, P10–P90" if i == 0 else None)
        ax.plot(med, i - 0.08, "o", color=BLUE, ms=6, mec=INK, mew=0.8, zorder=4,
                label="DT-based, median" if i == 0 else None)
        yv = np.median(DA[f"rp_yield_{s}"]) * 100
        ax.plot(yv, i + 0.22, "D", color=AQUA, ms=4.5, mec="white", mew=0.5, zorder=4,
                label="GLM energy" if i == 0 else None)
        ax.plot(0, i + 0.38, "s", color=ORANGE, ms=4.2, mec="white", mew=0.5, zorder=5,
                label="class rate and experience" if i == 0 else None)
        rows[i] = (s, t + f"\nDT median +{med:.1f}%")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([t for _, t in rows])
    ax.set_ylim(len(rows) - 0.4, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-2, 40)
    ax.set_xlabel("Change of the unit's expected insured loss at renewal (%)")
    ax.legend(loc="lower right", markerscale=1.0)
    ax.set_title("a  One insured unit changes its reactive-power mode")
    hw = DJ["heat_wave"]
    xT = np.array(hw["dT"])
    for key, col, lw, lab in (("during", BLUE, 1.9, "DT: intensity during the wave"),
                              ("inyear", SEQ[4], 1.6, "DT: policy-year loss"),
                              ("renewal", SEQ[1], 1.6, "DT: renewal-year loss")):
        q = np.array(hw[f"{key}_p10_p50_p90"]) * 100
        ax2.fill_between(xT, q[:, 0], q[:, 2], color=col, alpha=0.25, lw=0)
        ax2.plot(xT, q[:, 1], color=col, lw=lw, marker="o", ms=3, label=lab)
    ax2.plot(xT, np.zeros_like(xT), color=ORANGE, lw=1.4, ls=(0, (4, 2)), label="class rate and experience rating")
    ax2.axvline(4, color=MUTED, lw=0.8, ls=(0, (3, 2)), gid="ignore")
    ax2.text(4.12, -2.2, "assumed 1-in-10-year\nheat season", ha="left", va="top", fontsize=7.0, color=INK2)
    ax2.set_xlim(0, 8.2)
    ax2.set_ylim(-8, 46)
    ax2.set_xlabel("Heat-wave anomaly over 42 days (K)")
    ax2.set_ylabel("Change (%)")
    ax2.legend(loc="upper left")
    ax2.set_title("b  Regional heat wave")
    save(fig, "fig6_dynamic")


def fig_credibility():
    """Fig. 5: allocation error against the credibility weight alpha (single column)."""
    DJ = json.loads((OUT / "dynamic.json").read_text())
    c = DJ["credibility"]
    a = np.array(c["alpha"])
    fig, ax = plt.subplots(figsize=(W1, 2.55), layout="constrained")
    procs = [("reference", "reference (thermal model)", BLUE), ("age_only", "age only", ORANGE),
             ("energy_throughput", "energy throughput", AQUA), ("mixed_thermal_fan", "mixed thermal/fan", VIOLET)]
    for k, lab, col in procs:
        e = np.array(c["error"][k]) * 100
        ax.plot(a, e, color=col, lw=1.6, label=lab)
        i = int(np.argmin(e))
        ax.plot(a[i], e[i], "o", color=col, ms=5.5, mec="white", mew=0.6, zorder=4)
    # maximum regret over all eight processes (regret = error minus the process's own best error)
    reg = np.max([np.array(v) - min(v) for v in c["error"].values()], axis=0) * 100
    ax.plot(a, reg, color=INK, lw=1.9, ls=(0, (5, 1.5)), label="maximum regret, all eight processes", zorder=5)
    am = c["minimax_regret_alpha"]
    ax.axvline(am, color=INK2, lw=0.9, ls=(0, (3, 2)))
    label_box(ax, am + 0.02, 12.4, f"minimax-regret\nweight α = {am:.2f}", ha="left", va="top", fontsize=7.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 13)
    ax.set_xlabel("Credibility weight α on the DT relativity")
    ax.set_ylabel("Allocation error or regret (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, columnspacing=1.0)
    save(fig, "fig7_credibility")


def fig_stress_app():
    """Appendix B figure: cycle spectra, drivers of A and operating-mode multipliers of the measured units."""
    with open(OUT / "mission_profiles.pkl", "rb") as f:
        S = pickle.load(f)
    Ac = np.array([MJ["A"]["base"][s]["comb"] for s in SN])
    fig = plt.figure(figsize=(W2, 2.55), layout="constrained")
    axs = fig.subplots(1, 3, width_ratios=[1, 1, 1.05])
    ax = axs[0]
    lo, hi = SN[int(np.argmin(Ac))], SN[int(np.argmax(np.where(np.array(SN) == ANOM, -1, Ac)))]
    med = SN[int(np.argsort(Ac)[len(Ac) // 2])]
    for s, col, lab in ((hi, ORANGE, "most stressed"), (med, INK2, "median"), (lo, AQUA, "least stressed")):
        c = S["cyc"][(s, "base", 5.0)]
        vd = S["valid"][SN.index(s)].sum()
        x = np.sort(c["dT"].astype(float))[::-1]
        n = np.cumsum(c["n"].astype(float)[np.argsort(c["dT"])[::-1]]) / vd
        ax.step(x, n, where="post", color=col, lw=1.5, label=f"{lab} (…{short(s)})")
    ax.set_yscale("log")
    ax.set_xlabel("Junction swing of a cycle (K)")
    ax.set_ylabel("Cycles per day at least this large")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 75)
    ax.set_ylim(1e-2, 300)
    ax.set_title("a  Rainflow spectra")
    ax = axs[1]
    feat = pd.DataFrame(MON["features"]).set_index("SN")
    e = feat.loc[SN, "E_day_kWh"].values
    th = feat.loc[SN, "theta"].values
    sc = ax.scatter(e, Ac, c=th, cmap=mpl.colors.LinearSegmentedColormap.from_list("d", [DIV_NEG, DIV_MID, DIV_POS]),
                    vmin=-3, vmax=3, s=36, edgecolor=INK2, linewidth=0.4, zorder=3)
    ka, kq = SN.index(ANOM), SN.index(QUNIT)
    ax.text(e[ka] - 25, Ac[ka], "drift", ha="right", va="center", fontsize=7.3, color=INK2)
    ax.text(e[kq], Ac[kq] + 0.14, "night Q", ha="center", va="bottom", fontsize=7.3, color=INK2)
    cb = fig.colorbar(sc, ax=ax, pad=0.01, aspect=22)
    cb.set_label("Cabinet offset $\\theta_k$ (K)")
    cb.outline.set_linewidth(0.4)
    ax.set_xlabel("Median daily energy (kWh)")
    ax.set_ylabel("Condition factor $A_k$")
    ax.set_xlim(480, 1080)
    ax.set_ylim(0.3, 2.6)
    ax.set_title("b  Condition factor and load")
    ax = axs[2]
    sc_ = CJ["measured"]["scenario_A"]
    base = np.array(sc_["base"])
    lab = [("pf95", "PF 0.95 by day"), ("pf90", "PF 0.90 by day"), ("qnight", "85 kvar at night"),
           ("amb2", "ambient +2 K")]
    rng_ = np.random.default_rng(1)
    for i, (k, t) in enumerate(lab):
        r = np.array(sc_[k]) / base
        keep = np.array([x != QUNIT for x in SN]) if k == "qnight" else np.ones(len(SN), bool)
        ax.scatter(r[keep], i + rng_.uniform(-0.17, 0.17, keep.sum()), s=11, color=BLUE, alpha=0.8,
                   edgecolor="none", zorder=3, label="one inverter" if i == 0 else None)
        m = np.median(r[keep])
        ax.vlines(m, i - 0.32, i + 0.32, color=INK, lw=1.6, zorder=4, label="median" if i == 0 else None)
        ax.text(max(r[keep].max(), 1.03) + 0.04, i, f"×{m:.2f}", va="center", fontsize=7.3, color=INK2)
    ax.axvline(1, color=MUTED, lw=0.9)
    ax.set_yticks(range(len(lab)))
    ax.set_yticklabels([t for _, t in lab])
    ax.set_ylim(len(lab) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.8, 2.15)
    ax.set_xlabel("$A_k$ relative to measured operation")
    ax.legend(loc="lower right")
    ax.set_title("c  Operating mode")
    save(fig, "figB1_stress")


def fig_psa_app():
    """Appendix E figure: PRCC of the insurance results (single column)."""
    prcc = PJ["prcc"]
    outs = [("rank_rho", "ranking"), ("premium_p90_p10", "premium spread"), ("pure_mean", "premium level"),
            ("mis_twin", "DT allocation error"), ("mis_yield", "GLM-energy allocation error")]
    lab = {"r_jh": "junction rise $r_{jh}$", "b1": "cycle exponent $b_1$", "n_cm": "Coffin–Manson $n$",
           "Ea_s": "solder activation", "Ea_a": "non-cycling activation $E_a$",
           "w_bond": "bond-wire weight", "w_solder": "solder weight",
           "lam_bar": "base failure rate $\\bar\\lambda$", "rho_w": "wear-out share $\\rho_w$",
           "psi": "thermally driven share $\\psi$", "kappa": "Weibull shape $\\kappa$",
           "pd_scale": "repair cost", "dt_scale": "downtime", "price": "energy price",
           "sigma_z": "shared frailty $\\sigma_z$", "p_E": "serial-defect probability", "k_E": "serial-defect size",
           "anom_share": "share of faulty units", "E_r": "heat sensitivity $E_r$", "D": "heat-season days",
           "dT_H0": "heat anomaly", "cloud_amp": "cloud seasonality", "sigma_win": "window-to-year error $\\sigma_w$"}
    ins = list(lab)
    M = np.array([[prcc[o][i] for i in ins] for o, _ in outs]).T
    keep = np.abs(M).max(axis=1) >= 0.3
    M = M[keep]
    ins_k = [lab[i] for i, k in zip(ins, keep) if k]
    fig, ax = plt.subplots(figsize=(W1, 3.45), layout="constrained")
    cmap = mpl.colors.LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if abs(M[i, j]) >= 0.3:
                ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.6,
                        color="white" if abs(M[i, j]) > 0.7 else INK, gid="ondata")
    ax.set_xticks(range(len(outs)))
    ax.set_xticklabels([t for _, t in outs], rotation=90)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ins_k)))
    ax.set_yticklabels(ins_k)
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, location="bottom", fraction=0.05, pad=0.02, aspect=30)
    cb.set_label("Partial rank correlation\n(red: the input raises the result)")
    cb.outline.set_linewidth(0.4)
    save(fig, "figE1_psa")


def fig_learning():
    """Fig. 8: allocation error when tariffs learn from simulated claims (full width, 2 x 2)."""
    LJ = json.loads((OUT / "learning.json").read_text())
    Y = np.array(LJ["years"], float)
    cpy = LJ["claims_per_year_reference"]
    fig = plt.figure(figsize=(W2, 4.95), layout="constrained")
    axs = fig.subplots(2, 2).ravel()
    series = [("class", "class rate", ORANGE, (0, (4, 2)), 1.3, None),
              ("experience", "experience rating", ORANGE, "-", 1.3, "s"),
              ("glm_energy", "GLM energy, fitted to claims", AQUA, "-", 1.5, "D"),
              ("glm_hybrid", "hybrid GLM (log $A$, $\\theta$, $\\beta$, log $E$), fitted to claims", VIOLET, "-", 1.5, "^"),
              ("dt_full", "DT, fixed $\\alpha=1$", BLUE, (0, (4, 2)), 1.3, None),
              ("dt_mmr", f"DT, fixed $\\alpha=\\alpha^\\dagger={LJ['alpha_mmr']:.2f}$", BLUE, (0, (1, 1.5)), 1.5, None),
              ("dt_bayes", "DT, Bayesian $\\gamma$ update from claims", BLUE, "-", 2.1, "o")]
    panels = [("reference", "a  Reference process (the DT's own mechanism)"),
              ("age_only", "b  Age only (no condition effect)"),
              ("fan_TRH", "c  Fan temperature–humidity law")]
    for ax, (proc, title) in zip(axs[:3], panels):
        E = LJ["processes"][proc]["mean"]
        for key, lab, col, ls, lw, mk in series:
            ax.plot(Y, 100 * np.array(E[key]), color=col, ls=ls, lw=lw, marker=mk, ms=3.6 if mk else 0,
                    mec="white", mew=0.5, label=lab, zorder=4 if key == "dt_bayes" else 3)
        ax.set_xscale("log")
        ax.set_xticks(Y)
        ax.set_xticklabels([f"{int(y)}" for y in Y])
        ax.minorticks_off()
        ax.set_xlim(0.9, 22)
        ax.set_ylim(0, 24)
        ax.set_xlabel("Years of portfolio claims")
        ax.set_ylabel("Allocation error (%)")
        ax.set_title(title)
        top = ax.secondary_xaxis("top", functions=(lambda y: y * cpy, lambda c: c / cpy))
        top.set_xticks(Y * cpy)
        top.set_xticklabels([f"{c:.0f}" for c in Y * cpy], fontsize=6.8)
        top.set_xlabel("expected claims", fontsize=7.0, color=INK2)
        top.minorticks_off()
    # (d) maximum regret over the eight processes against the best scheme in each process
    ax = axs[3]
    R = LJ["regret"]
    for key, lab, col, ls, lw, mk in series:
        v = [100 * R[str(int(y))]["max_regret"][key] for y in Y]
        ax.plot(Y, v, color=col, ls=ls, lw=lw, marker=mk, ms=3.6 if mk else 0, mec="white", mew=0.5,
                zorder=4 if key == "dt_bayes" else 3)
    ax.set_xscale("log")
    ax.set_xticks(Y)
    ax.set_xticklabels([f"{int(y)}" for y in Y])
    ax.minorticks_off()
    ax.set_xlim(0.9, 22)
    ax.set_ylim(0, 24)
    ax.set_xlabel("Years of portfolio claims")
    ax.set_ylabel("Maximum regret (%)")
    ax.set_title("d  Maximum regret over all eight processes")
    top = ax.secondary_xaxis("top", functions=(lambda y: y * cpy, lambda c: c / cpy))
    top.set_xticks(Y * cpy)
    top.set_xticklabels([f"{c:.0f}" for c in Y * cpy], fontsize=6.8)
    top.set_xlabel("expected claims (reference process)", fontsize=7.0, color=INK2)
    top.minorticks_off()
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7.0, columnspacing=1.2, handlelength=2.2)
    save(fig, "fig8_learning")


def fig_index():
    """Fig. 9: use cases of the twin in the two policies by plant design (full width, 1 x 2). (a) Weather-index
    cover: output lost to heat derating on the worst plant day, by design and heat level: actual loss (bars),
    DT-informed plant model (diamonds), conventional plant model with one nominal inverter response (crosses), and the
    largest daily loss observed in Iberian heat waves (line). (b) Indemnity cover: change in the expected breakdown loss
    by design (median, P10-P90)."""
    PJ_ = json.loads((OUT / "plant_model.json").read_text())
    D = ["improved_ventilation", "as_built", "poor_ventilation", "hot_placement", "both_defects"]
    lab = ["improved\nventilation", "as built", "poor\nventilation", "hot\nplacement", "both\ndefects"]
    fig = plt.figure(figsize=(W2, 3.15), layout="constrained")
    ax, bx = fig.subplots(1, 2, width_ratios=[1.4, 1.0])
    xs = np.arange(len(D))
    wb = 0.25
    clim = [("heat_wave", SEQ[1], "+4 K heat wave"), ("severe_heat", SEQ[3], "+8 K severe heat"),
            ("extreme_heat", SEQ[4], "+12 K extreme heat")]
    for j_, (cn, col, name) in enumerate(clim):
        off = (j_ - 1) * (wb + 0.02)
        act = np.array([100 * PJ_["matrix"][dn][cn]["events_actual"]["worst_plant_day"] for dn in D])
        dtm = np.array([100 * PJ_["matrix"][dn][cn]["events_dt"]["worst_plant_day"] for dn in D])
        cvm = np.array([100 * PJ_["matrix"][dn][cn]["events_conventional"]["worst_plant_day"] for dn in D])
        ax.bar(xs + off, act, width=wb, color=col, label=name, zorder=2)
        ax.plot(xs + off, dtm, ls="none", marker="D", ms=3.6, mfc=INK, mec="white", mew=0.5, zorder=4,
                label="DT-informed plant model" if j_ == 0 else None)
        ax.plot(xs + off, cvm, ls="none", marker="x", ms=4.0, mew=1.1, color=ORANGE, zorder=4,
                label="conventional plant model" if j_ == 0 else None)
        if cn == "extreme_heat":
            for xx, v in zip(xs + off, act):
                ax.text(xx, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.axhline(17.6, color=MUTED, lw=0.9, ls=(0, (4, 2)), gid="ignore")
    ax.text(-0.45, 17.95, "largest observed daily loss, Iberian heat waves (modules and inverters)", fontsize=6.6,
            color=INK2, ha="left", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels(lab, fontsize=7.0)
    ax.set_xlim(-0.5, len(D) - 0.5)
    ax.set_ylim(0, 20.5)
    ax.set_ylabel("Output lost to derating, worst day (%)")
    ax.set_title("a  Weather-index cover: heat-derating shortfall")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=6.7, handlelength=1.5, ncol=1)
    # (b) indemnity counterpart
    ind = PJ_["indemnity"]
    Db = ["improved_ventilation", "poor_ventilation", "hot_placement", "both_defects"]
    lb = ["improved\nventilation", "poor\nventilation", "hot\nplacement", "both\ndefects"]
    q = np.array([[100 * v for v in ind[dn]["premium_change_p10_p50_p90"]] for dn in Db])
    xb = np.arange(len(Db))
    bx.bar(xb, q[:, 1], width=0.55, color=BLUE, zorder=2)
    bx.errorbar(xb, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="none", ecolor=INK2, elinewidth=0.9,
                capsize=2.5, zorder=3)
    bx.axhline(0, color=INK2, lw=0.7)
    for xx, v in zip(xb, q[:, 1]):
        bx.text(xx + 0.31, v, f"{v:+.0f}%".replace("-", "\u2212"), ha="left", va="center", fontsize=6.8, color=INK)
    bx.set_xticks(xb)
    bx.set_xticklabels(lb, fontsize=7.0)
    bx.set_xlim(-0.5, len(Db) - 0.2)
    bx.set_ylim(-15, 110)
    bx.set_ylabel("Change in expected breakdown loss (%)")
    bx.set_title("b  Indemnity cover: breakdown premium")
    save(fig, "fig9_index")

if __name__ == "__main__":
    which = sys.argv[1:] or ["bathtub", "twin", "condition", "insurance", "dynamic", "credibility", "learning", "index",
                             "monitor", "stress_app", "seasons", "psa_app"]
    for w in which:
        globals()[f"fig_{w}"]()
    bad = {k: len(v) for k, v in ISSUES.items() if v}
    print("figures with layout issues:", bad if bad else "none")
