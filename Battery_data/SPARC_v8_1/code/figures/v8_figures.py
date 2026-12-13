"""Figures of the v8 manuscript, in the house style of the original SPARC figures (sparc_style.py).

Run from code/:  PYTHONPATH=. python3 figures/v7_figures.py
Reads results_v8/*.json and data/derived/; writes manuscript/figures/v8_*.pdf
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparc_style import *  # noqa: E402,F401,F403
import sparc_style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "code" / "results_v8"
DER = ROOT / "data" / "derived"
M = json.loads((RES / "main.json").read_text())
B = json.loads((RES / "robustness.json").read_text())
LAWS = ("load", "thermal", "cycling")
NAME = {"FCR": "FCR", "Arbitrage": "Trading", "Combined": "Combined"}
LAW_LS = {"load": "-", "thermal": (0, (4, 1.6)), "cycling": (0, (1, 1.3))}


def save_pdf(fig, name):
    fig.savefig(os.path.join(S.OUT, name + ".pdf"))
    fig.savefig(os.path.join("/tmp", name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def gap(sec, x):
    return 100.0 * (sec - x) / sec


# ============================================================================= inputs
def fig_inputs():
    """(a) State of charge over three July days per duty; (b) one hour of combined duty at one second."""
    import pandas as pd
    from sparc.params import Params
    from sparc import inputs as inp
    p = Params()
    disp = inp.real_dispatch(p)
    d15 = pd.read_csv(DER / "dispatch15.csv")
    lib = np.load(DER / "fcr_residual_lib.npy")
    efc = {d: M["wear"]["load"][d]["efc_day"] for d in DUTIES}
    fig, axs, W, H = stack(2, legend_rows=1, shared_x=False, gap_unshared=0.46, ph=0.95)
    ax = axs[0]
    h0 = 24 * 189                                   # 8 to 10 July 2024
    hours = np.arange(72 * 4) / 4.0
    for n in DUTIES:
        soc = disp[n][1][h0:h0 + 72].ravel()
        ax.plot(hours, soc, color=STY[n][0], lw=1.1, zorder=4 if n == "FCR" else 3)
    ax.set_xlim(0, 72)
    ax.set_xticks(np.arange(0, 73, 12))
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(6))
    ax.set_ylim(0, 1)
    ax.set_xlabel("Hour (three days in July 2024)")
    ax.set_ylabel("State of charge")
    letter(fig, ax, "a", H)
    labs = [f"FCR, {efc['FCR']:.2f} cycles/day", f"Trading, {efc['Arbitrage']:.2f}", f"Combined, {efc['Combined']:.2f}"]
    legend_top(fig, [h_line(STY[n][0], lw=1.2, label=lab) for n, lab in zip(DUTIES, labs)], H, 3,
               handlelength=1.2, columnspacing=0.6, fontsize=8, x=0.5)
    # (b) one hour, combined duty: quarter-hour dispatch and one-second FCR detail
    ax = axs[1]
    q0 = 96 * 190 + 4 * 20                          # 9 July 2024, 20:00
    q = d15["Combined"].to_numpy()[q0:q0 + 4]
    rng = np.random.default_rng(7)
    rows = lib[rng.integers(0, lib.shape[0], 4)]
    sec = np.concatenate([q[k] + 0.5 * rows[k] for k in range(4)])
    ts = np.arange(3600) / 60.0
    ax.plot(ts, sec, color=VERM, lw=0.6, zorder=3)
    ax.step(np.arange(5) * 15.0, np.append(q, q[-1]), where="post", color=K, lw=1.2, zorder=4)
    ax.set_xlim(0, 60)
    ax.set_xticks(np.arange(0, 61, 15))
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    ax.set_ylim(-0.7, 0.3)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2])
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.1))
    ax.set_xlabel("Minute (20:00 to 21:00), combined duty")
    ax.set_ylabel("Power (p.u.)")
    ax.text(45.0, 0.205, "quarter-hour dispatch", fontsize=7.5, ha="center", va="center")
    ax.text(1.0, -0.615, "one-second power", fontsize=7.5, color=VERM, ha="left", va="center")
    letter(fig, ax, "b", H)
    save_pdf(fig, "v8_inputs")


# ============================================================================= wear
def whisker(ax, x, lo, hi, c=K, lw=0.8, cap=0.10, z=2):
    """Range over the damage laws: a vertical line with short caps, as in the original duty-gap figure."""
    ax.plot([x, x], [lo, hi], color=c, lw=lw, zorder=z, solid_capstyle="butt")
    for y in (lo, hi):
        ax.plot([x - cap, x + cap], [y, y], color=c, lw=lw, zorder=z, solid_capstyle="butt")


def unit_ticks(ax, top=1.0):
    """Index axis from 0 to top with three-character tick labels, so that neighbouring panels keep their gap."""
    ax.set_ylim(0, top)
    ax.set_yticks(np.round(np.arange(0, top + 1e-9, 0.2), 1))
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.1))


def fig_wear():
    """(a) Capacity, (b) battery index with the fleet mean, (c) converter index under the load law,
    (d) converter index at age 8 under the three damage laws."""
    Wr = M["wear"]
    age = np.arange(17) * 0.5
    fig, axs, W, H = row(4)
    for n in DUTIES:
        c, m = STY[n]
        line(axs[0], age, 100 * np.asarray(Wr["load"][n]["capacity"]), c, m, every=(0, 4))
        line(axs[1], age, Wr["load"][n]["H_bat"], c, m, every=(0, 4))
        line(axs[2], age, Wr["load"][n]["H_pcs"], c, m, every=(0, 4))
    axs[1].plot(age, M["Href"]["load"]["H_bat"], color=AGE_C, ls="--", lw=1.2, zorder=4)
    axs[0].set_ylim(84, 100)
    axs[0].set_yticks([85, 90, 95, 100])
    axs[0].yaxis.set_minor_locator(mpl.ticker.MultipleLocator(2.5))
    axs[0].set_ylabel("Capacity (%)")
    unit_ticks(axs[1], 0.8)
    axs[1].set_ylabel(r"Battery index $H_{\mathrm{bat}}$")
    unit_ticks(axs[2])
    axs[2].set_ylabel(r"Converter index $H_{\mathrm{pcs}}$")
    for ax, k in zip(axs[:3], "abc"):
        years(ax, xmax=8.4)
        ax.set_xlabel("Age (years)")
        letter(fig, ax, k, H)
    axs[1].annotate("fleet mean", xy=(5.0, np.interp(5.0, age, M["Href"]["load"]["H_bat"])), xytext=(2.6, 0.66),
                    fontsize=7.5, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=K, shrinkA=0.5, shrinkB=1.0))
    axs[2].text(0.35, 0.92, "load law", fontsize=7.5, color=NOTE_C, ha="left", va="center", style="italic")
    # (d) age 8 under the three laws
    ax = axs[3]
    xg = {"load": 0.0, "thermal": 1.0, "cycling": 2.0}
    bw = 0.25
    for law, x0 in xg.items():
        for j, n in enumerate(DUTIES):
            v = Wr[law][n]["H_pcs"][16]
            ax.bar(x0 + (j - 1) * bw, v, width=bw * 0.92, color=STY[n][0], edgecolor=EDGE, lw=0.6, zorder=3)
    hc = Wr["load"]["Combined"]["H_pcs"][16]
    ax.axhline(hc, color=K, lw=0.7, ls=(0, (1, 1.3)), zorder=4)
    ax.set_xticks(list(xg.values()))
    ax.set_xticklabels(["load", "thermal", "cycling"], fontsize=8)
    ax.set_xlim(-0.5, 2.5)
    cat_axis(ax, "x")
    unit_ticks(ax)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Damage law")
    ax.set_ylabel(r"$H_{\mathrm{pcs}}$ at age 8")
    letter(fig, ax, "d", H)
    handles = [h_line(STY[n][0], STY[n][1], label=NAME[n]) for n in DUTIES]
    handles += [h_line(AGE_C, ls="--", lw=1.2, label="Fleet mean")]
    legend_top(fig, handles, H, 4, x=0.5)
    save_pdf(fig, "v8_wear")


# ============================================================================= operating history
SW_C = K


def fig_history():
    """(a) Converter index of three operating histories; (b) annual EL by policy year with the duty and history
    tariffs of the switching plant; (c) year-8 gap of the duty tariff for six switches; (d) year-8 gaps of the
    history and wear-history tariffs.  Markers: load law; whiskers: range over the three laws."""
    Wr, L = M["wear"], M["ladder"]
    age = np.arange(17) * 0.5
    yrs = np.arange(1, 9)
    fig, axs, W, H = row(4)
    sw = "FCR>Arbitrage@4"
    ax = axs[0]
    for n in ("FCR", "Arbitrage"):
        line(ax, age, Wr["load"][n]["H_pcs"], STY[n][0], STY[n][1], every=(0, 4))
    line(ax, age, Wr["load"][sw]["H_pcs"], SW_C, "D", every=(0, 4), ms=4.0)
    ax.axvline(4, color=NOTE_C, lw=0.7, ls=":", zorder=1)
    unit_ticks(ax)
    ax.set_ylabel(r"Converter index $H_{\mathrm{pcs}}$")
    years(ax, xmax=8.4)
    ax.set_xlabel("Age (years)")
    ax.text(3.85, 0.92, "switch", fontsize=7.5, color=NOTE_C, ha="right", va="center")
    letter(fig, ax, "a", H)
    ax = axs[1]
    for n in ("FCR", "Arbitrage"):
        line(ax, yrs, [L["load"][n]["EL_by_year"][str(y)]["section"] for y in yrs], STY[n][0], STY[n][1],
             every=(0, 1), ms=4.2)
    line(ax, yrs, [L["load"][sw]["EL_by_year"][str(y)]["section"] for y in yrs], SW_C, "D", every=(0, 1), ms=4.0)
    ax.plot(yrs[3:], [L["load"][sw]["EL_by_year"][str(y)]["duty"] for y in yrs[3:]], color=CLASS_C, ls="--",
            lw=1.2, zorder=2)
    ax.plot(yrs[3:], [L["load"][sw]["EL_by_year"][str(y)]["history"] for y in yrs[3:]], color=CLASS_C,
            ls=LAW_LS["cycling"], lw=1.3, zorder=2)
    ax.set_xlim(0.5, 8.6)
    ax.set_xticks([1, 2, 4, 6, 8])
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(1))
    ax.set_ylim(20, 75)
    ax.set_yticks([20, 40, 60])
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    ax.set_xlabel("Policy year")
    ax.set_ylabel("Expected loss (kEUR)")
    e8 = {n: L["load"][n]["year8"]["section"]["EL"] for n in ("Arbitrage", sw, "FCR")}
    ax.annotate("", xy=(8.3, e8[sw]), xytext=(8.3, e8["Arbitrage"]),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=K, shrinkA=0, shrinkB=0))
    ax.text(8.15, e8["Arbitrage"] + 2.2, f"€{e8['Arbitrage'] - e8[sw]:.1f}k", fontsize=7.5, ha="right",
            va="bottom")
    letter(fig, ax, "b", H)
    # (c), (d): gaps by year of the switch; colour = current duty of the switching plant
    def gaps(nm, t):
        return [gap(L[l][nm]["year8"]["section"]["EL"], L[l][nm]["year8"][t]["EL"]) for l in LAWS]
    dirs = ((("FCR", "Arbitrage"), STY["Arbitrage"][0], -0.18), (("Arbitrage", "FCR"), STY["FCR"][0], 0.18))
    for ax, tars, k in ((axs[2], (("duty", "D", 0.0),), "c"),
                        (axs[3], (("history", "D", 0.0),), "d")):
        zero(ax, lw=0.7)
        for (a_, b_), col, off in dirs:
            for t, mk, dt in tars:
                xs = np.array([2, 4, 6]) + off + np.sign(off) * dt
                g = [gaps(f"{a_}>{b_}@{y}", t) for y in (2, 4, 6)]
                if t != "wear_history":
                    for x, gg in zip(xs, g):
                        whisker(ax, x, min(gg), max(gg), c=col, cap=0.10)
                    ax.plot(xs, [gg[0] for gg in g], color=col, lw=1.2, zorder=3)
                ax.plot(xs, [gg[0] for gg in g], ls="", marker=mk, ms=4.6 if mk == "D" else 5.6, mfc=col,
                        mec=EDGE, mew=0.6, zorder=4)
        ax.set_xlim(1.0, 7.0)
        ax.set_xticks([2, 4, 6])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("Year of the switch")
        letter(fig, ax, k, H)
    ax = axs[2]
    ax.set_ylim(-68, 68)
    ax.set_yticks([-60, -40, -20, 0, 20, 40, 60])
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(10))
    ax.set_ylabel("Duty-tariff gap (%)")
    ax.text(1.15, 59.5, "trading $\\rightarrow$ FCR", fontsize=7.5, color=STY["FCR"][0], ha="left", va="center")
    ax.text(1.15, -59.5, "FCR $\\rightarrow$ trading", fontsize=7.5, color=STY["Arbitrage"][0], ha="left", va="center")
    ax.text(6.85, 6.5, "too low $\\uparrow$", fontsize=7.5, color=NOTE_C, style="italic", ha="right", va="center")
    ax.text(6.85, -6.5, "too high $\\downarrow$", fontsize=7.5, color=NOTE_C, style="italic", ha="right", va="center")
    ax = axs[3]
    wmax = max(abs(gaps(f"{a_}>{b_}@{y}", "wear_history")[i]) for a_, b_ in (("FCR", "Arbitrage"), ("Arbitrage", "FCR"))
               for y in (2, 4, 6) for i in range(3))
    ax.axhspan(-wmax, wmax, color="#C9CED2", lw=0, zorder=1)
    ax.set_ylim(-15, 40)
    ax.set_yticks([-10, 0, 10, 20, 30, 40])
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    ax.set_ylabel("History-tariff gap (%)")
    handles = [h_line(STY["FCR"][0], STY["FCR"][1], label="FCR"),
               h_line(STY["Arbitrage"][0], STY["Arbitrage"][1], label="Trading"),
               h_line(SW_C, "D", label="FCR, then trading"),
               h_line(CLASS_C, ls="--", lw=1.2, label="Duty tariff"),
               h_line(CLASS_C, ls=LAW_LS["cycling"], lw=1.3, label="History tariff"),
               h_patch("#C9CED2", f"Wear history, matched law: \u00b1{wmax:.1f}%", ec="#C9CED2")]
    legend_top(fig, handles, H, 7, x=0.5, handlelength=1.6, columnspacing=0.6)
    save_pdf(fig, "v8_history")


# ============================================================================= cases
CASES = [("Combined", "Combined duty"), ("Q0.33", "Reactive 0.33 p.u."), ("Q0.6", "Reactive 0.6 p.u."),
         ("Q0.9", "Reactive 0.9 p.u."), None, ("Defect-NoAction", "Defect lot in service"),
         ("Defect-Replaced", "Defect lot replaced"), None, ("Preventive", "Preventive visits"),
         ("Preventive-NoCredit", "Visits, no rate credit")]


def fig_cases():
    """Annual expected loss, policy year 8, under the tariffs (load law), for the combined plant and its changes."""
    L = M["ladder"]["load"]
    fig, axs, W, H = stack(1, legend_rows=2, ph=1.72)
    ax = axs[0]
    y = 0
    ticks, labels = [], []
    age_el = L["Combined"]["year8"]["age"]["EL"]
    for r in CASES:
        if r is None:
            y += 0.55
            continue
        key, lab = r
        v = L[key]["year8"]
        sec, dty = v["section"]["EL"], v["duty"]["EL"]
        ax.plot([dty, sec], [y, y], color="#7a7a7a", lw=0.8, zorder=2)
        ax.scatter([dty], [y], marker="D", s=24, facecolor="white", edgecolor=CLASS_C, linewidths=1.0, zorder=3)
        ax.scatter([sec], [y], marker="o", s=34, facecolor=STY["Combined"][0], edgecolor=EDGE, linewidths=0.6, zorder=5)
        pl = v["plant"]["EL"]
        if abs(pl / sec - 1) > 0.01:
            ax.scatter([pl], [y], marker="x", s=30, color=K, linewidths=1.1, zorder=6)
        if key == "Defect-NoAction":
            e8 = L[key]["EL_by_year"]["8"]
            ax.scatter([e8["plant_noflag"]], [y], marker="+", s=46, color=K, linewidths=1.1, zorder=6)
            ax.scatter([e8["section_noflag"]], [y], marker="o", s=30, facecolor="white", edgecolor=STY["Combined"][0],
                       linewidths=1.1, zorder=4)
        ticks.append(y)
        labels.append(lab)
        y += 1
    ax.axvline(age_el, color=AGE_C, ls="--", lw=1.0, zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.4, -0.6)
    cat_axis(ax, "y")
    ax.set_xlim(25, 70)
    ax.set_xticks(range(30, 71, 10))
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    ax.set_xlabel("Expected loss, policy year 8 (kEUR)")
    handles = [h_line(AGE_C, ls="--", lw=1.0, label="Age"),
               Line2D([], [], ls="", marker="D", ms=5, mfc="white", mec=CLASS_C, mew=1.0, label="Duty, history"),
               Line2D([], [], ls="", marker="x", ms=5.5, color=K, mew=1.1, label="Plant"),
               Line2D([], [], ls="", marker="+", ms=6.5, color=K, mew=1.1, label="Plant, no flags"),
               Line2D([], [], ls="", marker="o", ms=5.5, mfc=STY["Combined"][0], mec=EDGE, mew=0.6, label="Section"),
               Line2D([], [], ls="", marker="o", ms=5.0, mfc="white", mec=STY["Combined"][0], mew=1.1, label="Section, no flags")]
    legend_top(fig, handles, H, 3, x=0.53, handlelength=1.4, columnspacing=0.8)
    p = ax.get_position()
    ax.set_position([p.x0 + 0.20, p.y0, p.width - 0.20, p.height])
    save_pdf(fig, "v8_cases")


# ============================================================================= reactive power
Q_LS = {"Q0.33": (0, (1, 1.3)), "Q0.6": (0, (4, 1.6)), "Q0.9": "-"}


def fig_reactive():
    """(a) Annual EL and (b) converter index of the combined plant with reactive power from year 4 (load law);
    (c) rise in the year-8 EL under the three damage laws; (d) who pays at 0.9 p.u."""
    R, L, Wr = M["reactive"], M["ladder"]["load"], M["wear"]["load"]
    yrs = np.arange(1, 9)
    age = np.arange(17) * 0.5
    fig, axs, W, H = row(4)
    ax = axs[0]
    line(ax, yrs, [L["Combined"]["EL_by_year"][str(y)]["section"] for y in yrs], VERM, "^", every=(0, 1), ms=4.4)
    for q, ls in Q_LS.items():
        ax.plot(yrs[3:], [L[q]["EL_by_year"][str(y)]["section"] for y in yrs[3:]], color=PURPLE, ls=ls,
                lw=1.4 if q == "Q0.9" else 1.2, marker="D" if q == "Q0.9" else None, ms=4.0, mfc=PURPLE, mec=EDGE,
                mew=0.6, zorder=4 if q == "Q0.9" else 3)
    ax.axvline(4, color=NOTE_C, lw=0.7, ls=":", zorder=1)
    ax.text(4.25, 64, "service\nstarts", fontsize=7.5, color=NOTE_C, ha="left", va="top", linespacing=0.95)
    e_c, e_q = L["Combined"]["EL_by_year"]["8"]["section"], L["Q0.9"]["EL_by_year"]["8"]["section"]
    ax.annotate("", xy=(8.3, e_c), xytext=(8.3, e_q), arrowprops=dict(arrowstyle="<->", lw=0.7, color=K,
                                                                     shrinkA=0, shrinkB=0))
    ax.text(8.5, e_q + 4.0, pct(100 * (e_q / e_c - 1)), fontsize=7.5, ha="right", va="bottom")
    ax.set_xlim(0.5, 8.6)
    ax.set_xticks([1, 2, 4, 6, 8])
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(1))
    ax.set_ylim(20, 70)
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    ax.set_xlabel("Policy year")
    ax.set_ylabel("Expected loss (kEUR)")
    letter(fig, ax, "a", H)
    ax = axs[1]
    line(ax, age, Wr["Combined"]["H_pcs"], VERM, "^", every=(0, 4))
    for q, ls in Q_LS.items():
        ax.plot(age[8:], Wr[q]["H_pcs"][8:], color=PURPLE, ls=ls, lw=1.4 if q == "Q0.9" else 1.2,
                marker="D" if q == "Q0.9" else None, markevery=(0, 2), ms=4.0, mfc=PURPLE, mec=EDGE, mew=0.6,
                zorder=4 if q == "Q0.9" else 3)
    ax.axvline(4, color=NOTE_C, lw=0.7, ls=":", zorder=1)
    ratio = Wr["Q0.9"]["H_pcs"][16] / Wr["Combined"]["H_pcs"][16]
    ax.text(7.9, Wr["Q0.9"]["H_pcs"][16] + 0.06, f"×{ratio:.1f}", fontsize=7.5, ha="right", va="bottom")
    unit_ticks(ax)
    years(ax, xmax=8.4)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(r"Converter index $H_{\mathrm{pcs}}$")
    letter(fig, ax, "b", H)
    ax = axs[2]
    qs = [0.0, 0.33, 0.6, 0.9]
    ax.axvspan(-0.06, 0.33, color=BAND_C, lw=0, zorder=0)
    ax.text(0.02, 37, "Up to\n0.33 p.u.", fontsize=7.5, ha="left", va="top", linespacing=0.95)
    for law, mk in (("load", "D"), ("thermal", None), ("cycling", None)):
        r = R[law]["d0"]
        rise = [0.0] + [100 * (r[f"Q{q}"] / r["Combined"] - 1) for q in qs[1:]]
        ax.plot(qs, rise, color=PURPLE if law == "load" else K, lw=1.4 if law == "load" else 1.0, ls=LAW_LS[law],
                marker=mk, ms=4.2, mfc=PURPLE, mec=EDGE, mew=0.6, zorder=3)
        if law == "load":
            ax.text(0.86, rise[-1], f"load {pct(rise[-1])}", fontsize=7.5, ha="right", va="center")
        else:
            ax.text(0.98, 6.0 if law == "cycling" else -5.5, f"{law} {pct(rise[-1])}",
                    fontsize=7.5, ha="right", va="center", color=NOTE_C)
    ax.set_xlim(-0.06, 1.0)
    ax.set_xticks(qs)
    ax.set_xticklabels(["0", "0.33", "0.6", "0.9"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylim(-10, 40)
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    ax.set_xlabel("Reactive power (p.u.)")
    ax.set_ylabel("Rise in EL (%)")
    zero(ax)
    letter(fig, ax, "c", H)
    ax = axs[3]
    ds = [0, 25, 100]
    r = R["load"]
    for gname, key, x0 in (("Four\nmodules", "d", 0.0), ("One\nconverter", "section_converter_d", 3.6)):
        base = r[f"{key}0"]["Q0.9"] - r[f"{key}0"]["Combined"]
        for j, d in enumerate(ds):
            ins = r[f"{key}{d}"]["Q0.9"] - r[f"{key}{d}"]["Combined"]
            x = x0 + j * 1.0
            ax.bar(x, ins, width=0.78, color=PURPLE, edgecolor=K, lw=0.6, zorder=2)
            ax.bar(x, base - ins, bottom=ins, width=0.78, color="white", edgecolor=PURPLE, hatch="////", lw=0.6,
                   zorder=2)
            ax.bar(x, base, width=0.78, color="none", edgecolor=K, lw=0.6, zorder=3)
            if d > 0:
                ax.text(x, base + 0.8, f"{100 * ins / base:.0f}%", fontsize=7, ha="center", va="bottom")
        ax.text(x0 + 1.0, base + 7.5, gname, fontsize=7.5, ha="center", va="bottom", linespacing=0.95)
    ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6])
    ax.set_xticklabels(["0", "25", "100"] * 2)
    ax.set_xlim(-0.65, 6.35)
    ax.set_ylim(0, 60)
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
    cat_axis(ax, "x")
    ax.set_xlabel("Deductible $d$ (kEUR)")
    ax.set_ylabel("Extra EL (kEUR)")
    letter(fig, ax, "d", H)
    handles = [h_line(VERM, "^", label="Combined duty")]
    handles += [h_line(PURPLE, "D" if q == "Q0.9" else None, ls=ls, lw=1.4 if q == "Q0.9" else 1.2,
                       label=f"+{q[1:]} p.u.") for q, ls in Q_LS.items()]
    handles += [h_patch(PURPLE, "Paid by insurer"), h_patch("white", "Kept by owner", hatch="////", ec=PURPLE)]
    legend_top(fig, handles, H, 6, x=0.5)
    save_pdf(fig, "v8_reactive")


if __name__ == "__main__":
    fig_inputs()
    fig_wear()
    fig_history()
    fig_cases()
    fig_reactive()
