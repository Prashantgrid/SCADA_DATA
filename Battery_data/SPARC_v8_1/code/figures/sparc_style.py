"""House style of the SPARC figures (STIX General 9 pt, framed boxes with inward ticks, Okabe-Ito palette,
direct end labels or a framed legend above the boxes).  Copied from make_figures.py so that the v7 figures
share it exactly; make_figures.py keeps its own copy for the v6 figures."""
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SPARC_FIGS", os.path.join(HERE, "..", "..", "manuscript", "figures"))
os.makedirs(OUT, exist_ok=True)

for f in font_manager.findSystemFonts():
    if "texgyretermes-" in f or "LiberationSerif-" in f:
        font_manager.fontManager.addfont(f)

# ----------------------------------------------------------------------------- PALETTE (whole paper)
K = "#000000"
GREEN, BLUE, VERM = "#009E73", "#066C8B", "#C57619"   # duties: FCR, arbitrage, combined
PURPLE = "#BE7497"                                     # PCS and reactive power
SKY, YELLOW, BOSC = "#56B4E9", "#F0E442", "#999999"    # causes: battery, controls, BOS
EL_C, EXP_C, TAIL_C, PREM_C = "#3b3b3b", "#ffffff", "#E69F00", "#bdbdbd"   # money parts
AGE_C, CLASS_C = K, "#808080"                          # age model (dashed), class models (dashed)
VAR_C = "#4d4d4d"                                      # variants of an experiment (events)
VAR2_C = "#8c8c8c"                                     # second variant (corrective renewal), dash-dot, open
VAR2_TXT, SKY_TXT = "#6e6e6e", "#3a9ad9"               # text shades of VAR2_C and SKY, readable on white
NOTE_C = "#4d4d4d"                                     # annotation text
BAND_C = "#e6e6e6"                                     # time bands (visits, heatwaves, grid code)
EDGE = "#1a1a1a"
DUTIES = ["FCR", "Arbitrage", "Combined"]
STY = {"FCR": (GREEN, "o"), "Arbitrage": (BLUE, "s"), "Combined": (VERM, "^")}
E_LOAD, LAM = 0.12, 0.30

mpl.rcParams.update({
    "font.family": ["STIXGeneral"], "font.size": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "mathtext.fontset": "stix",
    "axes.edgecolor": K, "axes.linewidth": 0.7, "axes.labelpad": 2.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 3, "ytick.major.pad": 3, "ytick.minor.visible": True,
    "axes.grid": True, "grid.color": "#b5b5b5", "grid.linestyle": ":", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "text.color": K, "axes.labelcolor": K,
    "legend.frameon": True, "legend.edgecolor": K, "legend.fancybox": False, "legend.framealpha": 1.0,
    "legend.borderpad": 0.35, "legend.handlelength": 2.2, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2, "legend.labelspacing": 0.3,
    "lines.linewidth": 1.4, "lines.markersize": 5, "patch.linewidth": 0.6, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.dpi": 600,
})

from print_style import style
style()

# ----------------------------------------------------------------------------- layout
FW = 7.16                     # full text width
ROW_LEFT, ROW_GAP, ROW_RIGHT = 0.50, 0.50, 0.06
ROW_PW = (FW - ROW_LEFT - ROW_RIGHT - 3 * ROW_GAP) / 4     # plot box of the four-panel rows
ROW_PH = 1.13

SLEFT = 0.66                  # single column: left edge of the plot box
SPW, SPH = 2.62, 1.12         # plot box of a stacked single-column panel with a legend above
SPW_L = 1.86                  # plot box of a panel whose series are labelled at the right
LET = 0.17                    # height of the row that holds the panel letter


def row(n, top=0.36 + LET, bottom=0.42):
    """n panels in a row across the full text width, all with the same plot box.

    The panel letters sit at the top left of each box, as in the stacked figures."""
    pw = (FW - ROW_LEFT - ROW_RIGHT - (n - 1) * ROW_GAP) / n
    H = top + ROW_PH + bottom
    fig = plt.figure(figsize=(FW, H))
    axs = [fig.add_axes([(ROW_LEFT + k * (pw + ROW_GAP)) / FW, bottom / H, pw / FW, ROW_PH / H])
           for k in range(n)]
    return fig, axs, FW, H


def row4(top=0.36 + LET, bottom=0.42):
    """Four panels in a row across the full text width."""
    return row(4, top=top, bottom=bottom)


def stack(n, legend_rows=1, shared_x=True, bottom=0.42, gap_unshared=0.50, ph=SPH, pw=SPW, top=None):
    if top is None:
        top = 0.10 + 0.20 * legend_rows if legend_rows else 0.06
    inner = 0.08 if shared_x else gap_unshared
    let = LET if n > 1 else 0.0       # single panels carry no letter
    if legend_rows and not let:
        top += 0.08                   # keep the legend clear of the top tick label
    H = top + n * (let + ph) + (n - 1) * inner + bottom
    W = 3.5
    fig = plt.figure(figsize=(W, H))
    axs = []
    y = H - top
    for k in range(n):
        y -= let + ph
        axs.append(fig.add_axes([SLEFT / W, y / H, pw / W, ph / H]))
        y -= inner
    return fig, axs, W, H


def letter(fig, ax, k, H):
    p = ax.get_position()
    fig.text(p.x0, p.y1 + 0.035 / H, f"({k})", ha="left", va="bottom", fontsize=9)


def legend_top(fig, handles, H, ncols, x=0.53, **kw):
    kw.setdefault("handlelength", 1.8)
    kw.setdefault("columnspacing", 0.8)
    return fig.legend(handles=handles, loc="upper center", ncols=ncols, bbox_to_anchor=(x, 1 - 0.03 / H),
                      handletextpad=0.4, borderpad=0.3, **kw)


def arr(x):
    return np.array(x, dtype=float)


def tm(s):
    return s.replace("-", "−")


def pct(v, signed=True, nd=0):
    s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
    return tm(s) + "%"


def el(prem, R):
    return (arr(prem) - LAM * arr(R)) / (1 + E_LOAD - LAM)


def line(ax, x, y, c, m=None, ls="-", lw=1.4, every=(1, 2), z=3, ms=4.8, mfc=None):
    return ax.plot(x, y, color=c, lw=lw, ls=ls, marker=m, markevery=every, ms=ms,
                   mfc=c if mfc is None else mfc, mec=EDGE, mew=0.6, zorder=z)[0]


def h_line(c, m=None, ls="-", lw=1.4, label="", mfc=None):
    return Line2D([], [], color=c, lw=lw, ls=ls, marker=m, ms=4.8, mfc=c if mfc is None else mfc,
                  mec=EDGE, mew=0.6, label=label)


def h_patch(c, label, hatch=None, ec=K):
    return Patch(facecolor=c, edgecolor=ec, lw=0.6, label=label, hatch=hatch)


def years(ax, label=True, xmax=8.4):
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(1))
    if label:
        ax.set_xlabel("Operating year")


def zero(ax, lw=0.6):
    ax.axhline(0, color=K, lw=lw, zorder=2)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600)
    plt.close(fig)
    print("wrote", name)


def auto_lim(ax, arrays, step, floor0=False, pad=0.04):
    """Axis limits on multiples of `step` that hold every value, with a small margin."""
    v = np.concatenate([np.ravel(np.asarray(a, dtype=float)) for a in arrays])
    lo, hi = np.nanmin(v), np.nanmax(v)
    span = hi - lo
    lo = 0.0 if floor0 else step * np.floor((lo - pad * span) / step)
    hi = step * np.ceil((hi + pad * span) / step)
    ax.set_ylim(lo, hi)
    return lo, hi


def cat_axis(ax, axis="y"):
    """Category axis: no ticks, no minor ticks, no grid along it."""
    if axis == "y":
        ax.tick_params(axis="y", which="both", length=0)
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.grid(axis="y", visible=False)
    else:
        ax.tick_params(axis="x", which="both", length=0)
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.grid(axis="x", visible=False)


def end_labels(ax, items, x_end, fs=8, pad=0.05):
    """Direct labels outside the right frame, at the end value of each series.

    items: (y_end, text, colour).  Labels that would overlap are spread apart and joined to the end
    of their series by a thin leader line.
    """
    fig = ax.figure
    lo, hi = ax.get_ylim()
    box_h = ax.get_position().height * fig.get_figheight()
    box_w = ax.get_position().width * fig.get_figwidth()
    sep = 1.22 * fs / 72 / box_h
    order = sorted(range(len(items)), key=lambda i: items[i][0])
    f0 = [(items[i][0] - lo) / (hi - lo) for i in order]
    f1 = list(f0)
    for _ in range(200):
        moved = False
        for i in range(1, len(f1)):
            if f1[i] - f1[i - 1] < sep - 1e-9:
                mid = (f1[i] + f1[i - 1]) / 2
                f1[i - 1], f1[i] = mid - sep / 2, mid + sep / 2
                moved = True
        if not moved:
            break
    xt = 1 + pad / box_w
    for j, i in enumerate(order):
        y, s, c = items[i]
        if abs(f1[j] - f0[j]) > 0.25 * sep:
            ax.annotate(s, xy=(x_end, y), xycoords="data", xytext=(xt + 0.9 * pad / box_w, f1[j]),
                        textcoords="axes fraction", ha="left", va="center", fontsize=fs, color=c,
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.55, shrinkA=1.0, shrinkB=1.5))
        else:
            ax.text(xt, f1[j], s, transform=ax.transAxes, ha="left", va="center", fontsize=fs, color=c,
                    clip_on=False)


def band_label(ax, x, y1, y2, xc, txt, c, fs=7.5, dy=0.0):
    """Text on the mid-line of the band between two curves, turned to follow it (dy shifts it down or up)."""
    mid = (np.asarray(y1) + np.asarray(y2)) / 2
    ym = np.interp(xc, x, mid) + dy
    slope = (np.interp(xc + 0.75, x, mid) - np.interp(xc - 0.75, x, mid)) / 1.5
    fig = ax.figure
    bw = ax.get_position().width * fig.get_figwidth()
    bh = ax.get_position().height * fig.get_figheight()
    (x0, x1), (y0, y1_) = ax.get_xlim(), ax.get_ylim()
    ang = np.degrees(np.arctan2(slope * bh / (y1_ - y0), bw / (x1 - x0)))
    ax.text(xc, ym, txt, fontsize=fs, color=c, ha="center", va="center", rotation=ang,
            rotation_mode="anchor", zorder=4)


def model_parts(stats):
    """Expected loss, expenses and tail loading of Eq. (premium) from EL and R."""
    e_ = stats["EL"]
    return e_, E_LOAD * e_, LAM * (stats["R"] - e_)


