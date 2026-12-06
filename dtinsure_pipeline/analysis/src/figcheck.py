"""Automatic layout check for matplotlib figures: text collisions and boxes covering data.

check(fig) draws the figure and returns a list of human-readable issues:
  * two visible text elements (titles, axis labels, tick labels, legend entries, annotations) overlap;
  * a text element of one axes intrudes into the plotting area of another axes;
  * a legend or free text box covers plotted data (line samples, scatter points, bars).
Text artists with gid "ondata" (e.g. values printed inside heatmap cells) are exempt from the data test.
"""
import itertools

import numpy as np
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation, Text


def _bbox(artist, r, shrink=1.0):
    b = artist.get_window_extent(r)
    if b.width <= 0 or b.height <= 0:
        return None
    return np.array([b.x0 + shrink, b.y0 + shrink, b.x1 - shrink, b.y1 - shrink])


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _texts(fig, r):
    """(label, bbox, owner_axes, kind, artist) for every visible, non-empty text element."""
    out = []

    def add(t, ax, kind):
        if t is None or not t.get_visible() or not str(t.get_text()).strip():
            return
        bb = _bbox(t, r)
        if bb is not None:
            out.append((str(t.get_text())[:40].replace("\n", " "), bb, ax, kind, t))

    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in (ax.title, ax._left_title, ax._right_title):
            add(t, ax, "title")
        add(ax.xaxis.label, ax, "xlabel")
        add(ax.yaxis.label, ax, "ylabel")
        for axis, kind in ((ax.xaxis, "xtick"), (ax.yaxis, "ytick")):
            for tk in axis._update_ticks():                    # ticks inside the view interval only
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible():
                        add(lab, ax, kind)
        for t in ax.texts:
            add(t, ax, "ondata" if t.get_gid() == "ondata" else "text")
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                add(t, ax, "legend")
    for t in fig.texts:
        add(t, None, "text")
    for leg in fig.legends:
        for t in leg.get_texts():
            add(t, None, "legend")
    return out


def _data_points(ax, r):
    """Display coordinates of plotted data in ax (densely sampled lines, scatter offsets) and bar boxes."""
    pts, boxes = [], []
    for ln in ax.get_lines():
        if not ln.get_visible() or ln.get_gid() == "ignore":
            continue
        xy = ln.get_xydata()
        if len(xy) == 0:
            continue
        try:
            d = ln.get_transform().transform(np.asarray(xy, float))
        except Exception:
            continue
        d = d[np.isfinite(d).all(axis=1)]
        if len(d) == 0:
            continue
        if ln.get_linestyle() not in ("None", "", " ", "none") and len(d) > 1:
            seg = []
            for p, q in zip(d[:-1], d[1:]):
                n = int(max(2, np.hypot(*(q - p)) / 2))
                seg.append(p + (q - p) * np.linspace(0, 1, n)[:, None])
            d = np.vstack(seg)
        pts.append(d)
    for c in ax.collections:
        if not c.get_visible() or c.get_gid() == "ignore":
            continue
        if isinstance(c, PathCollection):
            off = c.get_offsets()
            if len(off):
                pts.append(c.get_offset_transform().transform(np.asarray(off, float)))
    for p in ax.patches:
        if isinstance(p, Rectangle) and p.get_visible() and p.get_gid() != "ignore" and p is not ax.patch:
            bb = p.get_window_extent(r)
            if bb.width > 0.5 and bb.height > 0.5:
                boxes.append(np.array([bb.x0, bb.y0, bb.x1, bb.y1]))
    pts = np.vstack(pts) if pts else np.zeros((0, 2))
    return pts, boxes


def check(fig, tol_pts=0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    T = _texts(fig, r)
    # 1. text-text collisions
    for (la, ba, axa, ka, ta), (lb, bb, axb, kb, tb) in itertools.combinations(T, 2):
        if ka == "ondata" and kb == "ondata":
            continue
        if ta is tb:
            continue
        if _overlap(ba, bb):
            issues.append(f"text overlap: [{ka}] '{la}'  x  [{kb}] '{lb}'")
    # 1b. text beyond the figure canvas (would widen the saved figure or be cut)
    fb = fig.bbox
    for (lab, bb, owner, kind, t) in T:
        if bb[0] < fb.x0 - 1 or bb[2] > fb.x1 + 1 or bb[1] < fb.y0 - 1 or bb[3] > fb.y1 + 1:
            issues.append(f"outside figure: [{kind}] '{lab}'")
    # 2. text of one axes inside the plotting area of another axes
    areas = [(ax, _bbox(ax.patch, r, 0)) for ax in fig.axes if ax.get_visible() and ax.axison]
    for (lab, bb, owner, kind, t) in T:
        for ax, ab in areas:
            if ax is owner or ab is None or owner is None:
                continue
            # colorbars/insets inside the owner are exempt
            ob = _bbox(owner.patch, r, 0) if owner is not None else None
            if ob is not None and ab[0] >= ob[0] - 1 and ab[2] <= ob[2] + 1 and ab[1] >= ob[1] - 1 and ab[3] <= ob[3] + 1:
                continue
            if ob is not None and ob[0] >= ab[0] - 1 and ob[2] <= ab[2] + 1 and ob[1] >= ab[1] - 1 and ob[3] <= ab[3] + 1:
                continue
            if _overlap(bb, ab):
                issues.append(f"intrusion: [{kind}] '{lab}' enters another panel")
    # 3. legends and free texts covering data
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        pts, boxes = _data_points(ax, r)
        where = (ax.get_title(loc="left") or ax.get_title() or "?")[:2].strip()
        cand = []
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            cand.append(("legend", _bbox(leg, r, 2)))
        for t in ax.texts:
            if t.get_gid() == "ondata" or not t.get_visible() or not str(t.get_text()).strip():
                continue
            cand.append((f"text '{str(t.get_text())[:30]}'".replace("\n", " "), _bbox(t, r, 1)))
        for name, bb in cand:
            if bb is None:
                continue
            if len(pts):
                inside = ((pts[:, 0] > bb[0]) & (pts[:, 0] < bb[2]) & (pts[:, 1] > bb[1]) & (pts[:, 1] < bb[3])).sum()
                if inside > tol_pts:
                    issues.append(f"covers data [{where}]: {name} over {inside} data samples")
            for bx in boxes:
                if _overlap(bb, bx):
                    issues.append(f"covers data [{where}]: {name} over a bar")
                    break
    return sorted(set(issues))
