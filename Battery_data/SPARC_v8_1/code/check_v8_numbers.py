"""Print every number quoted in the v8 manuscript from results_v8/*.json.
Run after run_v8.py:  python3 check_v8_numbers.py   -> results_v8/numbers.txt and numbers.json"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results_v8"
M = json.loads((RES / "main.json").read_text())
U = json.loads((RES / "unscaled.json").read_text())
B = json.loads((RES / "robustness.json").read_text())
META = json.loads((RES.parents[1] / "data" / "derived" / "inputs_meta.json").read_text())
M5 = json.loads((RES.parent / "results" / "m5bat.json").read_text())
LAWS = ("load", "thermal", "cycling")
L, W = M["ladder"], M["wear"]
out, lines = {}, []


def put(key, val):
    out[key] = val
    lines.append(f"{key:62s} {val}")


def gap(s, x):
    return 100.0 * (s - x) / s


def g8(law, case, t, key="year8"):
    y = L[law][case][key]
    if key == "year8":
        return gap(y["section"]["EL"], y[t]["EL"])
    return gap(y["section"], y[t])


def lr(case, t, key="year8", nd=0):
    v = [g8(l, case, t, key) for l in LAWS]
    f = f"{{:+.{nd}f}}"
    return f"{f.format(v[0])} [{f.format(min(v))}, {f.format(max(v))}]"


lines.append("--- inputs")
put("FCR scale (numerator / denominator)", f"{META['fcr_scale']:.2f} ({META['fcr_scale_numerator_m5bat']:.4f} / {META['fcr_scale_denominator_profile']:.4f})")
put("quarter-hours in library", META["quarter_hours_active"])
put("SOC management share of FCR throughput %", f"{100 * META['soc_management_share_of_fcr_throughput']:.0f}")
put("m5bat 15-min keeps throughput / loading %", f"{100 * M5['BESS.csv']['900']['abs_active_MWh'] / M5['BESS.csv']['1']['abs_active_MWh']:.1f} / {100 * M5['BESS.csv']['900']['mean_S_power_2p1'] / M5['BESS.csv']['1']['mean_S_power_2p1']:.1f}")
put("m5bat hourly keeps loading %", f"{100 * M5['BESS.csv']['3600']['mean_S_power_2p1'] / M5['BESS.csv']['1']['mean_S_power_2p1']:.1f}")
put("unscaled FCR EFC/day vs scaled", f"{U['efc_day']['FCR']:.2f} vs {W['load']['FCR']['efc_day']:.2f}")
for c in ("FCR", "Arbitrage", "Combined", "FCR>Arbitrage@4"):
    y = U["ladder"][c]["year8"]
    put(f"unscaled {c}: age / duty / history gap", " / ".join(f"{gap(y['section']['EL'], y[t]['EL']):+.1f}" for t in ("age", "duty", "history")))
lines.append("--- wear (load) and contrasts")
for d in ("FCR", "Arbitrage", "Combined", "FCR>Arbitrage@4", "Arbitrage>FCR@4"):
    w = W["load"][d]
    put(f"{d}: EFC/day, cap8, Hbat8, Hpcs8 load/thermal/cycling",
        f"{w['efc_day']:.2f}, {w['capacity'][-1]:.3f}, {w['H_bat'][-1]:.2f}, " + "/".join(f"{W[l][d]['H_pcs'][-1]:.2f}" for l in LAWS))
for l in LAWS:
    put(f"trading/FCR rate ratios y8 {l}", {k: round(v, 2) for k, v in M["contrasts"][l].items()})
put("balance max |%| (laws)", " / ".join(f"{max(map(abs, M['balance'][l])):.1f}" for l in LAWS))
lines.append("--- year-8 EL (kEUR, load) and gaps: load [range]")
for c in L["load"]:
    s = L["load"][c]["year8"]["section"]
    put(f"{c}: EL / premium", f"{s['EL']:.1f} / {s['premium']:.1f}")
    put(f"{c}: gaps age | duty | history | plant",
        " | ".join(lr(c, t) for t in ("age", "duty", "history", "plant")))
    put(f"{c}: d25 gaps age | duty | history | plant",
        " | ".join(lr(c, t, "year8_EL_d25") for t in ("age", "duty", "history", "plant")))
for c in ("Defect-NoAction",):
    for t in ("plant_noflag", "section_noflag"):
        put(f"{c} {t} gap y8 (EL_by_year) load [range]",
            f"{gap(L['load'][c]['EL_by_year']['8']['section'], L['load'][c]['EL_by_year']['8'][t]):+.1f} "
            f"[{min(gap(L[l][c]['EL_by_year']['8']['section'], L[l][c]['EL_by_year']['8'][t]) for l in LAWS):+.1f}, "
            f"{max(gap(L[l][c]['EL_by_year']['8']['section'], L[l][c]['EL_by_year']['8'][t]) for l in LAWS):+.1f}]")
        put(f"{c} {t} gap d25 load", f"{gap(L['load'][c]['year8_EL_d25']['section'], L['load'][c]['year8_EL_d25'][t]):+.1f}")
put("history premium gaps FCR>Arb@4 / Arb>FCR@4 (load)",
    f"{gap(L['load']['FCR>Arbitrage@4']['year8']['section']['premium'], L['load']['FCR>Arbitrage@4']['year8']['history']['premium']):+.1f} / "
    f"{gap(L['load']['Arbitrage>FCR@4']['year8']['section']['premium'], L['load']['Arbitrage>FCR@4']['year8']['history']['premium']):+.1f}")
sw = [c for c in L["load"] if ">" in c]
for l in LAWS:
    for t in ("duty", "history", "wear_history", "plant"):
        v = [abs(g8(l, c, t)) for c in sw]
        put(f"switches {l}: mean / max |gap| {t}", f"{np.mean(v):.2f} / {np.max(v):.2f}")
for t in ("age", "duty", "history", "wear_history", "plant"):
    v = [abs(g8("load", c, t)) for c in sw]
    put(f"switches load: mean |gap| {t} / mean |EL difference| kEUR", f"{np.mean(v):.2f} / "
        f"{np.mean([abs(L['load'][c]['year8']['section']['EL'] - L['load'][c]['year8'][t]['EL']) for c in sw]):.2f}")
put("switches load: |age gap| < |duty gap| in how many of six", sum(abs(g8("load", c, "age")) < abs(g8("load", c, "duty")) for c in sw))
put("switches load: wear_history gaps", [round(g8("load", c, "wear_history"), 2) for c in sw])
for k, v in M["wear_history_cross_law"].items():
    put(f"wear history {k}: mean / max |gap|", f"{v['mean_abs']:.1f} / {v['max_abs']:.1f}")
e8 = L["load"]["Defect-NoAction"]["EL_by_year"]["8"]
put("defect four amounts kEUR: neither / section only / pooled flag / both",
    f"{e8['plant_noflag']:.1f} / {e8['section_noflag']:.1f} / {e8['plant']:.1f} / {e8['section']:.1f}")
for c in ("Q0.9", "Defect-NoAction", "Preventive"):
    put(f"{c} wear_history gap (load)", f"{g8('load', c, 'wear_history'):+.1f}")
put("claims per plant-year ground-up / paid (laws)", {k: {l: round(v, 2) for l, v in d.items()} for k, d in M["claims_per_plant_year"].items()})
put("claim grid", M["grid"])
y = L["load"]["FCR>Arbitrage@4"]["year8"]
put("renewal example kEUR: current service / service history / section; share of gap closed by the log",
    f"{y['duty']['EL']:.1f} / {y['history']['EL']:.1f} / {y['section']['EL']:.1f}; "
    f"{100 * (y['duty']['EL'] - y['history']['EL']) / (y['duty']['EL'] - y['section']['EL']):.0f}%")
put("both directions at year 4: duty gap FCR>trading / trading>FCR",
    f"{g8('load', 'FCR>Arbitrage@4', 'duty'):+.1f} / {g8('load', 'Arbitrage>FCR@4', 'duty'):+.1f}")
gx = M["wear_history_cross_law"]["true load, assumed cycling"]["gaps"]
names = [n for n in L["load"] if ">" in n]
i6 = names.index("FCR>Arbitrage@6")
sec6 = L["load"]["FCR>Arbitrage@6"]["year8"]["section"]["EL"]
put("wrong law (cycling assumed, load true), FCR>trading@6: gap / estimate kEUR / lifelong trader kEUR",
    f"{gx[i6]:+.1f} / {sec6 * (1 - gx[i6] / 100):.1f} / {L['load']['Arbitrage']['year8']['section']['EL']:.1f}")
a4, b4 = L["load"]["FCR>Arbitrage@4"]["year8"], L["load"]["Arbitrage>FCR@4"]["year8"]
put("order at year 4: EL difference % (trading>FCR vs FCR>trading)", round(100 * (b4["section"]["EL"] / a4["section"]["EL"] - 1), 1))
put("order at year 4: max |wear_history gap| %", round(max(abs(g8("load", c, "wear_history")) for c in ("FCR>Arbitrage@4", "Arbitrage>FCR@4")), 2))
R_ = M["reactive"]
put("reactive 0.33: rise % by law", {l: round(100 * (R_[l]["d0"]["Q0.33"] / R_[l]["d0"]["Combined"] - 1), 2) for l in LAWS})
for l in LAWS:
    for d, r in M["order"][l].items():
        put(f"order margins {l} {d}", {k: (round(v["min_relative_margin"], 4), round(v["max_z_pu"], 3)) for k, v in r.items() if v["sign"] != 0})
for l in LAWS:
    gd = [g8(l, c, "duty") for c in sw]
    gh = [g8(l, c, "history") for c in sw]
    put(f"switches {l}: duty gap min..max | history gap min..max | max |history|",
        f"{min(gd):+.1f}..{max(gd):+.1f} | {min(gh):+.1f}..{max(gh):+.1f} | {max(map(abs, gh)):.1f}")
for l in LAWS:
    s = [L[l][c]["year8"]["section"]["EL"] for c in ("Arbitrage", "FCR>Arbitrage@4")]
    h = L[l]["FCR>Arbitrage@4"]["year8"]["history"]["EL"]
    put(f"two trading plants {l}: EL trading / switcher / difference / history estimate", f"{s[0]:.1f} / {s[1]:.1f} / {s[0] - s[1]:.1f} / {h:.1f}")
lines.append("--- premium structure (load)")
for c in ("FCR", "Arbitrage", "Combined"):
    s = L["load"][c]["year8"]["section"]
    put(f"{c} premium % insured value / capital share %", f"{100 * s['premium'] / 27800:.2f} / {100 * 0.3 * (s['R'] - s['EL']) / s['premium']:.0f}")
    put(f"{c} premium gap age load [range]", f"{gap(s['premium'], L['load'][c]['year8']['age']['premium']):+.0f} "
        f"[{min(gap(L[l][c]['year8']['section']['premium'], L[l][c]['year8']['age']['premium']) for l in LAWS):+.0f}, "
        f"{max(gap(L[l][c]['year8']['section']['premium'], L[l][c]['year8']['age']['premium']) for l in LAWS):+.0f}]")
lines.append("--- reactive power")
for l in LAWS:
    r = M["reactive"][l]
    put(f"{l} EL rise 0.33/0.6/0.9 %", " / ".join(f"{100 * (r['d0'][f'Q{q}'] / r['d0']['Combined'] - 1):.1f}" for q in (0.33, 0.6, 0.9)))
    base = r["d0"]["Q0.9"] - r["d0"]["Combined"]
    put(f"{l} insurer share at 0.9: d25 / d100 %", " / ".join(f"{100 * (r[f'd{d}']['Q0.9'] - r[f'd{d}']['Combined']) / base:.0f}" for d in (25, 100)))
    sb = r["section_converter_d0"]["Q0.9"] - r["section_converter_d0"]["Combined"]
    put(f"{l} one converter: rise % / insurer share d25 %",
        f"{100 * sb / r['section_converter_d0']['Combined']:.0f} / {100 * (r['section_converter_d25']['Q0.9'] - r['section_converter_d25']['Combined']) / sb:.0f}")
    mv = W[l]["Q0.9"]["q_mvarh_section_y8"] * 50
    dprem = L[l]["Q0.9"]["year8"]["section"]["premium"] - L[l]["Combined"]["year8"]["section"]["premium"]
    put(f"{l} per Mvarh at 0.9: EL / premium EUR", f"{1000 * base / mv:.3f} / {1000 * dprem / mv:.3f}")
for q in (0.33, 0.6, 0.9):
    put(f"reactive delivered share {q} %", f"{100 * W['load'][f'Q{q}']['q_mvarh_section_y8'] / (q * 9 * 365):.1f}")
put("max one-second apparent power (all runs)", f"{max(W[l][c]['s_max'] for l in LAWS for c in W[l]):.3f}")
lines.append("--- defect and maintenance (load)")
put("preventive EL change with / without credit %",
    f"{100 * (L['load']['Preventive']['year8']['section']['EL'] / L['load']['Combined']['year8']['section']['EL'] - 1):.1f} / "
    f"{100 * (L['load']['Preventive-NoCredit']['year8']['section']['EL'] / L['load']['Combined']['year8']['section']['EL'] - 1):.1f}")
red = L['load']['Combined']['year8']['section']['EL'] - L['load']['Preventive']['year8']['section']['EL']
red_nc = L['load']['Combined']['year8']['section']['EL'] - L['load']['Preventive-NoCredit']['year8']['section']['EL']
put("share of the preventive reduction from the assumed credit %", f"{100 * (red - red_nc) / red:.0f}")
lines.append("--- worked example (load, combined, median section, age 7 to 7.5)")
for k, v in M["worked_example"].items():
    put(k, np.round(v, 5).tolist() if isinstance(v, list) else round(v, 5))
lines.append("--- exact ordering at every threshold (sign: +1 above, -1 below, 0 mixed)")
for l in LAWS:
    for d, r in M["order"][l].items():
        put(f"{l} {d}", {k: v["sign"] for k, v in r.items()})
lines.append("--- law selection (grid holds the generating gamma): plant-years for >= 90% for every law")
put("generating gamma_abs,pcs and its grid index", M["law_selection_generating_gamma"])
for kind, v in M["law_selection"].items():
    for setting, dd in v.items():
        for what, d in dd.items():
            n90 = next((int(N) for N, acc in d.items() if min(acc) >= 0.9), None)
            at = {N: [round(a, 2) for a in d[str(N)]] for N in (10, 30, 100, 1000, 3000, 30000)}
            put(f"{kind} {setting} {what}", f"{n90} {at}")
put("Prop. 2 terms (policy year 8: max z p_u, max 1-rho; all ages: max z p_u)", {k: round(v, 4) for k, v in M["prop2_terms"].items()})
put("unit claim probability per half-year: max (all cases) / max without defect",
    {l: (round(v["all"][0], 4), v["all"][1], v["all"][2], round(v["without_defect"][0], 4), v["without_defect"][1],
         v["without_defect"][2]) for l, v in M["unit_claim_probability_max"].items()})
lines.append("--- robustness, 256 runs per law: 5 / 50 / 95 percentiles, share of runs with the median sign")
for l in LAWS:
    for c in ("FCR", "Arbitrage", "Combined", "FCR>Arbitrage@4", "Arbitrage>FCR@4", "Q0.9", "Defect-NoAction"):
        for t in ("age", "duty", "history", "plant"):
            a = np.array([x[c][f"gap_{t}"] for x in B[l]])
            if np.max(np.abs(a)) < 0.5:
                continue
            put(f"{l} {c} {t}", f"{np.percentile(a, 5):+.0f} / {np.median(a):+.0f} / {np.percentile(a, 95):+.0f}, "
                f"{100 * np.mean(np.sign(a) == np.sign(np.median(a))):.0f}%")
    q = np.array([x["Q0.9"]["rise_vs_combined"] for x in B[l]])
    put(f"{l} Q0.9 rise", f"{np.percentile(q, 5):.1f} / {np.median(q):.1f} / {np.percentile(q, 95):.1f}")
(RES / "numbers.txt").write_text("\n".join(lines) + "\n")
(RES / "numbers.json").write_text(json.dumps(out, indent=1, default=str))
print("\n".join(lines))
