"""Stage 8: post-hoc summaries of stored results (Sections 4.2, 5.3 and 5.7 of the manuscript). No new simulation.

1. Premium decomposition at the central model: mean pure premium split into property damage (PD) and business
   interruption (BI); mean failure intensity, serial-defect loading and insured loss per failure.
2. Source of differentiation: P90/P10 of the pure premium with each unit's own generation and with BI evaluated at
   the portfolio-mean generation (equal generation); share of the variance of log failure intensity explained by
   log daily energy (linear and cubic fits).
3. Paired comparison of the DT tariff with each benchmark across the 2,000 parameter scenarios (stage 4).
4. Credibility weight: maximum regret over all eight risk-generating processes, and the minimax-regret weight when
   any one process is left out (stage 7).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import insurance as INS
import pipeline as PL

OUT = Path(__file__).resolve().parents[1] / "out"
res = {}

# ---------------------------------------------------------------- 1-2. premium decomposition, source of differentiation
P = PL.central_params()
sev = PL.sev_params(P["cp"], P["pol"])
d = np.load(OUT / "central_arrays.npz")
lam, e, pi = d["lam_f"], d["e_day"], d["pi"]
mbar = 1.0 + P["sp"]["p_E"] * (P["sp"]["k_E"] - 1.0)


def moments(e_day):
    return INS.event_moments(sev["pd"], sev["dt_mean"], sev["dt_cv"], sev["cls_p"], sev["ded"], sev["wait"], e_day,
                             sev["price"], sev.get("limit", np.inf), sev.get("bi_period", np.inf))


m = moments(e)
assert np.allclose(mbar * lam * m["ins"], pi), "pure premium not reproduced"
pd_part, bi_part = float((mbar * lam * m["ins_pd"]).mean()), float((mbar * lam * m["ins_bi"]).mean())
res["premium_decomposition"] = dict(
    pure_mean=float(pi.mean()), pd_part=pd_part, bi_part=bi_part, bi_share=bi_part / float(pi.mean()),
    lam_mean=float(lam.mean()), mbar=mbar, events_per_year=float(mbar * lam.sum()),
    ins_pd_per_failure=float(m["ins_pd"]), ins_bi_per_failure_mean=float(m["ins_bi"].mean()),
    ins_per_failure_mean=float(m["ins"].mean()))

q = lambda x: float(np.quantile(x, 0.9) / np.quantile(x, 0.1))
pi_eq = mbar * lam * moments(np.full_like(e, e.mean()))["ins"]
X, y = np.log(e) - np.log(e).mean(), np.log(lam)
r2 = {}
for deg in (1, 3):
    V = np.vander(X, deg + 1)
    r = y - V @ np.linalg.lstsq(V, y, rcond=None)[0]
    r2[f"deg{deg}"] = float(1 - r.var() / y.var())
res["differentiation"] = dict(p90_p10_pure=q(pi), p90_p10_equal_generation=q(pi_eq), p90_p10_frequency=q(lam),
                              p90_p10_severity=q(m["ins"]), r2_loglam_on_logE=r2)

# ---------------------------------------------------------------- 3. paired DT vs benchmarks over the PSA scenarios
df = pd.read_csv(OUT / "psa_draws.csv")
names = dict(mis_yield3="GLM flexible energy", mis_prodtemp="GLM energy + temperature", mis_yield="GLM energy",
             mis_age="class rate", mis_exp5="experience rating")
paired = {}
for c, lab in names.items():
    dd = (df[c] - df["mis_twin"]) * 100
    paired[lab] = dict(median_other=float(df[c].median() * 100), median_dt=float(df["mis_twin"].median() * 100),
                       diff_median_pp=float(dd.median()), diff_p05_pp=float(dd.quantile(0.05)),
                       diff_p95_pp=float(dd.quantile(0.95)), share_dt_better=float((dd > 0).mean()),
                       rel_reduction_median=float(((df[c] - df["mis_twin"]) / df[c]).median()))
res["paired_dt_vs_benchmarks"] = dict(n_scenarios=int(len(df)), by_benchmark=paired)

# ---------------------------------------------------------------- 4. maximum regret and leave-one-out weights
cj = json.loads((OUT / "dynamic.json").read_text())["credibility"]
a = np.array(cj["alpha"])
E = {k: np.array(v) for k, v in cj["error"].items()}
R = {k: v - v.min() for k, v in E.items()}
mr = np.max(list(R.values()), axis=0)
loo = {}
for k in E:
    mk = np.max([R[j] for j in E if j != k], axis=0)
    loo[k] = dict(alpha=float(a[mk.argmin()]), max_regret=float(mk.min()))
res["credibility"] = dict(alpha=a.tolist(), max_regret=mr.round(6).tolist(), alpha_minimax=float(a[mr.argmin()]),
                          max_regret_min=float(mr.min()), leave_one_out=loo,
                          alpha_range_leave_one_out=[min(v["alpha"] for v in loo.values()),
                                                     max(v["alpha"] for v in loo.values())])

(OUT / "posthoc.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
