"""Stage 9: sensitivity to the reference level of the condition factor (A = 1 at the fleet median).

The tariff sets A = 1 at the median damage rate of the measured fleet. If the stress of the class reference unit
differs from that median, every unit's true stress relative to the class is s * A_k, with s = (fleet median) /
(class reference). Because wear-out is Weibull, H_w(s v) = s^kappa H_w(v), so the shift multiplies the thermally driven
wear-out term by s^kappa. Two questions:
  (a) misspecified reference: the DT tariff keeps A_k (median reference) while losses follow s * A_k; how much
      allocation error does that cost, against class rating and the GLM plans?
  (b) equivalence: the shifted model equals the unshifted model with (psi', rho_w') given below, up to the premium
      level, which the class calibration fixes. Checked numerically; both lie inside the priors of the uncertainty
      analysis for the shifts tested, where the DT tariff also keeps its central calibration.
Reference levels: 0.8, 0.9, 1.1 and 1.2 times the fleet median (s = 1/level).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import climate as CL
import comparators as CMP
import config as C
import pipeline as PL
import scada

OUT = scada.ROOT / "out"
CA = np.load(OUT / "central_arrays.npz")
CJ = json.loads((OUT / "central.json").read_text())
st = PL.load_stress(OUT)
cp0 = PL.central_params()
w, rp, cp, pol = cp0["w"], cp0["rp"], cp0["cp"], cp0["pol"]
Am = st.A(cp0["mp"], cp0["r"], st.scen)
fleet = {k: CA[k] for k in ("parent", "plant", "dth", "dbe", "dbe_a", "anom", "e_day")}
par = fleet["parent"]
n = len(par)
Amech = PL.emulate(Am, fleet, "base")
A_f = Amech @ w
A_na = PL.emulate(Am, fleet, "base", -fleet["dbe_a"]) @ w
assert np.allclose(A_f, CA["A_f"]) and np.allclose(A_na, CA["A_na"])
LEV = C.CLIMATE["levels"]
E_r, Dh, dTH = C.CLIMATE["E_r"][0], C.CLIMATE["D"][0], C.CLIMATE["dT_H0"][0]
LR = CL.log_ratio_curves(Am)
RC = CL.random_curves(st, E_r)
fac0 = CL.year_factors(Amech, w, par, LR, RC, LEV["today"], Dh, dTH)
p0 = CL.heat_prob(LEV["today"])


def lam(scale, rpx):
    ln, lh = CL.year_lams(scale * A_f, scale * A_na, fac0, p0, rpx, 0, fac0, p0)
    return (1 - p0) * ln + p0 * lh


lam_f = lam(1.0, rp)
assert np.allclose(lam_f, CA["lam_f"])
mbar = CJ["pricing"]["mbar"]
sev = PL.sev_params(cp, pol)
m_ins = PL.expected_loss(np.ones(n), fleet["e_day"], sev)["per_event"]["ins"]
pi = CA["pi"]
assert np.allclose(pi, lam_f * mbar * m_ins)

# rating plans
Tn = CA["T_twin"] / CA["T_twin"].mean()                       # DT relativity with twin estimation noise
le = np.log(fleet["e_day"])
TA = np.load(OUT / "thermal_arrays.npz", allow_pickle=True)
Tm = np.nanmean(np.where(TA["mask"], TA["Tv"], np.nan), axis=0)
Fm = np.nanmean(np.where(TA["mask"], TA["F"], np.nan), axis=0)
Tbar = Tm[par] + fleet["dth"] + (fleet["dbe"] + fleet["dbe_a"]) * Fm[par]
Xpt = np.column_stack([np.ones(n), le, Tbar])


def fit_y3(y):
    return np.exp(np.polyval(np.polyfit(le, np.log(y), 3), le))


def fit_pt(y):
    return np.exp(Xpt @ np.linalg.lstsq(Xpt, np.log(y), rcond=None)[0])


ALPHA = np.round(np.arange(0.0, 1.0001, 0.05), 2)
psi, rho, kap = rp["psi"], rp["rho_w"], rp["kappa"]
p9010 = lambda x: float(np.quantile(x, 0.9) / np.quantile(x, 0.1))
res = dict(note=__doc__.strip().splitlines()[0], kappa=kap, psi=psi, rho_w=rho,
           priors=dict(psi=list(C.RELIAB["psi"][1][1:]), rho_w=list(C.RELIAB["rho_w"][1][1:])), levels={})
for level in (0.8, 0.9, 1.0, 1.1, 1.2):
    s = 1.0 / level
    true = lam(s, rp) * mbar * m_ins
    # equivalent parameters without a shift
    m = (1 - psi) + psi * s ** kap
    psi_e = psi * s ** kap / m
    rho_e = rho * m / (1 - rho + rho * m)
    rp_e = dict(rp, psi=psi_e, rho_w=rho_e)
    true_e = lam(1.0, rp_e) * mbar * m_ins
    eq_err = float(np.max(np.abs(true / true.mean() - true_e / true_e.mean())))
    E = np.array([CMP.metrics(1 + a * (Tn - 1), true)["misalloc"] for a in ALPHA])
    res["levels"][str(level)] = dict(
        s=s, psi_equiv=psi_e, rho_w_equiv=rho_e, equivalence_max_abs_diff=eq_err,
        premium_p90_p10=p9010(true),
        dt_full=float(E[-1]), dt_alpha055=float(E[ALPHA.tolist().index(0.55)]),
        dt_best=float(E.min()), dt_best_alpha=float(ALPHA[np.argmin(E)]), class_rate=float(E[0]),
        glm_energy_central=CMP.metrics(CA["T_yield"], true)["misalloc"],
        glm_flex_central=CMP.metrics(fit_y3(pi), true)["misalloc"],
        glm_temp_central=CMP.metrics(fit_pt(pi), true)["misalloc"],
        glm_flex_refit=CMP.metrics(fit_y3(true), true)["misalloc"],
        glm_temp_refit=CMP.metrics(fit_pt(true), true)["misalloc"])
# range of reference levels whose equivalent (psi', rho_w') stays inside the uniform priors
lv = np.linspace(0.3, 2.5, 2201)
ok = []
for level in lv:
    s = 1 / level
    m = (1 - psi) + psi * s ** kap
    pe, re_ = psi * s ** kap / m, rho * m / (1 - rho + rho * m)
    ok.append(C.RELIAB["psi"][1][1] <= pe <= C.RELIAB["psi"][1][2] and C.RELIAB["rho_w"][1][1] <= re_ <= C.RELIAB["rho_w"][1][2])
ok = np.array(ok)
res["levels_inside_priors"] = [float(lv[ok].min()), float(lv[ok].max())]
# minimax-regret weight when the +/-20% shifts are added to the eight risk-generating processes of stage 7
Z = np.load(OUT / "dynamic_arrays.npz")
cv = {k[5:]: Z[k] for k in Z.files if k.startswith("cred_")}
assert np.allclose(Z["alpha"], ALPHA)
for level in (0.8, 1.2):
    true = lam(1.0 / level, rp) * mbar * m_ins
    cv[f"reference_{level}"] = np.array([CMP.metrics(1 + a * (Tn - 1), true)["misalloc"] for a in ALPHA])


def mmr(curves):
    env = np.array([v - v.min() for v in curves.values()]).max(axis=0)
    return float(ALPHA[np.argmin(env)]), float(env.min())


res["minimax_regret_ten_processes"] = dict(alpha=mmr(cv)[0], max_regret=mmr(cv)[1],
                                           leave_one_out=sorted({mmr({k: v for k, v in cv.items() if k != d})[0]
                                                                 for d in cv}))
(OUT / "reference.json").write_text(json.dumps(res, indent=1))
print("ten processes:", res["minimax_regret_ten_processes"])
for k, v in res["levels"].items():
    print(k, {a: round(b, 4) for a, b in v.items()})
print("reference levels inside the priors:", res["levels_inside_priors"])
