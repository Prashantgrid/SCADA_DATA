"""Loss layer: claim sizes on the FFT grid, aggregation over claim units, common shock, CVaR, premium.

Section IV and Appendix A of the manuscript.  Money is in kEUR.

Aggregation.  Given the shock Z = z, the characteristic function of the plant loss in a period is
    phi_{L|z}(w) = prod_i [1 - z p_i + z p_i phi_i(w)]^n ,   n = 4 units per section,
where phi_i = sum_c w_ci sum_r tw_ir phi_{X_c,r} (expected-tier mixture weights tw).  Writing y_i = p_i (phi_i - 1), the log is
    log phi_{L|z} = sum_i n log(1 + z y_i) = sum_k z^k c_k ,  c_k = n (-1)^(k+1)/k sum_i y_i^k ,
a power series that converges geometrically because |z y_i| <= 2 z p_i << 1.  The coefficients c_k are
computed once per distribution; every shock node then costs one row of a matrix product, so all 1,000
nodes of Z (x 2 regimes) are used as in the manuscript.  The mixture over Z is taken in the frequency domain
(the inverse FFT is linear), followed by one inverse FFT.  For a one-year loss the coefficients of the two
periods are added before the mixture, which is exactly "two periods under a common annual shock".
"""
from dataclasses import dataclass
import numpy as np
from scipy import special, stats

from .params import Params


# ------------------------------------------------------------------------------------- grid
@dataclass
class Grid:
    n: int
    h: float            # kEUR

    @property
    def x(self):
        return np.arange(self.n) * self.h


def make_grid(params: Params) -> Grid:
    lp = params.loss
    span = lp.span_mult_site * params.plant.site_value_eur / 1e3
    return Grid(lp.fft_n, span / lp.fft_n)


# ------------------------------------------------------------------------------------- discretisation
def _disc_from_FG(F, G, grid: Grid):
    """Mean-preserving (linear-interpolation) discretisation of a non-negative continuous variable from its
    CDF F(x) and partial first moment G(x) = E[Y; Y <= x], evaluated at x_k = k h, k = 0..n."""
    h = grid.h
    xk = np.arange(grid.n + 1) * h
    Fk, Gk = F(xk), G(xk)
    dF = np.diff(Fk)               # interval k: [x_k, x_{k+1}]
    dG = np.diff(Gk)
    left = xk[:-1]
    right = xk[1:]
    to_right = (dG - left * dF) / h          # mass of interval k sent to its right end x_{k+1}
    to_left = (right * dF - dG) / h          # ... sent to its left end x_k
    pmf = np.zeros(grid.n + 1)
    pmf[:-1] += to_left
    pmf[1:] += to_right
    pmf[grid.n - 1] += pmf[grid.n] + (1.0 - Fk[-1])     # anything beyond the grid (negligible)
    return pmf[:grid.n]


def _point_mass(v, grid: Grid):
    pmf = np.zeros(grid.n)
    j = v / grid.h
    j0 = int(np.floor(j))
    f = j - j0
    pmf[j0] += 1 - f
    if f > 0:
        pmf[j0 + 1] += f
    return pmf


def beta_scaled_pmf(a, b, V, grid):
    F = lambda x: special.betainc(a, b, np.clip(x / V, 0, 1))
    G = lambda x: V * a / (a + b) * special.betainc(a + 1, b, np.clip(x / V, 0, 1))
    return _disc_from_FG(F, G, grid)


def lognormal_pmf(mu, sig, grid):
    def F(x):
        with np.errstate(divide="ignore"):
            return np.where(x > 0, stats.norm.cdf((np.log(np.maximum(x, 1e-300)) - mu) / sig), 0.0)

    def G(x):
        with np.errstate(divide="ignore"):
            return np.where(x > 0, np.exp(mu + sig ** 2 / 2) *
                            stats.norm.cdf((np.log(np.maximum(x, 1e-300)) - mu - sig ** 2) / sig), 0.0)
    return _disc_from_FG(F, G, grid)


@dataclass
class Severity:
    grid: Grid
    cf: np.ndarray       # (4 causes, 4 tiers, n//2+1) rfft of the claim-size pmf
    mean: np.ndarray     # (4, 4) analytic mean claim size (kEUR); with a deductible: mean of max(X - d, 0)
    pmf: np.ndarray      # (4, 4, n)
    p_pay: np.ndarray = None   # (4, 4) probability that a claim pays anything (1 without deductible)
    deductible: float = 0.0


def outage_lognormal(lp):
    s2 = np.log(1 + (lp.outage_sd_h / lp.outage_mean_h) ** 2)
    return np.log(lp.outage_mean_h) - s2 / 2, np.sqrt(s2)


def make_severity(params: Params, grid: Grid = None) -> Severity:
    """Claim size X = D V_c + B per cause and tier (Eq. severity, Appendix A)."""
    lp = params.loss
    grid = grid or make_grid(params)
    V = params.insured_values_keur()
    mu0, sig = outage_lognormal(lp)
    bi_rate = params.unit_power_mw * lp.revenue_eur_mwh / 1e3          # kEUR per outage hour
    F = grid.n // 2 + 1
    cf = np.zeros((4, 4, F), dtype=complex)
    pmf_all = np.zeros((4, 4, grid.n))
    mean = np.zeros((4, 4))
    beta_pmfs = [beta_scaled_pmf(lp.beta_a[c], lp.beta_b[c], V[c], grid) for c in range(4)]
    tot_pmfs = [_point_mass(V[c], grid) for c in range(4)]
    for r in range(4):
        scale = lp.tier_out_mult[r] * bi_rate
        b_pmf = lognormal_pmf(mu0 + np.log(scale), sig, grid)
        b_cf = np.fft.rfft(b_pmf)
        for c in range(4):
            pt = min(lp.p_tot0[c] * lp.tier_tot_mult[r], lp.p_tot_cap)
            d_pmf = pt * tot_pmfs[c] + (1 - pt) * beta_pmfs[c]
            cf[c, r] = np.fft.rfft(d_pmf) * b_cf
            pmf_all[c, r] = np.fft.irfft(cf[c, r], grid.n)
            mean[c, r] = (pt + (1 - pt) * lp.beta_a[c] / (lp.beta_a[c] + lp.beta_b[c])) * V[c] + \
                lp.tier_out_mult[r] * lp.outage_mean_h * bi_rate
    sev = Severity(grid, cf, mean, pmf_all, np.ones((4, 4)), 0.0)
    return apply_deductible(sev, lp.deductible_keur) if lp.deductible_keur > 0 else sev


def apply_deductible(sev: Severity, d: float) -> Severity:
    """Per-claim deductible on the combined claim of one unit: X' = max(X - d, 0), on the same grid.  Each grid
    value x_j is moved to max(x_j - d, 0) and split linearly between its two neighbouring grid points, so the
    grid mean of X' is exact for the discretized X.  A claim with X <= d pays nothing (mass at zero)."""
    if d <= 0:
        return sev
    g = sev.grid
    x = g.x
    xs = np.maximum(x - d, 0.0) / g.h
    j0 = np.minimum(np.floor(xs).astype(int), g.n - 1)
    f = xs - j0
    j1 = np.minimum(j0 + 1, g.n - 1)
    pmf = np.zeros_like(sev.pmf)
    cf = np.zeros_like(sev.cf)
    mean = np.zeros((4, 4))
    p_pay = np.zeros((4, 4))
    for c in range(4):
        for r in range(4):
            p = np.maximum(sev.pmf[c, r], 0.0)
            p = p / p.sum()
            out = np.zeros(g.n)
            np.add.at(out, j0, p * (1 - f))
            np.add.at(out, j1, p * f)
            pmf[c, r] = out
            cf[c, r] = np.fft.rfft(out)
            mean[c, r] = float(np.sum(x * out))
            p_pay[c, r] = float(p[x > d].sum())
    return Severity(g, cf, mean, pmf, p_pay, float(d))


# ------------------------------------------------------------------------------------- common shock
@dataclass
class Shock:
    z: np.ndarray
    w: np.ndarray

    @property
    def mean(self):
        return float(np.sum(self.z * self.w))


def make_shock(params: Params, n_nodes=None, method="quantile") -> Shock:
    """Z = Y * (1.75 with prob. 0.01, else 1), Y lognormal with mean 1 and log-sd 0.12.
    'quantile': n equiprobable quantile mid-points of Y (manuscript: 1,000 nodes), rescaled so their mean is
    exactly 1.  'gauss': Gauss-Hermite nodes (used only to cross-check the quadrature in the tests)."""
    lp = params.loss
    n = n_nodes or lp.shock_nodes
    s = lp.shock_sigma
    if method == "quantile":
        u = (np.arange(n) + 0.5) / n
        y = np.exp(-s ** 2 / 2 + s * stats.norm.ppf(u))
        y = y / y.mean()
        wy = np.full(n, 1.0 / n)
    else:
        xg, wg = np.polynomial.hermite_e.hermegauss(n)
        y = np.exp(-s ** 2 / 2 + s * xg)
        wy = wg / wg.sum()
    p = lp.shock_stress_p
    z = np.concatenate([y, lp.shock_stress_mult * y])
    w = np.concatenate([(1 - p) * wy, p * wy])
    return Shock(z, w)


# ------------------------------------------------------------------------------------- aggregation
def section_cf(w, tier_w, sev: Severity):
    """phi_i(omega) = sum_c w_ci sum_r tier_w_ir phi_{X_c,r}(omega); w (4, S), tier_w (S, 4) -> (S, F).
    tier_w are the expected-tier mixture weights (hazards.tier_weights)."""
    coef = (w.T[:, :, None] * tier_w[:, None, :]).reshape(w.shape[1], -1)     # (S, 4 causes x 4 tiers)
    return coef @ sev.cf.reshape(-1, sev.cf.shape[-1])


def log_coeffs(p_u, cf_sec, n_units, zmax, tol=1e-17, kmax=80):
    """Power-series coefficients c_k(omega) of log phi_{L|z} in z (see module docstring)."""
    y = p_u[:, None] * (cf_sec - 1.0)
    bound = zmax * 2.0 * float(np.max(p_u))
    if bound >= 0.7:
        raise ValueError("shock times claim probability too large for the series; use direct evaluation")
    K = 1
    while bound ** (K + 1) / (K + 1) * n_units * len(p_u) > tol and K < kmax:
        K += 1
    C = np.empty((K, y.shape[1]), dtype=complex)
    pw = y.copy()
    for k in range(1, K + 1):
        C[k - 1] = n_units * ((-1.0) ** (k + 1) / k) * pw.sum(axis=0)
        if k < K:
            pw *= y
    return C


def mix_over_shock(C, shock: Shock, n, chunk=500):
    """E_Z[ exp( sum_k Z^k c_k ) ] in the frequency domain, then one inverse FFT -> pmf on the grid."""
    K = C.shape[0]
    phi = np.zeros(C.shape[1], dtype=complex)
    for s0 in range(0, len(shock.z), chunk):
        z = shock.z[s0:s0 + chunk]
        Zp = z[:, None] ** np.arange(1, K + 1)[None, :]
        phi += shock.w[s0:s0 + chunk] @ np.exp(Zp @ C)
    return np.fft.irfft(phi, n)


def aggregate_direct(p_u, cf_sec, n_units, shock: Shock, n):
    """Reference implementation without the series (slow): product over sections for every node."""
    phi = np.zeros(cf_sec.shape[1], dtype=complex)
    for z, w in zip(shock.z, shock.w):
        pz = np.minimum(z * p_u, 1.0)[:, None]
        phi += w * np.prod((1.0 - pz + pz * cf_sec) ** n_units, axis=0)
    return np.fft.irfft(phi, n)


# ------------------------------------------------------------------------------------- risk measures
@dataclass
class Risk:
    EL: float
    VaR: float
    CVaR: float
    premium: float
    var: float = 0.0     # variance of the loss


def cvar_discrete(x, pmf, alpha):
    """VaR and CVaR on a discrete grid (Appendix A):
    R = ( E[L 1{L > VaR}] + VaR (F(VaR) - alpha) ) / (1 - alpha)."""
    p = np.maximum(pmf, 0.0)
    Fc = np.cumsum(p)
    j = int(np.searchsorted(Fc, alpha - 1e-13))
    var = x[j]
    tail = np.sum(x[j + 1:] * p[j + 1:])
    return var, (tail + var * (Fc[j] - alpha)) / (1.0 - alpha)


def premium(EL, R, lp):
    return (1 + lp.expense) * EL + lp.lam * (R - EL)


def risk_from_pmf(pmf, grid: Grid, params: Params) -> Risk:
    lp = params.loss
    x = grid.x
    EL = float(np.sum(x * pmf))
    VaR, R = cvar_discrete(x, pmf, lp.alpha_cvar)
    variance = float(np.sum((x - EL) ** 2 * pmf))
    return Risk(EL, float(VaR), float(R), float(premium(EL, R, lp)), variance)


def analytic_el(p_u, w, tier_w, sev: Severity, n_units, shock_mean):
    """E[L] = E[Z] sum_i n p_u,i sum_c w_ci sum_r tier_w_ir E[X_c,r] (valid while z p_u < 1 at every node)."""
    mX = np.einsum("cs,sr,cr->s", w, tier_w, sev.mean)
    return float(shock_mean * n_units * np.sum(p_u * mX))
