"""Stage 1: identify and validate the thermal digital twin from SCADA."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scada
import thermal

OUT = scada.ROOT / "out"
OUT.mkdir(exist_ok=True)

d = scada.load()
T = scada.panel(d, "T")
idx = T.index
P = scada.panel(d, "P", idx)
Q = scada.panel(d, "Q", idx)
St = scada.panel(d, "Status", idx)
SN = list(T.columns)
Tv = T.values
on = St.isin(scada.ON_GRID).values & (P.fillna(0).values > 2)

# ---- loss model (fleet), then loss panel (reactive-only operation uses the loss model)
on_rows = d[d.Status.isin(scada.ON_GRID) & (d.P > 2) & (d.Pdc > 0)]
c_loss, r2_loss = thermal.fit_loss_model(on_rows.S.values, (on_rows.Pdc - on_rows.P).values)
L, qop = scada.loss_panel(d, idx, c_loss)
mask = ~np.isnan(Tv) & on
days = np.array((idx.normalize() - idx.normalize().min()).days, float)

# ---- tau by time-blocked CV
tau, cv = thermal.select_tau(Tv, L, mask, days)
F = thermal.lowpass(L, tau)

# ---- final fit on all on-grid minutes
al, th, be = thermal.fit_als(Tv, F, mask)
full_ev = thermal.evaluate(Tv, F, th, be, mask)

# ---- chronological hold-out: train on first 2/3 of days, test on last 1/3
cut = np.quantile(np.unique(days), 2 / 3)
train, test = mask & (days <= cut)[:, None], mask & (days > cut)[:, None]
train_end = idx[np.flatnonzero(days <= cut)[-1]]
train_rows = on_rows[on_rows.Time <= train_end]
c_val, r2_val = thermal.fit_loss_model(train_rows.S.values, (train_rows.Pdc - train_rows.P).values)
L_val, _ = scada.loss_panel(d, idx, c_val)
sel_train = days <= cut
tau_val, cv_val = thermal.select_tau(Tv[sel_train], L_val[sel_train], mask[sel_train], days[sel_train])
F_val = thermal.lowpass(L_val, tau_val)
_, th_tr, be_tr = thermal.fit_als(Tv, F_val, train)
ev_test = thermal.evaluate(Tv, F_val, th_tr, be_tr, test)
# naive benchmark: common driver + unit offset only (no load term)
_, th0, _ = thermal.fit_als(Tv, np.zeros_like(F), train)
ev_naive = thermal.evaluate(Tv, np.zeros_like(F), th0, np.zeros_like(be), test)
# same metrics without the unit later flagged by the drift monitor (reported separately)
worst = int(np.argmax(ev_test["rmse_units"]))
keep = np.ones(len(SN), bool); keep[worst] = False
e_t, e_n = ev_test["err"][:, keep], ev_naive["err"][:, keep]
rmse_excl = float(np.sqrt(np.nanmean(e_t ** 2))); rmse_naive_excl = float(np.sqrt(np.nanmean(e_n ** 2)))


res = dict(
    tau_min=int(tau), cv_rmse={str(k): v for k, v in cv.items()},
    theta=dict(zip(SN, th.round(4).tolist())), beta=dict(zip(SN, be.round(4).tolist())),
    theta_sd=float(th.std(ddof=1)), beta_median=float(np.median(be)), beta_iqr=[float(np.quantile(be, .25)), float(np.quantile(be, .75))],
    fit_rmse_all=full_ev["rmse"], fit_mae_all=full_ev["mae"], n_fit_minutes=int(mask.sum()),
    holdout=dict(cut_day=float(cut), tau_min=int(tau_val), cv_rmse=cv_val, loss_coefficients=c_val.tolist(), rmse=ev_test["rmse"], mae=ev_test["mae"], naive_rmse=ev_naive["rmse"], naive_mae=ev_naive["mae"],
                 worst_unit=SN[worst], rmse_excl_worst=rmse_excl, naive_rmse_excl_worst=rmse_naive_excl,
                 rmse_units=dict(zip(SN, np.round(ev_test["rmse_units"], 3).tolist())),
                 bias_units=dict(zip(SN, np.round(ev_test["bias_units"], 3).tolist()))),
    loss_model=dict(c=c_loss.tolist(), r2=r2_loss),
    ref_unit_by_beta=SN[int(np.argsort(be)[len(be) // 2])],
)
(OUT / "thermal.json").write_text(json.dumps(res, indent=1))
# arrays for figures
np.savez_compressed(OUT / "thermal_arrays.npz", time=idx.values.astype("datetime64[m]").astype(np.int64),
                    Tv=Tv, pred_test=ev_test["pred"], test=test, F=F, F_validation=F_val, L=L, al=al, th=th, be=be, mask=mask, SN=np.array(SN))
print(json.dumps({k: v for k, v in res.items() if k not in ("theta", "beta")}, indent=1)[:2500])
