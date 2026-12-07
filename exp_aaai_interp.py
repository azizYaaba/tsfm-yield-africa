"""Interpolation-asymmetry ablation (confound check).

34% of TSFM contexts contain linearly interpolated interior gaps while local
baselines see observed values only. Two-sided ablation on the SAME test
points:
  1. chronos_base_nan: bolt-base with raw gaps as NaN (no interpolation);
  2. theta_interp / ses_interp: the two best local baselines refit on the
     interpolated annual grid instead of observed values.
Comparisons are reported on ALL points and on the gap-affected subset.

Writes out/aaai_interp.json.
Run: python exp_aaai_interp.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import KEY, OUT_DIR, SEED, load_series, test_points

import torch
from chronos import BaseChronosPipeline
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, _ = load_series()
points = test_points(series)
assert len(points) == len(res)
clim_abs = (res["clim"] - res["y_true"]).abs()
out = {}

def grids(k, Y):
    yrs, vals = series[k]
    m = yrs < Y
    py, pv = yrs[m], vals[m]
    grid = np.arange(py[0], py[-1] + 1)
    s = pd.Series(np.nan, index=grid)
    s.loc[py] = pv
    return s.to_numpy(dtype=np.float32), s.interpolate().to_numpy(dtype=np.float32)

has_gap = np.array([np.isnan(grids(k, Y)[0]).any() for k, Y, _ in points])
out["gap_points"] = int(has_gap.sum())

# ---- 1. bolt-base on NaN contexts
pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base",
                                           device_map="cpu", dtype=torch.float32)
pred_nan = np.full(len(points), np.nan)
ctxs = [torch.tensor(grids(k, Y)[0]) for k, Y, _ in points]
for i in range(0, len(ctxs), 256):
    q, _ = pipe.predict_quantiles(ctxs[i:i+256], prediction_length=1,
                                  quantile_levels=[0.5])
    pred_nan[i:i+len(ctxs[i:i+256])] = np.clip(q[:, 0, 0].numpy(), 0, None)
res["chronos_base_nan"] = pred_nan
print("bolt-base NaN pass done", flush=True)

# ---- 2. Theta / SES on interpolated grids
theta_i = np.full(len(points), np.nan)
ses_i = np.full(len(points), np.nan)
for i, (k, Y, _) in enumerate(points):
    _, interp = grids(k, Y)
    try:
        theta_i[i] = max(float(ThetaModel(interp.astype(float), period=1,
                                          deseasonalize=False).fit()
                               .forecast(1).iloc[0]), 0.0)
    except Exception:
        theta_i[i] = interp.mean()
    try:
        ses_i[i] = max(float(SimpleExpSmoothing(interp.astype(float),
                                                initialization_method="estimated")
                             .fit().forecast(1)[0]), 0.0)
    except Exception:
        ses_i[i] = interp.mean()
res["theta_interp"] = theta_i
res["ses_interp"] = ses_i
print("interpolated baselines done", flush=True)

def rel(m, mask=None):
    mask = np.ones(len(res), bool) if mask is None else mask
    e = (res[m] - res["y_true"]).abs()[mask]
    return round(float(e.sum() / clim_abs[mask].sum()), 4)

def block_p(a, b, mask=None):
    mask = np.ones(len(res), bool) if mask is None else mask
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())[mask]
    cl = res[KEY].astype(str).agg("|".join, axis=1)[mask]
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return round(float((boots >= 0).mean()), 4)

for label, mask in [("all", None), ("gap_subset", has_gap)]:
    out[f"{label}_chronos_base_interp"] = rel("chronos_base", mask)
    out[f"{label}_chronos_base_nan"] = rel("chronos_base_nan", mask)
    out[f"{label}_theta_obs"] = rel("theta", mask)
    out[f"{label}_theta_interp"] = rel("theta_interp", mask)
    out[f"{label}_ses_obs"] = rel("ses", mask)
    out[f"{label}_ses_interp"] = rel("ses_interp", mask)
out["p_base_nan_vs_theta_obs"] = block_p("chronos_base_nan", "theta")
out["p_base_nan_worse_than_base_interp"] = block_p("chronos_base_nan", "chronos_base")

res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)
with open(OUT_DIR / "aaai_interp.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
