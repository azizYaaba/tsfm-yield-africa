"""Horizon extension to h=4,5 (saturation check).

Same rules as run_horizon.py: context = years <= Y-h, >=8 observations,
observed outcome in Y; GBM refit per test year as a direct h-step
forecaster; Chronos-Bolt small AND base via native direct multi-step
decoding (step h of the median trajectory).

Appends h=4,5 rows to out/predictions_horizon.parquet (standard models) and
writes out/aaai_h45.json including bolt-base relMAE per horizon.

Run: python exp_aaai_h45.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import (GBM_CATS, GBM_XCOLS, MIN_HIST, OUT_DIR, TEST_YEARS,
                       SEED, build_features, load_series)

import torch
from chronos import BaseChronosPipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

HORIZONS = [4, 5]
series, country = load_series()
out = {}

hor = pd.read_parquet(OUT_DIR / "predictions_horizon.parquet")
hor = hor[~hor["h"].isin(HORIZONS)]  # idempotent re-runs

pipes = {
    "chronos": BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-small", device_map="cpu", dtype=torch.float32),
    "chronos_base": BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-base", device_map="cpu", dtype=torch.float32),
}

frames = []
for h in HORIZONS:
    points = []
    for k, (yrs, vals) in series.items():
        for Y in TEST_YEARS:
            if (yrs <= Y - h).sum() >= MIN_HIST and (yrs == Y).any():
                points.append((k, Y, float(vals[yrs == Y][0])))
    print(f"h={h}: {len(points)} test points", flush=True)

    rows = []
    for k, Y, y_true in points:
        yrs, vals = series[k]
        pv = vals[yrs <= Y - h]
        row = {"fnid": k[0], "product": k[1], "season_name": k[2],
               "country": country[k], "year": Y, "h": h, "y_true": y_true,
               "naive": pv[-1], "clim": pv.mean()}
        try:
            fit = SimpleExpSmoothing(pv, initialization_method="estimated").fit()
            row["ses"] = max(float(fit.forecast(h)[-1]), 0.0)
        except Exception:
            row["ses"] = row["clim"]
        rows.append(row)
    res = pd.DataFrame(rows)

    feat = build_features(series, country, horizon=h)
    preds = {}
    for Y in TEST_YEARS:
        tr, te = feat[feat["t"] < Y], feat[feat["t"] == Y]
        if te.empty:
            continue
        gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                            categorical_features=GBM_CATS,
                                            random_state=SEED)
        gbm.fit(tr[GBM_XCOLS], tr["y"])
        for r, v in zip(te.itertuples(index=False),
                        np.clip(gbm.predict(te[GBM_XCOLS]), 0, None)):
            preds[(r.fnid, r.product, r.season_name, r.t)] = v
    res["gbm"] = [preds.get((r.fnid, r.product, r.season_name, r.year), np.nan)
                  for r in res.itertuples()]

    ctxs = []
    for k, Y, _ in points:
        yrs, vals = series[k]
        m = yrs <= Y - h
        py, pv = yrs[m], vals[m]
        s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
        s.loc[py] = pv
        ctxs.append(torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32))

    for col, pipe in pipes.items():
        q50 = np.full(len(points), np.nan)
        for i in range(0, len(ctxs), 256):
            q, _ = pipe.predict_quantiles(ctxs[i:i + 256], prediction_length=h,
                                          quantile_levels=[0.5])
            q50[i:i + len(ctxs[i:i + 256])] = np.clip(q[:, h - 1, 0].numpy(), 0, None)
        if col == "chronos":
            res[col] = q50
        clim_abs = (res["clim"] - res["y_true"]).abs().sum()
        rel = float(np.nansum(np.abs(q50 - res["y_true"].to_numpy())) / clim_abs)
        out[f"relMAE_{col}_h{h}"] = round(rel, 4)
        print(f"{col} h={h}: {rel:.4f}", flush=True)

    for m in ["naive", "ses", "gbm"]:
        e = (res[m] - res["y_true"]).abs()
        out[f"relMAE_{m}_h{h}"] = round(float(
            e.sum() / (res["clim"] - res["y_true"]).abs().sum()), 4)
    out[f"n_h{h}"] = len(points)
    frames.append(res)

pd.concat([hor] + frames, ignore_index=True).to_parquet(
    OUT_DIR / "predictions_horizon.parquet", index=False)
with open(OUT_DIR / "aaai_h45.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
