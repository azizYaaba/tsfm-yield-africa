"""Additional baselines and robustness checks, all on the frozen protocol:

1. Trend-capable local baselines: Theta, damped-trend Holt, RW-with-drift.
2. Alternative aggregation: MASE (per-point scaled by in-sample naive MAE).
3. Robustness of the headline tests: year-block and country x year-block
   bootstraps + Holm correction over the three headline comparisons.
4. Bad-year detection for chronos-bolt-base + series-block bootstrap CIs on
   AUC differences.
5. Chronos-bolt-base at horizons 2 and 3 (native direct multi-step decoding).

Writes out/revision_extras.json and updated out/predictions_all.parquet
(new baseline columns theta, holt_damped, rwd).
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import KEY, MIN_HIST, OUT_DIR, QUANTILES, SEED, TEST_YEARS, load_series, test_points

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, country = load_series()
points = test_points(series)
assert len(points) == len(res)
y = res["y_true"].to_numpy()
out = {}

# ---------------------------------------------------------------- 1. trend baselines
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import Holt

theta = np.full(len(points), np.nan)
holt = np.full(len(points), np.nan)
rwd = np.full(len(points), np.nan)
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    pv = vals[yrs < Y]
    rwd[i] = max(pv[-1] + np.diff(pv).mean(), 0.0)
    try:
        f = ThetaModel(pv, period=1, deseasonalize=False).fit()
        theta[i] = max(float(f.forecast(1).iloc[0]), 0.0)
    except Exception:
        theta[i] = pv.mean()
    try:
        f = Holt(pv, damped_trend=True, initialization_method="estimated").fit()
        holt[i] = max(float(f.forecast(1)[0]), 0.0)
    except Exception:
        holt[i] = pv.mean()
res["theta"], res["holt_damped"], res["rwd"] = theta, holt, rwd
clim_abs = (res["clim"] - res["y_true"]).abs()
for m in ["theta", "holt_damped", "rwd", "ses", "gbm", "chronos", "chronos_base"]:
    e = (res[m] - res["y_true"]).abs()
    out[f"relMAE_{m}"] = float(e.sum() / clim_abs.sum())
print("trend baselines:", {k: round(v, 4) for k, v in out.items()}, flush=True)

# ---------------------------------------------------------------- 2. MASE
scale = np.full(len(points), np.nan)
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    pv = vals[yrs < Y]
    scale[i] = np.abs(np.diff(pv)).mean()
scale = np.where(scale < 1e-9, np.nan, scale)
for m in ["clim", "naive", "ses", "gbm", "theta", "holt_damped",
          "chronos", "chronos_base", "moirai2_small", "timesfm25"]:
    mase = ((res[m] - res["y_true"]).abs() / scale)
    out[f"MASE_{m}"] = float(np.nanmean(mase))
print("MASE done", flush=True)

# ---------------------------------------------------------------- 3. blocked bootstraps + Holm
def block_p(a, b, cluster_cols):
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    cl = res[cluster_cols].astype(str).agg("|".join, axis=1)
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return float((boots >= 0).mean())

HEAD = ["chronos_base", "moirai2_small", "timesfm25"]
for a in HEAD + ["holt_damped", "theta"]:
    out[f"p_series_{a}_vs_gbm"] = block_p(a, "gbm", KEY)
    out[f"p_year_{a}_vs_gbm"] = block_p(a, "gbm", ["year"])
    out[f"p_cty_year_{a}_vs_gbm"] = block_p(a, "gbm", ["country", "year"])
    # and vs the strongest new local baseline
    out[f"p_series_{a}_vs_holt"] = block_p(a, "holt_damped", KEY)
ps = sorted((out[f"p_series_{a}_vs_gbm"], a) for a in HEAD)
holm = []
for rank, (p, a) in enumerate(ps):
    holm.append((a, p, min(p * (len(ps) - rank), 1.0)))
out["holm_series_vs_gbm"] = holm
print("bootstraps done", flush=True)

# ---------------------------------------------------------------- 4. bad-year for base + AUC CIs
from sklearn.metrics import roc_auc_score

thr = np.empty(len(points))
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    thr[i] = np.percentile(vals[yrs < Y], 20)
bad = (y < thr).astype(int)
qs = np.asarray(QUANTILES)

def pbad(prefix):
    F = np.sort(res[[f"{prefix}_q{int(q*100)}" for q in QUANTILES]].to_numpy(), axis=1)
    return np.array([np.interp(thr[i], F[i], qs, left=0.05, right=0.95)
                     for i in range(len(F))])

pb = {m: pbad(m) for m in ["ses", "gbm", "chronos", "chronos_base"]}
for m, p in pb.items():
    out[f"AUC_{m}"] = float(roc_auc_score(bad, p))

def auc_diff_ci(a, b, n_boot=2000):
    rng = np.random.default_rng(SEED)
    keys = res[KEY].astype(str).agg("|".join, axis=1).to_numpy()
    uniq = np.unique(keys)
    idx_by = {u: np.where(keys == u)[0] for u in uniq}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq))
        idx = np.concatenate([idx_by[u] for u in pick])
        if bad[idx].min() == bad[idx].max():
            continue
        diffs.append(roc_auc_score(bad[idx], pb[a][idx]) -
                     roc_auc_score(bad[idx], pb[b][idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), float((np.array(diffs) <= 0).mean())

for b in ["ses", "gbm"]:
    lo, hi, p = auc_diff_ci("chronos", b)
    out[f"AUCdiff_chronos_vs_{b}"] = {"lo": lo, "hi": hi, "p_onesided": p}
print("bad-year done", flush=True)

# ---------------------------------------------------------------- 5. bolt-base horizons
import torch
from chronos import BaseChronosPipeline

pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base",
                                           device_map="cpu", dtype=torch.float32)
hor = pd.read_parquet(OUT_DIR / "predictions_horizon.parquet")
for h in [2, 3]:
    pts = [(k, Y) for k, (yrs, vals) in series.items() for Y in TEST_YEARS
           if (yrs <= Y - h).sum() >= MIN_HIST and (yrs == Y).any()]
    preds = {}
    for i in range(0, len(pts), 256):
        chunk = pts[i:i + 256]
        ctx = []
        for k, Y in chunk:
            yrs, vals = series[k]
            m = yrs <= Y - h
            py, pv = yrs[m], vals[m]
            s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
            s.loc[py] = pv
            ctx.append(torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32))
        q, _ = pipe.predict_quantiles(context=ctx, prediction_length=h,
                                      quantile_levels=[0.5])
        for (k, Y), v in zip(chunk, np.clip(q[:, h - 1, 0].numpy(), 0, None)):
            preds[(k[0], k[1], k[2], Y)] = float(v)
    sub = hor[hor["h"] == h]
    pv = np.array([preds.get((r.fnid, r.product, r.season_name, r.year), np.nan)
                   for r in sub.itertuples()])
    e = np.abs(pv - sub["y_true"].to_numpy())
    out[f"relMAE_base_h{h}"] = float(np.nansum(e) /
                                     (sub["clim"] - sub["y_true"]).abs().sum())
    print(f"bolt-base h={h}: relMAE {out[f'relMAE_base_h{h}']:.4f}", flush=True)

res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)
with open(OUT_DIR / "revision_extras.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
