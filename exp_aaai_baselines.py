"""Additional baselines:

A. Auto-selected classical baselines on the frozen protocol via statsforecast:
   AutoETS, AutoARIMA, AutoTheta (season_length=1, annual). Interior gaps are
   linearly interpolated (same treatment as TSFM contexts — this also makes
   the preprocessing symmetric for these models).
B. Tuned global GBM: hyperparameter search validated on pre-test years
   (rolling origin 2015-2018), best config re-run on the frozen protocol.

Adds columns autoets/autoarima/autotheta/gbm_tuned to predictions_all.parquet
and writes out/aaai_baselines.json.

Run: python exp_aaai_baselines.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import (GBM_CATS, GBM_XCOLS, KEY, OUT_DIR, SEED, TEST_YEARS,
                       build_features, load_series, test_points)

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, country = load_series()
points = test_points(series)
assert len(points) == len(res)
clim_abs = (res["clim"] - res["y_true"]).abs()
out = {}

# ---------------------------------------------------------------- A. statsforecast
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, AutoTheta

MODELS = [AutoETS(season_length=1), AutoARIMA(season_length=1),
          AutoTheta(season_length=1)]
COLS = {"AutoETS": "autoets", "AutoARIMA": "autoarima", "AutoTheta": "autotheta"}

for c in COLS.values():
    res[c] = np.nan

for Y in TEST_YEARS:
    # eligible series for this test year, contexts interpolated to annual grid
    rows = []
    keep = []
    for i, (k, yy, _) in enumerate(points):
        if yy != Y:
            continue
        yrs, vals = series[k]
        m = yrs < Y
        py, pv = yrs[m], vals[m]
        grid = np.arange(py[0], py[-1] + 1)
        s = pd.Series(np.nan, index=grid)
        s.loc[py] = pv
        s = s.interpolate()
        uid = "|".join(k)
        rows.append(pd.DataFrame({
            "unique_id": uid,
            "ds": pd.to_datetime([f"{int(t)}-12-31" for t in grid]),
            "y": s.to_numpy()}))
        keep.append((i, uid))
    long = pd.concat(rows, ignore_index=True)
    sf = StatsForecast(models=MODELS, freq="YE", n_jobs=1)
    fc = sf.forecast(df=long, h=1).set_index("unique_id")
    for i, uid in keep:
        for name, c in COLS.items():
            res.loc[res.index[i], c] = max(float(fc.loc[uid, name]), 0.0)
    print(f"statsforecast {Y} done", flush=True)

for c in COLS.values():
    e = (res[c] - res["y_true"]).abs()
    out[f"relMAE_{c}"] = round(float(e.sum() / clim_abs.sum()), 4)
print(json.dumps({k: v for k, v in out.items()}, indent=2), flush=True)

# ---------------------------------------------------------------- B. tuned GBM
from sklearn.ensemble import HistGradientBoostingRegressor

feat = build_features(series, country)
VAL_YEARS = [2015, 2016, 2017, 2018]
GRID = [dict(learning_rate=lr, max_iter=it, max_leaf_nodes=ln, min_samples_leaf=ms)
        for lr in (0.03, 0.05, 0.1)
        for it in (300, 800)
        for ln in (15, 31, 63)
        for ms in (5, 20)]

def run_cfg(cfg, years):
    errs = []
    for Y in years:
        tr, te = feat[feat["t"] < Y], feat[feat["t"] == Y]
        if te.empty:
            continue
        gbm = HistGradientBoostingRegressor(
            categorical_features=GBM_CATS, random_state=SEED, **cfg)
        gbm.fit(tr[GBM_XCOLS], tr["y"])
        errs.append(np.abs(np.clip(gbm.predict(te[GBM_XCOLS]), 0, None) - te["y"]).mean())
    return float(np.mean(errs))

scores = [(run_cfg(cfg, VAL_YEARS), cfg) for cfg in GRID]
scores.sort(key=lambda x: x[0])
best = scores[0][1]
out["gbm_tuned_config"] = best
out["gbm_val_mae_best_vs_default"] = [round(scores[0][0], 4),
                                      round(run_cfg(dict(learning_rate=0.05, max_iter=400), VAL_YEARS), 4)]
print("best GBM config:", best, flush=True)

preds = {}
for Y in TEST_YEARS:
    tr, te = feat[feat["t"] < Y], feat[feat["t"] == Y]
    if te.empty:
        continue
    gbm = HistGradientBoostingRegressor(
        categorical_features=GBM_CATS, random_state=SEED, **best)
    gbm.fit(tr[GBM_XCOLS], tr["y"])
    for r, v in zip(te.itertuples(index=False),
                    np.clip(gbm.predict(te[GBM_XCOLS]), 0, None)):
        preds[(r.fnid, r.product, r.season_name, r.t)] = v
res["gbm_tuned"] = [preds.get((r.fnid, r.product, r.season_name, r.year), np.nan)
                    for r in res.itertuples()]
e = (res["gbm_tuned"] - res["y_true"]).abs()
out["relMAE_gbm_tuned"] = round(float(e.sum() / clim_abs.sum()), 4)

# significance of the leading TSFMs vs the new strongest baselines
def block_p(a, b):
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    cl = res[KEY].astype(str).agg("|".join, axis=1)
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(20000, len(per))).mean(axis=1)
    return round(float((boots >= 0).mean()), 4)

new_best = min(["autoets", "autoarima", "autotheta", "gbm_tuned", "theta"],
               key=lambda m: (res[m] - res["y_true"]).abs().sum())
out["strongest_specialized"] = new_best
for a in ["chronos_base", "moirai2_small", "timesfm25"]:
    out[f"p_{a}_vs_{new_best}"] = block_p(a, new_best)
    out[f"p_{a}_vs_gbm_tuned"] = block_p(a, "gbm_tuned")

res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)
with open(OUT_DIR / "aaai_baselines.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
