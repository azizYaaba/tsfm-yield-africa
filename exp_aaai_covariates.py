"""Within-season extension: Earth-observation covariates at leads 3/2/1/0
months before harvest, on the frozen protocol test points.

Two covariate-capable forecasters per lead:
  - gbm_eo_L{lead}: the pooled GBM with the 7 EO scalars of the target year
    appended to its features (refit per test year, leakage-free: EO of year Y
    at lead L is observed before the forecast is issued).
  - chronos2_cov_L{lead}: Chronos-2 with the EO series as known future
    covariates (past_covariates = EO history aligned to the target context;
    future_covariates = EO of year Y at lead L).

Writes out/aaai_covariates.json and adds columns to predictions_all.parquet.

Run: python exp_aaai_covariates.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import (GBM_CATS, GBM_XCOLS, KEY, OUT_DIR, QUANTILES, ROOT, SEED,
                       TEST_YEARS, build_features, load_series, test_points)

EO_COLS = ["ndvi_mean", "ndvi_max", "chirps_cum", "chirps_anom",
           "era5_t2m", "era5_eto", "soilmoist"]
LEADS = [3, 2, 1, 0]
PRED = pd.read_parquet(
    ROOT / "data" / "predictors_scalar_byLead_v1.2.parquet")

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, country = load_series()
points = test_points(series)
assert len(points) == len(res)
clim_abs = (res["clim"] - res["y_true"]).abs()
out = {}

def block_p(a, b):
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    cl = res[KEY].astype(str).agg("|".join, axis=1)
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return round(float((boots >= 0).mean()), 4)

# EO lookup: (fnid, product, season, year, lead) -> 7-vector
eo = PRED.set_index(KEY + ["harvest_year", "lead_months"])[EO_COLS].sort_index()

def eo_series(k, years, lead):
    """EO history matrix (len(years) x 7) for one series at a given lead,
    linearly interpolated over missing years, mean-filled at the edges."""
    try:
        block = eo.loc[(k[0], k[1], k[2])]
        block = block[block.index.get_level_values("lead_months") == lead]
        block = block.droplevel("lead_months")
    except KeyError:
        return np.full((len(years), len(EO_COLS)), np.nan, dtype=np.float32)
    m = block.reindex(years).interpolate().bfill().ffill()
    return m.to_numpy(dtype=np.float32)

# ---------------------------------------------------------------- GBM + EO
from sklearn.ensemble import HistGradientBoostingRegressor

feat = build_features(series, country)
eo_flat = PRED.pivot_table(index=KEY + ["harvest_year"], columns="lead_months",
                           values=EO_COLS)
eo_flat.columns = [f"{c}_L{l}" for c, l in eo_flat.columns]
feat = feat.merge(eo_flat.reset_index().rename(columns={"harvest_year": "t",
                                                        "season_name": "season_name"}),
                  on=["fnid", "product", "season_name", "t"], how="left")

for lead in LEADS:
    xcols = GBM_XCOLS + [f"{c}_L{lead}" for c in EO_COLS]
    preds = {}
    for Y in TEST_YEARS:
        tr, te = feat[feat["t"] < Y], feat[feat["t"] == Y]
        if te.empty:
            continue
        gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                            categorical_features=GBM_CATS,
                                            random_state=SEED)
        gbm.fit(tr[xcols], tr["y"])
        for r, v in zip(te.itertuples(index=False),
                        np.clip(gbm.predict(te[xcols]), 0, None)):
            preds[(r.fnid, r.product, r.season_name, r.t)] = v
    col = f"gbm_eo_L{lead}"
    res[col] = [preds.get((r.fnid, r.product, r.season_name, r.year), np.nan)
                for r in res.itertuples()]
    e = (res[col] - res["y_true"]).abs()
    out[f"relMAE_{col}"] = round(float(e.sum() / clim_abs.sum()), 4)
    print(f"{col}: {out[f'relMAE_{col}']}", flush=True)

# ---------------------------------------------------------------- Chronos-2 + covariates
import torch
from chronos import BaseChronosPipeline

pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")

for lead in LEADS:
    q50 = np.full(len(points), np.nan)
    batch, buf, idxs = 128, [], []

    def flush():
        if not buf:
            return
        q, _ = pipe.predict_quantiles(buf, prediction_length=1,
                                      quantile_levels=[0.5])
        for j, t in zip(idxs, q):
            q50[j] = max(float(np.asarray(t).reshape(-1)[0]), 0.0)
        buf.clear(); idxs.clear()

    for i, (k, Y, _) in enumerate(points):
        yrs, vals = series[k]
        m = yrs < Y
        py, pv = yrs[m], vals[m]
        grid = np.arange(py[0], py[-1] + 1)
        s = pd.Series(np.nan, index=grid)
        s.loc[py] = pv
        target = s.interpolate().to_numpy(dtype=np.float32)
        hist_eo = eo_series(k, grid, lead)
        fut_eo = eo_series(k, np.array([Y]), lead)
        if np.isnan(hist_eo).all() or np.isnan(fut_eo).all():
            buf.append({"target": target})
        else:
            buf.append({
                "target": target,
                "past_covariates": {c: np.nan_to_num(hist_eo[:, j])
                                    for j, c in enumerate(EO_COLS)},
                "future_covariates": {c: np.nan_to_num(fut_eo[:, j])
                                      for j, c in enumerate(EO_COLS)},
            })
        idxs.append(i)
        if len(buf) >= batch:
            flush()
    flush()
    col = f"chronos2_cov_L{lead}"
    res[col] = q50
    e = (res[col] - res["y_true"]).abs()
    out[f"relMAE_{col}"] = round(float(e.sum() / clim_abs.sum()), 4)
    out[f"p_{col}_vs_gbm_eo"] = block_p(col, f"gbm_eo_L{lead}")
    out[f"p_{col}_vs_chronos2_univ"] = block_p(col, "chronos2")
    print(f"{col}: {out[f'relMAE_{col}']}", flush=True)

res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)
with open(OUT_DIR / "aaai_covariates.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
