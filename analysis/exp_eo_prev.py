"""Pre-season EO experiment: does LAST season's Earth observation (EO of year
Y-1, fully known before planting of Y) improve a pre-season forecast of Y?

Covariates: the 7 season-aggregate EO scalars (lead 0) of the same series in
harvest year t-1 (NaN when the series has no record for t-1; 6% of test points).
  part=gbm      gbm_eoprev      pooled GBM (default config) + EO(t-1)
                chronos2_past   Chronos-2, EO history as PAST covariates only
                chronos2_lag    Chronos-2, EO lagged one year as a KNOWN covariate
                                (future covariate at Y = EO of Y-1)
  part=tabpfn   tabpfn_eoprev   TabPFN-2 + EO(t-1)          (tabpfn venv)
Same frozen protocol as every other model. Run from the repository root:
  python analysis/exp_eo_prev.py gbm|tabpfn [device]
Writes out/predictions_eoprev_<part>.parquet."""
import sys, time, warnings; sys.path.insert(0, '.'); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from run_bench import (GBM_CATS, GBM_XCOLS, KEY, OUT_DIR, QUANTILES, ROOT, SEED, TEST_YEARS, build_features, load_series, test_points)
PART = sys.argv[1]; DEV = sys.argv[2] if len(sys.argv) > 2 else "cpu"
EO = ["ndvi_mean", "ndvi_max", "chirps_cum", "chirps_anom", "era5_t2m", "era5_eto", "soilmoist"]
PREV = [c + "_prev" for c in EO]
res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")[KEY + ["country", "year", "y_true"]]
series, country = load_series(); points = test_points(series); assert len(points) == len(res)
P = pd.read_parquet(ROOT / "data" / "predictors_scalar_byLead_v1.2.parquet")
L0 = P[P.lead_months == 0].drop(columns="lead_months")
prev = L0.rename(columns={c: c + "_prev" for c in EO}); prev["t"] = prev.harvest_year + 1   # EO of t-1 attached to target year t
feat = build_features(series, country)
for c in GBM_CATS: feat[c] = feat[c].astype(str)
feat = feat.merge(prev[KEY + ["t"] + PREV], on=KEY + ["t"], how="left")
print("EO(t-1) available: train rows %.3f, test rows %.3f" % (feat[PREV[0]].notna().mean(), feat[feat.t.isin(TEST_YEARS)][PREV[0]].notna().mean()), flush=True)
def collect(name, preds):
    Q = np.array([preds[(r.fnid, r.product, r.season_name, r.year)] for r in res.itertuples()])
    if Q.ndim == 2:
        for j, qv in enumerate(QUANTILES): res[f"{name}_q{int(qv*100)}"] = Q[:, j]
        res[name] = Q[:, 4]
    else: res[name] = Q
    res.to_parquet(OUT_DIR / f"predictions_eoprev_{PART}.parquet"); print(name, "done", flush=True)

if PART == "gbm":
    from sklearn.ensemble import HistGradientBoostingRegressor
    for c in GBM_CATS: feat[c] = feat[c].astype("category")
    xcols = GBM_XCOLS + PREV; preds = {}
    for Y in TEST_YEARS:
        tr, te = feat[feat.t < Y], feat[feat.t == Y]
        g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, categorical_features=GBM_CATS, random_state=SEED).fit(tr[xcols], tr.y)
        for r, v in zip(te.itertuples(index=False), np.clip(g.predict(te[xcols]), 0, None)): preds[(r.fnid, r.product, r.season_name, r.t)] = v
    collect("gbm_eoprev", preds)
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    eo = L0.set_index(KEY + ["harvest_year"])[EO].sort_index()
    def eo_at(k, years):
        try: block = eo.loc[(k[0], k[1], k[2])]
        except KeyError: return None
        m = block.reindex(years).interpolate().bfill().ffill()
        return None if m.isna().all().all() else m.to_numpy(dtype=np.float32)
    for name in ["chronos2_past", "chronos2_lag"]:
        bufs, preds = {}, {}                      # one buffer per input signature (Chronos-2 needs homogeneous batches)
        def flush(sig=None):
            for g in ([sig] if sig else list(bufs)):
                items, keys = bufs.get(g, ([], []))
                if not items: continue
                q, _ = pipe.predict_quantiles(items, prediction_length=1, quantile_levels=QUANTILES)
                for kk, t in zip(keys, q): preds[kk] = np.clip(np.asarray(t).reshape(-1), 0, None)
                bufs[g] = ([], [])
        for k, Y, _ in points:
            yrs, vals = series[k]; m = yrs < Y; py, pv = yrs[m], vals[m]
            grid = np.arange(py[0], py[-1] + 1); s = pd.Series(np.nan, index=grid); s.loc[py] = pv
            item = {"target": s.interpolate().to_numpy(dtype=np.float32)}
            if name == "chronos2_past":
                h = eo_at(k, grid)                       # EO of each context year (all < Y)
                if h is not None: item["past_covariates"] = {c: np.nan_to_num(h[:, j]) for j, c in enumerate(EO)}
            else:
                h = eo_at(k, grid - 1); f = eo_at(k, np.array([Y - 1]))   # EO lagged one year; known for Y
                if h is not None and f is not None:
                    item["past_covariates"] = {c: np.nan_to_num(h[:, j]) for j, c in enumerate(EO)}
                    item["future_covariates"] = {c: np.nan_to_num(f[:, j]) for j, c in enumerate(EO)}
            sig = tuple(sorted(item)); b = bufs.setdefault(sig, ([], [])); b[0].append(item); b[1].append((k[0], k[1], k[2], Y))
            if len(b[0]) >= 128: flush(sig)
        flush(); collect(name, preds)
else:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    for c in GBM_CATS: feat[c + "_code"] = pd.factorize(feat[c])[0].astype(float)
    xc = GBM_XCOLS + PREV; cat_idx = [xc.index(c) for c in GBM_CATS]; xcols = [c + "_code" if c in GBM_CATS else c for c in xc]; preds = {}; t0 = time.time()
    for Y in TEST_YEARS:
        tr, te = feat[feat.t < Y], feat[feat.t == Y]
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=DEV, ignore_pretraining_limits=True, categorical_features_indices=cat_idx, random_state=SEED)
        m.fit(tr[xcols].to_numpy(dtype=np.float32), tr.y.to_numpy(dtype=np.float32))
        q = np.clip(np.stack(m.predict(te[xcols].to_numpy(dtype=np.float32), output_type="quantiles", quantiles=QUANTILES), axis=1), 0, None)
        for r, v in zip(te.itertuples(index=False), q): preds[(r.fnid, r.product, r.season_name, r.t)] = v
        print("tabpfn_eoprev", Y, round(time.time() - t0), flush=True)
    collect("tabpfn_eoprev", preds)
