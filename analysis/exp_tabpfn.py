"""TabPFN baseline: TabPFN-2 (open
weights, Prior Labs License) on the GBM's lag features, without and with the
season's EO scalars (leads 3 and 0). Same frozen protocol: refit (in-context)
per test year on rows with t < Y. Point forecast = predictive median, nine
decile quantiles kept; all clipped at 0. Defaults, no tuning.
Env: tabpfn==10.3.0 (see README). Run from the repository root:  python analysis/exp_tabpfn.py [device]
Writes out/predictions_tabpfn.parquet and out/camera_ready_tabpfn.json."""
import sys, json, time, warnings; sys.path.insert(0, '.'); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from run_bench import (GBM_CATS, GBM_XCOLS, KEY, OUT_DIR, QUANTILES, ROOT, SEED, TEST_YEARS, build_features, load_series)
DEV = sys.argv[1] if len(sys.argv) > 1 else "cpu"
EO_COLS = ["ndvi_mean", "ndvi_max", "chirps_cum", "chirps_anom", "era5_t2m", "era5_eto", "soilmoist"]
res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")[KEY + ["country", "year", "y_true", "clim"]]
series, country = load_series()
feat = build_features(series, country)
PRED = pd.read_parquet(ROOT / "data" / "predictors_scalar_byLead_v1.2.parquet")
eo = PRED.pivot_table(index=KEY + ["harvest_year"], columns="lead_months", values=EO_COLS)
eo.columns = [f"{c}_L{l}" for c, l in eo.columns]
feat = feat.merge(eo.reset_index().rename(columns={"harvest_year": "t"}), on=KEY + ["t"], how="left")
for c in GBM_CATS: feat[c + '_code'] = pd.factorize(feat[c].astype(str))[0].astype(float)
ENC = lambda cols: [c + '_code' if c in GBM_CATS else c for c in cols]
CONFIGS = {"tabpfn": GBM_XCOLS, "tabpfn_eo_L0": GBM_XCOLS + [f"{c}_L0" for c in EO_COLS],
           "tabpfn_eo_L3": GBM_XCOLS + [f"{c}_L3" for c in EO_COLS]}
out = {"version": "TabPFN-2 (ModelVersion.V2), tabpfn 10.3.0, defaults", "device": DEV}
for name, xcols in CONFIGS.items():
    cat_idx = [xcols.index(c) for c in GBM_CATS]; xcols = ENC(xcols); preds = {}; t0 = time.time()
    for Y in TEST_YEARS:
        tr, te = feat[feat["t"] < Y], feat[feat["t"] == Y]
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=DEV, ignore_pretraining_limits=True,
                                                       categorical_features_indices=cat_idx, random_state=SEED)
        m.fit(tr[xcols].to_numpy(dtype=np.float32), tr["y"].to_numpy(dtype=np.float32))
        q = np.clip(np.stack(m.predict(te[xcols].to_numpy(dtype=np.float32), output_type="quantiles", quantiles=QUANTILES), axis=1), 0, None)
        for r, v in zip(te.itertuples(index=False), q): preds[(r.fnid, r.product, r.season_name, r.t)] = v
        print(name, Y, len(tr), len(te), round(time.time() - t0), flush=True)
    Q = np.array([preds[(r.fnid, r.product, r.season_name, r.year)] for r in res.itertuples()])
    for j, qv in enumerate(QUANTILES): res[f"{name}_q{int(qv*100)}"] = Q[:, j]
    res[name] = Q[:, 4]
    y = res.y_true.to_numpy()[:, None]; qs = np.asarray(QUANTILES)[None]
    res[f"crps_{name}"] = 2 * (np.where(y >= Q, qs * (y - Q), (1 - qs) * (Q - y))).mean(axis=1)
    out[f"relMAE_{name}"] = float((res[name] - res.y_true).abs().sum() / (res.clim - res.y_true).abs().sum())
    out[f"n_train_{name}"] = int((feat.t < 2024).sum())
    print(name, out[f"relMAE_{name}"], flush=True)
    res.drop(columns=["clim"]).to_parquet(OUT_DIR / "predictions_tabpfn.parquet")
    json.dump(out, open(OUT_DIR / "camera_ready_tabpfn.json", "w"), indent=1)
