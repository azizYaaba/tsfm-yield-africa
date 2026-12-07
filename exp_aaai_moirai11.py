"""Second within-family scale curve: Moirai-1.1-R small/base/large (zero-shot)
on the frozen protocol. Moirai-1.1 is sample-based; quantiles come from 100
sample paths. Adds columns to predictions_all.parquet and writes
out/aaai_moirai11.json.

Run: python exp_aaai_moirai11.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from eval_crps import crps_pinball
from run_bench import KEY, OUT_DIR, QUANTILES, SEED, load_series, test_points

VARIANTS = {
    "moirai11_small": "Salesforce/moirai-1.1-R-small",
    "moirai11_base": "Salesforce/moirai-1.1-R-base",
    "moirai11_large": "Salesforce/moirai-1.1-R-large",
}

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, _ = load_series()
points = test_points(series)
assert len(points) == len(res)
y = res["y_true"].to_numpy()
clim_abs = (res["clim"] - res["y_true"]).abs()
out = {}

ctxs = []
for k, Y, _ in points:
    yrs, vals = series[k]
    m = yrs < Y
    py, pv = yrs[m], vals[m]
    s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
    s.loc[py] = pv
    ctxs.append(s.interpolate().to_numpy(dtype=np.float32))

from gluonts.dataset.common import ListDataset
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

ds = ListDataset([{"target": c, "start": "2000", "item_id": str(i)}
                  for i, c in enumerate(ctxs)], freq="YE")

def block_p(a, b):
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    cl = res[KEY].astype(str).agg("|".join, axis=1)
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return round(float((boots >= 0).mean()), 4)

for col, hf in VARIANTS.items():
    if col in res.columns and res[col].notna().any():
        print(f"{col} already present, skipping", flush=True)
    else:
        print(f"running {hf} ...", flush=True)
        model = MoiraiForecast(
            module=MoiraiModule.from_pretrained(hf),
            prediction_length=1, context_length=48, patch_size="auto",
            num_samples=100, target_dim=1,
            feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        predictor = model.create_predictor(batch_size=64)
        q = np.full((len(points), len(QUANTILES)), np.nan)
        for i, f in enumerate(predictor.predict(ds)):
            q[i] = np.clip([float(f.quantile(lvl)[0]) for lvl in QUANTILES], 0, None)
        for j, lvl in enumerate(QUANTILES):
            res[f"{col}_q{int(lvl*100)}"] = q[:, j]
        res[col] = res[f"{col}_q50"]
        res[f"crps_{col}"] = crps_pinball(y, q)
        res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)
        print(f"{col} done", flush=True)
    e = (res[col] - res["y_true"]).abs()
    out[f"relMAE_{col}"] = round(float(e.sum() / clim_abs.sum()), 4)
    out[f"relCRPS_{col}"] = round(float(res[f"crps_{col}"].sum() / res["crps_clim"].sum()), 4)

for col in VARIANTS:
    out[f"p_{col}_vs_gbm"] = block_p(col, "gbm")
    out[f"p_{col}_vs_theta"] = block_p(col, "theta")
out["p_large_vs_small"] = block_p("moirai11_large", "moirai11_small")

with open(OUT_DIR / "aaai_moirai11.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
