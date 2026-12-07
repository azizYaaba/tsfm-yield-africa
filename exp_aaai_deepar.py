"""Pooled neural baseline: DeepAR (gluonts/torch) on the frozen protocol.

Refit per test year (like the GBM): for each Y, train on all eligible series
truncated to years < Y, then forecast one step for that year's test points.
Quantiles from 100 sample paths. Adds columns deepar/deepar_q*/crps_deepar to
predictions_all.parquet and writes out/aaai_deepar.json.

Run: python exp_aaai_deepar.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from eval_crps import crps_pinball
from run_bench import KEY, OUT_DIR, QUANTILES, SEED, TEST_YEARS, load_series, test_points

import torch
from gluonts.dataset.common import ListDataset
from gluonts.torch.model.deepar import DeepAREstimator
from lightning.pytorch import seed_everything

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, _ = load_series()
points = test_points(series)
assert len(points) == len(res)
y = res["y_true"].to_numpy()
clim_abs = (res["clim"] - res["y_true"]).abs()

def grid_ctx(k, Y):
    yrs, vals = series[k]
    m = yrs < Y
    py, pv = yrs[m], vals[m]
    s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
    s.loc[py] = pv
    return s.interpolate().to_numpy(dtype=np.float32)

qcols = [f"deepar_q{int(q*100)}" for q in QUANTILES]
out_q = np.full((len(points), len(QUANTILES)), np.nan)

for Y in TEST_YEARS:
    seed_everything(SEED, workers=True)
    # training set: every series' history strictly before Y (>=6 obs to train on)
    train_items = []
    for k, (yrs, vals) in series.items():
        m = yrs < Y
        if m.sum() < 6:
            continue
        py, pv = yrs[m], vals[m]
        s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
        s.loc[py] = pv
        train_items.append({"target": s.interpolate().to_numpy(dtype=np.float32),
                            "start": f"{int(py[0])}", "item_id": "|".join(k)})
    train_ds = ListDataset(train_items, freq="YE")
    est = DeepAREstimator(
        freq="YE", prediction_length=1, context_length=12,
        lags_seq=[1, 2, 3],  # explicit: gluonts' lag heuristic rejects "YE"
        time_features=[],
        num_layers=2, hidden_size=64, dropout_rate=0.1,
        num_parallel_samples=100,
        trainer_kwargs={"max_epochs": 50, "enable_progress_bar": False,
                        "enable_model_summary": False, "logger": False,
                        "accelerator": "cpu", "deterministic": True},
    )
    predictor = est.train(train_ds)

    idxs = [i for i, (k, yy, _) in enumerate(points) if yy == Y]
    test_ds = ListDataset(
        [{"target": grid_ctx(points[i][0], Y), "start": "2000",
          "item_id": str(i)} for i in idxs], freq="YE")
    for i, f in zip(idxs, predictor.predict(test_ds)):
        out_q[i] = np.clip([float(f.quantile(lvl)[0]) for lvl in QUANTILES], 0, None)
    print(f"deepar {Y} done", flush=True)

for j, c in enumerate(qcols):
    res[c] = out_q[:, j]
res["deepar"] = res["deepar_q50"]
res["crps_deepar"] = crps_pinball(y, out_q)
res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)

out = {}
e = (res["deepar"] - res["y_true"]).abs()
out["relMAE_deepar"] = round(float(e.sum() / clim_abs.sum()), 4)
out["relCRPS_deepar"] = round(float(res["crps_deepar"].sum() / res["crps_clim"].sum()), 4)

def block_p(a, b):
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    cl = res[KEY].astype(str).agg("|".join, axis=1)
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return round(float((boots >= 0).mean()), 4)

for b in ["theta", "gbm", "chronos_base"]:
    out[f"p_deepar_vs_{b}"] = block_p("deepar", b)
out["p_base_vs_deepar"] = block_p("chronos_base", "deepar")

with open(OUT_DIR / "aaai_deepar.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
