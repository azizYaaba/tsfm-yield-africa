"""Fine-tuned TSFM: Chronos-Bolt small fine-tuned via AutoGluon on the pooled
panel truncated to years < 2019 (fine-tuned ONCE, not per test year — slightly
conservative vs. baselines that refit yearly; disclosed in the paper), then
run zero-shot-style inference on every frozen-protocol context.

Adds bolt_ft columns to predictions_all.parquet, writes out/aaai_finetune.json.

Run: <scratchpad>/venv_ag/bin/python exp_aaai_finetune.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from eval_crps import crps_pinball
from run_bench import KEY, OUT_DIR, QUANTILES, SEED, load_series, test_points

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, _ = load_series()
points = test_points(series)
assert len(points) == len(res)
y = res["y_true"].to_numpy()
clim_abs = (res["clim"] - res["y_true"]).abs()

def to_rows(target, start_year, item_id):
    ts = pd.date_range(f"{int(start_year)}-12-31", periods=len(target), freq="YE")
    return pd.DataFrame({"item_id": item_id, "timestamp": ts, "target": target})

# ---- training panel: histories strictly before 2019, >=6 obs
train_rows = []
for k, (yrs, vals) in series.items():
    m = yrs < 2019
    if m.sum() < 6:
        continue
    py, pv = yrs[m], vals[m]
    s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
    s.loc[py] = pv
    train_rows.append(to_rows(s.interpolate().to_numpy(), py[0], "|".join(k)))
train_df = TimeSeriesDataFrame.from_data_frame(pd.concat(train_rows, ignore_index=True))

predictor = TimeSeriesPredictor(
    prediction_length=1, target="target", freq="YE",
    quantile_levels=list(QUANTILES), verbosity=1,
)
predictor.fit(
    train_df,
    hyperparameters={
        "Chronos": {
            "model_path": "amazon/chronos-bolt-small",
            "fine_tune": True,
            "fine_tune_steps": 2000,
            "fine_tune_lr": 1e-5,
        }
    },
    enable_ensemble=False,
    random_seed=SEED,
)
print("fine-tuning done", flush=True)

# ---- inference: each test point context is its own item
ctx_rows = []
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    m = yrs < Y
    py, pv = yrs[m], vals[m]
    s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
    s.loc[py] = pv
    ctx_rows.append(to_rows(s.interpolate().to_numpy(), py[0], f"pt{i:05d}"))
ctx_df = TimeSeriesDataFrame.from_data_frame(pd.concat(ctx_rows, ignore_index=True))

fc = predictor.predict(ctx_df)
fc = fc.reset_index()
fc["i"] = fc["item_id"].str[2:].astype(int)
fc = fc.sort_values("i")
qmat = np.clip(fc[[str(q) for q in QUANTILES]].to_numpy(), 0, None)
assert qmat.shape == (len(points), len(QUANTILES))

for j, lvl in enumerate(QUANTILES):
    res[f"bolt_ft_q{int(lvl*100)}"] = qmat[:, j]
res["bolt_ft"] = res["bolt_ft_q50"]
res["crps_bolt_ft"] = crps_pinball(y, qmat)
res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)

out = {}
e = (res["bolt_ft"] - res["y_true"]).abs()
out["relMAE_bolt_ft"] = round(float(e.sum() / clim_abs.sum()), 4)
out["relCRPS_bolt_ft"] = round(float(res["crps_bolt_ft"].sum() / res["crps_clim"].sum()), 4)

def block_p(a, b):
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    cl = res[KEY].astype(str).agg("|".join, axis=1)
    per = pd.DataFrame({"d": d, "k": cl}).dropna().groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return round(float((boots >= 0).mean()), 4)

for b in ["chronos", "chronos_base", "theta", "gbm"]:
    out[f"p_bolt_ft_vs_{b}"] = block_p("bolt_ft", b)

with open(OUT_DIR / "aaai_finetune.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
