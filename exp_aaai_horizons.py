"""Multi-horizon extension:

Horizons h=2,3 for Chronos-2, Moirai-2.0-R-small, and TimesFM-2.5 — all via
their native direct multi-step decoding (single forward pass, step h of the
median trajectory). Completes the horizon picture beyond the Chronos-Bolt
family. Writes out/aaai_horizons.json.

Run: python exp_aaai_horizons.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import MIN_HIST, OUT_DIR, TEST_YEARS, load_series

series, _ = load_series()
hor = pd.read_parquet(OUT_DIR / "predictions_horizon.parquet")
out = {}


def horizon_points(h):
    pts = []
    for k, (yrs, vals) in series.items():
        for Y in TEST_YEARS:
            if (yrs <= Y - h).sum() >= MIN_HIST and (yrs == Y).any():
                pts.append((k, Y))
    return pts


def contexts(pts, h):
    ctx = []
    for k, Y in pts:
        yrs, vals = series[k]
        m = yrs <= Y - h
        py, pv = yrs[m], vals[m]
        s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
        s.loc[py] = pv
        ctx.append(s.interpolate().to_numpy(dtype=np.float32))
    return ctx


def score(pts, preds, h):
    sub = hor[hor["h"] == h]
    key = {(r.fnid, r.product, r.season_name, r.year): i
           for i, r in enumerate(sub.itertuples())}
    pv = np.full(len(sub), np.nan)
    for (k, Y), v in zip(pts, preds):
        pv[key[(k[0], k[1], k[2], Y)]] = v
    e = np.abs(pv - sub["y_true"].to_numpy())
    return round(float(np.nansum(e) / (sub["clim"] - sub["y_true"]).abs().sum()), 4)


# ---------------------------------------------------------------- chronos-2
import torch
from chronos import BaseChronosPipeline

pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
for h in [2, 3]:
    pts = horizon_points(h)
    ctx = contexts(pts, h)
    preds = []
    for i in range(0, len(pts), 256):
        chunk = [torch.tensor(c) for c in ctx[i:i + 256]]
        q, _ = pipe.predict_quantiles(chunk, prediction_length=h,
                                      quantile_levels=[0.5])
        preds.extend(np.clip(
            [float(np.asarray(t).reshape(h, -1)[h - 1, 0]) for t in q], 0, None))
    out[f"relMAE_chronos2_h{h}"] = score(pts, preds, h)
    print(f"chronos2 h={h}: {out[f'relMAE_chronos2_h{h}']}", flush=True)
del pipe

# ---------------------------------------------------------------- moirai-2
from gluonts.dataset.common import ListDataset
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
for h in [2, 3]:
    pts = horizon_points(h)
    ctx = contexts(pts, h)
    model = Moirai2Forecast(module=module, prediction_length=h,
                            context_length=48, target_dim=1,
                            feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
    predictor = model.create_predictor(batch_size=64)
    ds = ListDataset([{"target": c, "start": "2000", "item_id": str(i)}
                      for i, c in enumerate(ctx)], freq="YE")
    preds = [max(float(f.quantile(0.5)[h - 1]), 0.0) for f in predictor.predict(ds)]
    out[f"relMAE_moirai2_h{h}"] = score(pts, preds, h)
    print(f"moirai2 h={h}: {out[f'relMAE_moirai2_h{h}']}", flush=True)

# ---------------------------------------------------------------- timesfm-2.5
import timesfm

model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch")
model.compile(timesfm.ForecastConfig(
    max_context=32, max_horizon=4, normalize_inputs=True,
    use_continuous_quantile_head=True, fix_quantile_crossing=True))
# sanity: max_horizon>1 with max_context=32 must not emit NaN (torch 2.4 bug
# appears with max_context>32)
_p, _q = model.forecast(horizon=3, inputs=[np.linspace(1, 2, 15, dtype=np.float32)])
assert not np.isnan(np.asarray(_p)).any(), "TimesFM NaN at max_horizon=4"
for h in [2, 3]:
    pts = horizon_points(h)
    ctx = contexts(pts, h)
    preds = []
    for i in range(0, len(pts), 256):
        _, q = model.forecast(horizon=h, inputs=ctx[i:i + 256])
        preds.extend(np.clip(np.asarray(q)[:, h - 1, 5], 0, None))  # q50
    out[f"relMAE_timesfm25_h{h}"] = score(pts, preds, h)
    print(f"timesfm25 h={h}: {out[f'relMAE_timesfm25_h{h}']}", flush=True)

with open(OUT_DIR / "aaai_horizons.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
