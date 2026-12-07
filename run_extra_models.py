"""Extra TSFMs on the frozen protocol: Chronos-2, Moirai-2, TimesFM-2.5.

Requires Python 3.12 (chronos>=2.3, uni2ts>=2.0, timesfm>=2.5):

    python run_extra_models.py

Reads out/predictions_scale.parquet (all previous models), appends the new
models' 9-quantile forecasts + CRPS, writes out/predictions_all.parquet.
Each model is wrapped in try/except so one failure doesn't kill the run.
"""
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from eval_crps import crps_pinball
from run_bench import KEY, OUT_DIR, QUANTILES, SEED, load_series, test_points

BATCH = 256


def contexts(points, series):
    """Interpolated annual-grid context per test point, as float arrays."""
    out = []
    for k, y, _ in points:
        yrs, vals = series[k]
        m = yrs < y
        py, pv = yrs[m], vals[m]
        s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
        s.loc[py] = pv
        out.append(s.interpolate().to_numpy(dtype=np.float32))
    return out


def run_chronos2(ctxs):
    import torch
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    out = np.full((len(ctxs), len(QUANTILES)), np.nan)
    for i in range(0, len(ctxs), BATCH):
        chunk = [torch.tensor(c) for c in ctxs[i:i + BATCH]]
        # chronos-2 API: predict_quantiles(inputs, ...) -> list of (h, q) tensors
        q, _ = pipe.predict_quantiles(chunk, prediction_length=1,
                                      quantile_levels=QUANTILES)
        out[i:i + len(chunk)] = np.clip(
            np.stack([np.asarray(t).reshape(-1, len(QUANTILES))[-1] for t in q]),
            0, None)
    return out


def run_moirai2(ctxs):
    from gluonts.dataset.common import ListDataset
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    model = Moirai2Forecast(
        module=Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small"),
        prediction_length=1, context_length=48, target_dim=1,
        feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
    predictor = model.create_predictor(batch_size=64)
    ds = ListDataset(
        [{"target": c, "start": "2000", "item_id": str(i)}
         for i, c in enumerate(ctxs)], freq="YE")
    out = np.full((len(ctxs), len(QUANTILES)), np.nan)
    for i, f in enumerate(predictor.predict(ds)):
        out[i] = np.clip([float(f.quantile(q)[0]) for q in QUANTILES], 0, None)
    return out


def run_timesfm(ctxs):
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch")
    # max_context must stay at 32 (one patch): longer settings emit NaN with
    # torch 2.4 padding; our contexts are <= 26 points so nothing is truncated
    model.compile(timesfm.ForecastConfig(
        max_context=32, max_horizon=1, normalize_inputs=True,
        use_continuous_quantile_head=True, fix_quantile_crossing=True))
    out = np.full((len(ctxs), len(QUANTILES)), np.nan)
    for i in range(0, len(ctxs), BATCH):
        chunk = ctxs[i:i + BATCH]
        _, quant = model.forecast(horizon=1, inputs=chunk)
        # quantile head returns (n, horizon, 10): [mean, q10 ... q90]
        out[i:i + len(chunk)] = np.clip(np.asarray(quant)[:, 0, 1:10], 0, None)
    return out


MODELS = {
    "chronos2": run_chronos2,
    "moirai2_small": run_moirai2,
    "timesfm25": run_timesfm,
}


def block_p(res, a, b, metric):
    rng = np.random.default_rng(SEED)
    if metric == "mae":
        da = (res[a] - res["y_true"]).abs()
        db = (res[b] - res["y_true"]).abs()
    else:
        da, db = res[f"crps_{a}"], res[f"crps_{b}"]
    d = pd.DataFrame({"d": da - db,
                      "k": res[KEY].astype(str).agg("|".join, axis=1)}).dropna()
    per = d.groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return float((boots >= 0).mean())


def main():
    # resumable: reuse predictions_all.parquet if a prior run already added models
    src = OUT_DIR / "predictions_all.parquet"
    if not src.exists():
        src = OUT_DIR / "predictions_scale.parquet"
    res = pd.read_parquet(src)
    series, _ = load_series()
    points = test_points(series)
    assert len(points) == len(res)
    ctxs = contexts(points, series)
    y = res["y_true"].to_numpy()

    done = []
    for name, fn in MODELS.items():
        if name in res.columns and res[name].notna().any():
            print(f"{name} already present, skipping", flush=True)
            done.append(name)
            continue
        print(f"running {name} ...", flush=True)
        try:
            q = fn(ctxs)
        except Exception:
            print(f"{name} FAILED:\n{traceback.format_exc()}", flush=True)
            continue
        for j, lvl in enumerate(QUANTILES):
            res[f"{name}_q{int(lvl * 100)}"] = q[:, j]
        res[name] = res[f"{name}_q50"]
        res[f"crps_{name}"] = crps_pinball(y, q)
        done.append(name)
        print(f"{name} done", flush=True)

    show = ["ses", "gbm", "chronos", "chronos_base"] + done
    clim_abs = (res["clim"] - res["y_true"]).abs()
    lines = []
    for m in show:
        e = (res[m] - res["y_true"]).abs()
        crps = res[f"crps_{m}"]
        lines.append((m, e.mean(), e.sum() / clim_abs.sum(),
                      crps.mean(), crps.sum() / res["crps_clim"].sum()))
    print(f"\n=== extra models (n={len(res)}; 'chronos' = bolt-small) ===")
    print(pd.DataFrame(lines, columns=["model", "MAE", "relMAE", "CRPS", "relCRPS"])
          .round(3).to_string(index=False))

    print("\nseries-block bootstrap:")
    for m in done:
        for ref in ["gbm", "chronos_base"]:
            print(f"  P({m} worse than {ref}) — MAE: {block_p(res, m, ref, 'mae'):.3f}"
                  f"  CRPS: {block_p(res, m, ref, 'crps'):.3f}")

    res.to_parquet(OUT_DIR / "predictions_all.parquet", index=False)
    print(f"\nwrote {OUT_DIR / 'predictions_all.parquet'}")


if __name__ == "__main__":
    main()
