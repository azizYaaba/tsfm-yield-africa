"""Chronos scale sweep: does model size close the CRPS gap to the quantile GBM?

Runs chronos-bolt-{tiny,mini,base} zero-shot on the frozen protocol (bolt-small
is already in out/predictions_quantiles.parquet from run_bench.py + eval_crps.py)
and scores MAE + CRPS against the baselines. Writes out/predictions_scale.parquet.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from eval_crps import crps_pinball
from run_bench import KEY, OUT_DIR, QUANTILES, SEED, load_series, test_points

VARIANTS = {
    "chronos_tiny": "amazon/chronos-bolt-tiny",
    "chronos_mini": "amazon/chronos-bolt-mini",
    "chronos_base": "amazon/chronos-bolt-base",
}


def run_variant(hf_name, points, series, pipe_cls, torch):
    pipe = pipe_cls.from_pretrained(hf_name, device_map="cpu", dtype=torch.float32)

    def context(k, y):
        yrs, vals = series[k]
        m = yrs < y
        py, pv = yrs[m], vals[m]
        s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
        s.loc[py] = pv
        return torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32)

    out = np.full((len(points), len(QUANTILES)), np.nan)
    batch = 256
    for i in range(0, len(points), batch):
        chunk = points[i:i + batch]
        q, _ = pipe.predict_quantiles(
            context=[context(k, y) for k, y, _ in chunk],
            prediction_length=1, quantile_levels=QUANTILES)
        out[i:i + len(chunk)] = np.clip(q[:, 0, :].numpy(), 0, None)
    return out


def block_p(res, a_crps, b_crps):
    rng = np.random.default_rng(SEED)
    d = pd.DataFrame({"d": res[a_crps] - res[b_crps],
                      "k": res[KEY].astype(str).agg("|".join, axis=1)}).dropna()
    per = d.groupby("k")["d"].mean().to_numpy()
    boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
    return float((boots >= 0).mean())


def main():
    import torch
    from chronos import BaseChronosPipeline

    res = pd.read_parquet(OUT_DIR / "predictions_quantiles.parquet")
    series, country = load_series()
    points = test_points(series)
    assert len(points) == len(res)

    for col, hf in VARIANTS.items():
        print(f"running {hf} ...", flush=True)
        q = run_variant(hf, points, series, BaseChronosPipeline, torch)
        for j, c in enumerate([f"{col}_q{int(x * 100)}" for x in QUANTILES]):
            res[c] = q[:, j]
        res[col] = res[f"{col}_q50"]
        res[f"crps_{col}"] = crps_pinball(res["y_true"].to_numpy(),
                                          q)
        print(f"{hf} done", flush=True)

    # summary: point + CRPS, all chronos sizes vs key baselines
    models = ["ses", "gbm", "chronos_tiny", "chronos_mini", "chronos", "chronos_base"]
    clim_abs = (res["clim"] - res["y_true"]).abs()
    lines = []
    for m in models:
        e = (res[m] - res["y_true"]).abs()
        crps = res[f"crps_{m}"]
        lines.append((m, e.mean(), e.sum() / clim_abs.sum(),
                      crps.mean(), crps.sum() / res["crps_clim"].sum()))
    print("\n=== scale sweep (n=%d; 'chronos' = bolt-small) ===" % len(res))
    print(pd.DataFrame(lines, columns=["model", "MAE", "relMAE", "CRPS", "relCRPS"])
          .round(3).to_string(index=False))

    print("\nseries-block bootstrap on CRPS:")
    for a in ["chronos_tiny", "chronos_mini", "chronos", "chronos_base"]:
        print(f"  P({a} worse than gbm) = {block_p(res, f'crps_{a}', 'crps_gbm'):.3f}")
    print(f"  P(chronos_base worse than chronos[small]) = "
          f"{block_p(res, 'crps_chronos_base', 'crps_chronos'):.3f}")

    res.to_parquet(OUT_DIR / "predictions_scale.parquet", index=False)
    print(f"\nwrote {OUT_DIR / 'predictions_scale.parquet'}")


if __name__ == "__main__":
    main()
