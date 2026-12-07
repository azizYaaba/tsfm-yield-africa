"""Probabilistic evaluation (CRPS) for the TSFM benchmark.

Reads out/predictions.parquet (point forecasts + Chronos quantiles from
run_bench.py), builds quantile forecasts for the baselines under the same
leakage rule (only years < Y), scores everything with the pinball-loss CRPS
approximation, and writes out/predictions_quantiles.parquet.

Baseline quantiles:
- clim    empirical quantiles of the past values (probabilistic climatology)
- naive   last value + empirical quantiles of past year-over-year changes
- ses     SES point forecast + empirical quantiles of in-sample residuals
- gbm     HistGradientBoosting with quantile loss, one fit per (test year, q)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import (KEY, QUANTILES, SEED, TEST_YEARS, GBM_CATS, GBM_XCOLS,
                       OUT_DIR, build_features, load_series, test_points)

PROB_MODELS = ["clim", "naive", "ses", "gbm", "chronos"]


def qcols(model):
    return [f"{model}_q{int(q * 100)}" for q in QUANTILES]


def local_quantiles(points, series):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    qs = np.asarray(QUANTILES)
    out = {m: np.full((len(points), len(qs)), np.nan) for m in ["clim", "naive", "ses"]}
    for i, (k, y, _) in enumerate(points):
        yrs, vals = series[k]
        m = yrs < y
        pv = vals[m]
        out["clim"][i] = np.quantile(pv, qs)
        out["naive"][i] = np.clip(pv[-1] + np.quantile(np.diff(pv), qs), 0, None)
        try:
            fit = SimpleExpSmoothing(pv, initialization_method="estimated").fit()
            resid = pv - fit.fittedvalues
            out["ses"][i] = np.clip(float(fit.forecast(1)[0]) + np.quantile(resid, qs), 0, None)
        except Exception:
            out["ses"][i] = out["clim"][i]
    return out


def gbm_quantiles(res, series, country):
    from sklearn.ensemble import HistGradientBoostingRegressor

    feat = build_features(series, country)
    preds = {}  # (fnid, product, season, t, q) -> value
    for y in TEST_YEARS:
        tr, te = feat[feat["t"] < y], feat[feat["t"] == y]
        if te.empty:
            continue
        for q in QUANTILES:
            gbm = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                categorical_features=GBM_CATS, random_state=SEED)
            gbm.fit(tr[GBM_XCOLS], tr["y"])
            p = np.clip(gbm.predict(te[GBM_XCOLS]), 0, None)
            for row, v in zip(te.itertuples(index=False), p):
                preds[(row.fnid, row.product, row.season_name, row.t, q)] = v
        print(f"  gbm quantiles {y} done")
    out = np.full((len(res), len(QUANTILES)), np.nan)
    for i, r in enumerate(res.itertuples()):
        for j, q in enumerate(QUANTILES):
            out[i, j] = preds.get((r.fnid, r.product, r.season_name, r.year, q), np.nan)
    return out


def crps_pinball(y, F):
    """CRPS approximation: mean pinball loss over quantile levels, x2.
    y: (n,), F: (n, K) quantile forecasts (monotonized)."""
    F = np.sort(F, axis=1)
    qs = np.asarray(QUANTILES)[None, :]
    d = y[:, None] - F
    pin = np.where(d >= 0, qs * d, (qs - 1.0) * d)
    return 2.0 * pin.mean(axis=1)


def summarize(res, label):
    ref = res["crps_clim"]
    lines = []
    for m in PROB_MODELS:
        c = res[f"crps_{m}"]
        ok = c.notna()
        lines.append((m, c[ok].mean(), c[ok].sum() / ref[ok].sum(),
                      (c[ok] < ref[ok]).mean()))
    tbl = pd.DataFrame(lines, columns=["model", "CRPS", "relCRPS_vs_clim", "win_vs_clim"])
    print(f"\n=== CRPS {label} (n={len(res)}) ===")
    print(tbl.round(3).to_string(index=False))


def main():
    res = pd.read_parquet(OUT_DIR / "predictions.parquet")
    if "chronos_q50" not in res.columns:
        raise SystemExit("run_bench.py must be run with the chronos model first")
    series, country = load_series()
    points = test_points(series)
    assert len(points) == len(res), "predictions.parquet does not match protocol"

    print("building local baseline quantiles...")
    loc = local_quantiles(points, series)
    for m, arr in loc.items():
        for j, c in enumerate(qcols(m)):
            res[c] = arr[:, j]

    print("building gbm quantiles (54 fits)...")
    g = gbm_quantiles(res, series, country)
    for j, c in enumerate(qcols("gbm")):
        res[c] = g[:, j]

    y = res["y_true"].to_numpy()
    for m in PROB_MODELS:
        res[f"crps_{m}"] = crps_pinball(y, res[qcols(m)].to_numpy())

    summarize(res, "ALL")
    for prod in ["Maize", "Sorghum", "Millet"]:
        summarize(res[res["product"] == prod], prod)

    print("\nseries-block bootstrap on CRPS, P(chronos worse):")
    tmp = res.copy()
    for b in ["ses", "gbm", "clim"]:
        # reuse the MAE-based bootstrap by aliasing |err| with CRPS
        d = pd.DataFrame({"a": tmp["crps_chronos"], "b": tmp[f"crps_{b}"],
                          "k": tmp[KEY].astype(str).agg("|".join, axis=1)}).dropna()
        per = d.assign(diff=d["a"] - d["b"]).groupby("k")["diff"].mean().to_numpy()
        rng = np.random.default_rng(SEED)
        boots = rng.choice(per, size=(2000, len(per))).mean(axis=1)
        print(f"  vs {b}: {float((boots >= 0).mean()):.3f}")

    res.to_parquet(OUT_DIR / "predictions_quantiles.parquet", index=False)
    print(f"\nwrote {OUT_DIR / 'predictions_quantiles.parquet'}")


if __name__ == "__main__":
    main()
