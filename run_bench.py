"""TSFM benchmark: zero-shot foundation models vs local & global forecasters
on annual subnational yield series (HarvestStat-Africa).

Protocol is frozen in README.md: rolling-origin one-step-ahead, test years
2019-2024, >=8 observed years of history per test point, every model sees only
years < Y. Run from the repo root.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
TARGETS = ROOT / "data" / "experiment_targets_v1.2.parquet"
OUT_DIR = Path(__file__).resolve().parent / "out"

TEST_YEARS = range(2019, 2025)
MIN_HIST = 8
KEY = ["fnid", "product", "season_name"]
LOCAL_MODELS = ["naive", "clim", "clim5", "trend", "ses"]
ALL_MODELS = LOCAL_MODELS + ["gbm", "chronos"]
CHRONOS_MODEL = "amazon/chronos-bolt-small"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SEED = 0


def load_series():
    df = pd.read_parquet(TARGETS)
    df = df.dropna(subset=["yield"])
    df = df[(df["yield"] > 0) & (df["harvest_year"] <= max(TEST_YEARS))]
    df = df.groupby(KEY + ["country", "harvest_year"], as_index=False)["yield"].mean()
    series, country = {}, {}
    for k, g in df.groupby(KEY + ["country"]):
        g = g.sort_values("harvest_year")
        series[k[:3]] = (g["harvest_year"].to_numpy(), g["yield"].to_numpy())
        country[k[:3]] = k[3]
    return series, country


def test_points(series):
    pts = []
    for k, (yrs, vals) in series.items():
        for y in TEST_YEARS:
            if (yrs < y).sum() >= MIN_HIST and (yrs == y).any():
                pts.append((k, y, float(vals[yrs == y][0])))
    return pts


def run_local(points, series, country):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    rows = []
    for k, y, y_true in points:
        yrs, vals = series[k]
        m = yrs < y
        py, pv = yrs[m], vals[m]
        pred = {
            "naive": pv[-1],
            "clim": pv.mean(),
            "clim5": pv[-5:].mean(),
        }
        b, a = np.polyfit(py, pv, 1)
        pred["trend"] = max(b * y + a, 0.0)
        try:
            fit = SimpleExpSmoothing(pv, initialization_method="estimated").fit()
            pred["ses"] = max(float(fit.forecast(1)[0]), 0.0)
        except Exception:
            pred["ses"] = pred["clim"]
        rows.append({"fnid": k[0], "product": k[1], "season_name": k[2],
                     "country": country[k], "year": y, "y_true": y_true, **pred})
    return pd.DataFrame(rows)


GBM_CATS = ["product", "season_name", "country"]
GBM_XCOLS = ["lag1", "lag2", "lag3", "mean", "std", "cv",
             "slope", "trend_pred", "n", "gap"] + GBM_CATS


def build_features(series, country, horizon=1):
    """One row per (series, target year t) with >=4 observations up to t-horizon."""
    rows = []
    for k, (yrs, vals) in series.items():
        for i, t in enumerate(yrs):
            m = yrs <= t - horizon
            if m.sum() < 4:
                continue
            py, pv = yrs[m], vals[m]
            b, a = np.polyfit(py, pv, 1)
            rows.append({"fnid": k[0], "product": k[1], "season_name": k[2],
                         "country": country[k], "t": int(t),
                         "lag1": pv[-1], "lag2": pv[-2], "lag3": pv[-3],
                         "mean": pv.mean(), "std": pv.std(),
                         "cv": pv.std() / max(pv.mean(), 1e-6),
                         "slope": b, "trend_pred": b * t + a,
                         "n": int(m.sum()), "gap": int(t - py[-1]),
                         "y": vals[i]})
    feat = pd.DataFrame(rows)
    for c in GBM_CATS:
        feat[c] = feat[c].astype("category")
    return feat


def run_gbm(res, series, country):
    from sklearn.ensemble import HistGradientBoostingRegressor

    feat = build_features(series, country)
    preds = {}
    for y in TEST_YEARS:
        tr, te = feat[feat["t"] < y], feat[feat["t"] == y]
        if te.empty:
            continue
        gbm = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05,
            categorical_features=GBM_CATS, random_state=SEED)
        gbm.fit(tr[GBM_XCOLS], tr["y"])
        p = np.clip(gbm.predict(te[GBM_XCOLS]), 0, None)
        for row, v in zip(te.itertuples(index=False), p):
            preds[(row.fnid, row.product, row.season_name, row.t)] = v
    res["gbm"] = [preds.get((r.fnid, r.product, r.season_name, r.year), np.nan)
                  for r in res.itertuples()]
    return res


def run_chronos(res, points, series):
    import torch
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(
        CHRONOS_MODEL, device_map="cpu", dtype=torch.float32)

    def context(k, y):
        yrs, vals = series[k]
        m = yrs < y
        py, pv = yrs[m], vals[m]
        s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
        s.loc[py] = pv
        return torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32)

    qcols = [f"chronos_q{int(q * 100)}" for q in QUANTILES]
    out = np.full((len(points), len(QUANTILES)), np.nan)
    batch = 256
    for i in range(0, len(points), batch):
        chunk = points[i:i + batch]
        q, _ = pipe.predict_quantiles(
            context=[context(k, y) for k, y, _ in chunk],
            prediction_length=1, quantile_levels=QUANTILES)
        out[i:i + len(chunk)] = np.clip(q[:, 0, :].numpy(), 0, None)
    for j, c in enumerate(qcols):
        res[c] = out[:, j]
    res["chronos"] = res["chronos_q50"]
    return res


def block_bootstrap(res, a, b, n_boot=2000):
    """P(model a is worse-or-equal to b), resampling whole series."""
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs())
    per = (pd.DataFrame({"d": d, "k": res[KEY].astype(str).agg("|".join, axis=1)})
           .dropna().groupby("k")["d"].mean().to_numpy())
    boots = rng.choice(per, size=(n_boot, len(per))).mean(axis=1)
    return float((boots >= 0).mean())


def summarize(res, models, label):
    clim_abs = (res["clim"] - res["y_true"]).abs()
    lines = []
    for m in models:
        e = (res[m] - res["y_true"]).abs()
        ok = e.notna()
        lines.append((m, e[ok].mean(),
                      e[ok].sum() / clim_abs[ok].sum(),
                      (e[ok] < clim_abs[ok]).mean()))
    tbl = pd.DataFrame(lines, columns=["model", "MAE", "relMAE_vs_clim", "win_vs_clim"])
    print(f"\n=== {label} (n={len(res)}) ===")
    print(tbl.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(ALL_MODELS),
                    help=f"comma list among {ALL_MODELS}")
    args = ap.parse_args()
    models = [m for m in args.models.split(",") if m]
    unknown = set(models) - set(ALL_MODELS)
    if unknown:
        raise SystemExit(f"unknown models: {sorted(unknown)}")

    series, country = load_series()
    points = test_points(series)
    print(f"series={len(series)}  test points={len(points)}")

    res = run_local(points, series, country)
    if "gbm" in models:
        res = run_gbm(res, series, country)
        print("global gbm done")
    if "chronos" in models:
        res = run_chronos(res, points, series)
        print("chronos done")

    present = [m for m in ALL_MODELS if m in res.columns and m in set(models) | set(LOCAL_MODELS)]
    summarize(res, present, "ALL")
    for prod in ["Maize", "Sorghum", "Millet"]:
        summarize(res[res["product"] == prod], present, prod)

    if "chronos" in res.columns:
        print("\nseries-block bootstrap, P(chronos worse):")
        for b in ["ses", "gbm", "naive"]:
            if b in res.columns:
                print(f"  vs {b}: {block_bootstrap(res, 'chronos', b):.3f}")

    OUT_DIR.mkdir(exist_ok=True)
    res.to_parquet(OUT_DIR / "predictions.parquet", index=False)
    print(f"\nwrote {OUT_DIR / 'predictions.parquet'}")


if __name__ == "__main__":
    main()
