"""Lead-time benchmark: forecast accuracy at horizons 1-3 years.

Same frozen protocol as run_bench.py, but for horizon h the forecast for target
year Y may only use observations from years <= Y - h. Eligibility: >=8 observed
years at or before Y-h, and an observed yield in Y. Models: clim, naive, ses,
gbm (refit per horizon x test year), chronos-bolt-small (prediction_length=h).

Writes out/predictions_horizon.parquet.
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import (GBM_CATS, GBM_XCOLS, KEY, MIN_HIST, OUT_DIR, QUANTILES,
                       SEED, TEST_YEARS, build_features, load_series)

HORIZONS = [1, 2, 3]
CHRONOS_MODEL = "amazon/chronos-bolt-small"


def horizon_points(series, h):
    pts = []
    for k, (yrs, vals) in series.items():
        for y in TEST_YEARS:
            if (yrs <= y - h).sum() >= MIN_HIST and (yrs == y).any():
                pts.append((k, y, float(vals[yrs == y][0])))
    return pts


def main():
    import torch
    from chronos import BaseChronosPipeline
    from sklearn.ensemble import HistGradientBoostingRegressor
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    series, country = load_series()
    pipe = BaseChronosPipeline.from_pretrained(CHRONOS_MODEL, device_map="cpu",
                                               dtype=torch.float32)
    frames = []
    for h in HORIZONS:
        points = horizon_points(series, h)
        print(f"h={h}: {len(points)} test points", flush=True)
        rows = []
        for k, y, y_true in points:
            yrs, vals = series[k]
            m = yrs <= y - h
            pv = vals[m]
            row = {"fnid": k[0], "product": k[1], "season_name": k[2],
                   "country": country[k], "year": y, "h": h, "y_true": y_true,
                   "naive": pv[-1], "clim": pv.mean()}
            try:
                fit = SimpleExpSmoothing(pv, initialization_method="estimated").fit()
                row["ses"] = max(float(fit.forecast(h)[-1]), 0.0)
            except Exception:
                row["ses"] = row["clim"]
            rows.append(row)
        res = pd.DataFrame(rows)

        # global GBM, features truncated at t-h, refit per test year
        feat = build_features(series, country, horizon=h)
        preds = {}
        for y in TEST_YEARS:
            tr, te = feat[feat["t"] < y], feat[feat["t"] == y]
            if te.empty:
                continue
            gbm = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05,
                categorical_features=GBM_CATS, random_state=SEED)
            gbm.fit(tr[GBM_XCOLS], tr["y"])
            for r, v in zip(te.itertuples(index=False),
                            np.clip(gbm.predict(te[GBM_XCOLS]), 0, None)):
                preds[(r.fnid, r.product, r.season_name, r.t)] = v
        res["gbm"] = [preds.get((r.fnid, r.product, r.season_name, r.year), np.nan)
                      for r in res.itertuples()]

        # chronos: context up to y-h, take step h of the median path
        def context(k, y):
            yrs, vals = series[k]
            m = yrs <= y - h
            py, pv = yrs[m], vals[m]
            s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
            s.loc[py] = pv
            return torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32)

        out = np.full(len(points), np.nan)
        for i in range(0, len(points), 256):
            chunk = points[i:i + 256]
            q, _ = pipe.predict_quantiles(
                context=[context(k, y) for k, y, _ in chunk],
                prediction_length=h, quantile_levels=[0.5])
            out[i:i + len(chunk)] = np.clip(q[:, h - 1, 0].numpy(), 0, None)
        res["chronos"] = out
        frames.append(res)
        print(f"h={h} done", flush=True)

    allres = pd.concat(frames, ignore_index=True)
    models = ["naive", "clim", "ses", "gbm", "chronos"]
    for h in HORIZONS:
        sub = allres[allres["h"] == h]
        clim_abs = (sub["clim"] - sub["y_true"]).abs()
        lines = []
        for m in models:
            e = (sub[m] - sub["y_true"]).abs()
            ok = e.notna()
            lines.append((m, e[ok].mean(), e[ok].sum() / clim_abs[ok].sum()))
        print(f"\n=== horizon {h} (n={len(sub)}) ===")
        print(pd.DataFrame(lines, columns=["model", "MAE", "relMAE_vs_clim"])
              .round(3).to_string(index=False))

    allres.to_parquet(OUT_DIR / "predictions_horizon.parquet", index=False)
    print(f"\nwrote {OUT_DIR / 'predictions_horizon.parquet'}")


if __name__ == "__main__":
    main()
