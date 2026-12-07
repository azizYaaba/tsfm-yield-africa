"""Bad-year detection: can the probabilistic forecasts flag low-tail years?

A test point is a "bad year" if its observed yield falls below the 20th
percentile of the series' past values (same past as the forecast context, so
the threshold itself is leakage-free). Each model's predicted probability of a
bad year is read off its 9-quantile forecast by interpolating the CDF at the
threshold. Scored with ROC AUC and Brier score.

Reads out/predictions_quantiles.parquet; writes out/badyear_scores.csv.
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import OUT_DIR, QUANTILES, load_series, test_points

MODELS = ["clim", "naive", "ses", "gbm", "chronos"]
PCTL = 20


def cdf_at(F, x):
    """P(Y <= x) from 9 quantile values F (n,9), linear interp, clipped tails."""
    qs = np.asarray(QUANTILES)
    F = np.sort(F, axis=1)
    p = np.empty(len(F))
    for i in range(len(F)):
        p[i] = np.interp(x[i], F[i], qs, left=0.05, right=0.95)
    return p


def main():
    from sklearn.metrics import brier_score_loss, roc_auc_score

    res = pd.read_parquet(OUT_DIR / "predictions_quantiles.parquet")
    series, _ = load_series()
    points = test_points(series)
    assert len(points) == len(res)

    thr = np.empty(len(points))
    for i, (k, y, _) in enumerate(points):
        yrs, vals = series[k]
        thr[i] = np.percentile(vals[yrs < y], PCTL)
    res["threshold"] = thr
    res["bad"] = (res["y_true"] < thr).astype(int)
    print(f"n={len(res)}  bad-year base rate={res['bad'].mean():.3f}")

    lines = []
    for m in MODELS:
        F = res[[f"{m}_q{int(q * 100)}" for q in QUANTILES]].to_numpy()
        p = cdf_at(F, thr)
        res[f"pbad_{m}"] = p
        lines.append((m, roc_auc_score(res["bad"], p),
                      brier_score_loss(res["bad"], p)))
    tbl = pd.DataFrame(lines, columns=["model", "AUC", "Brier"])
    print("\n=== bad-year detection (yield < past P20) ===")
    print(tbl.round(3).to_string(index=False))

    for prod in ["Maize", "Sorghum", "Millet"]:
        sub = res[res["product"] == prod]
        lines = [(m, roc_auc_score(sub["bad"], sub[f"pbad_{m}"])) for m in MODELS]
        print(f"\n{prod} (n={len(sub)}, base rate {sub['bad'].mean():.3f}) — AUC:")
        print(pd.DataFrame(lines, columns=["model", "AUC"]).round(3).to_string(index=False))

    cols = (["fnid", "product", "season_name", "country", "year", "y_true",
             "threshold", "bad"] + [f"pbad_{m}" for m in MODELS])
    res[cols].to_csv(OUT_DIR / "badyear_scores.csv", index=False)
    print(f"\nwrote {OUT_DIR / 'badyear_scores.csv'}")


if __name__ == "__main__":
    main()
