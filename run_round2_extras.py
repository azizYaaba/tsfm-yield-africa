"""Further robustness checks, all from existing prediction files:

1. Bad-year: clip-fraction per model; AUC sensitivity (clip 0/1 vs 0.05/0.95);
   full model field (incl. bolt-base, Chronos-2, Moirai-2, TimesFM-2.5);
   DETRENDED bad-year definition (below P20 of per-series OLS-trend residuals);
   AUC-difference CIs for bolt-base vs SES and GBM.
2. Inference: two-sided p-values, Holm over the family of FOUR large TSFMs
   vs GBM, 20k draws for headline tests, year-only sign counts (6 years),
   two-way (series + year) bootstrap.
3. Equal-weight combination baseline: mean(Theta, SES, damped Holt).
4. Diagnostics: interior-gap frequency; MASE averaged within series first;
   per-country relMAE sign table (bolt-base vs Theta and GBM).

Writes out/round2_extras.json.
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import KEY, OUT_DIR, QUANTILES, SEED, load_series, test_points

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, country = load_series()
points = test_points(series)
assert len(points) == len(res)
y = res["y_true"].to_numpy()
qs = np.asarray(QUANTILES)
out = {}
skeys = res[KEY].astype(str).agg("|".join, axis=1).to_numpy()
years = res["year"].to_numpy()

# ---------------------------------------------------------------- thresholds
thr_raw = np.empty(len(points))
thr_dt = np.empty(len(points))
gaps = 0
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    m = yrs < Y
    py, pv = yrs[m], vals[m]
    thr_raw[i] = np.percentile(pv, 20)
    b, a = np.polyfit(py, pv, 1)
    resid = pv - (b * py + a)
    thr_dt[i] = b * Y + a + np.percentile(resid, 20)
    if (np.diff(py) > 1).any():
        gaps += 1
out["contexts_with_interior_gaps"] = int(gaps)
out["gap_fraction"] = round(gaps / len(points), 4)
bad_raw = (y < thr_raw).astype(int)
bad_dt = (y < np.maximum(thr_dt, 0)).astype(int)
out["badyear_base_rate_raw"] = float(bad_raw.mean())
out["badyear_base_rate_detrended"] = float(bad_dt.mean())

# ---------------------------------------------------------------- bad-year AUCs
from sklearn.metrics import roc_auc_score

PROB_MODELS = ["ses", "gbm", "chronos", "chronos_base", "chronos2",
               "moirai2_small", "timesfm25"]

def probs(prefix, thr, lo, hi):
    F = np.sort(res[[f"{prefix}_q{int(q*100)}" for q in QUANTILES]].to_numpy(), axis=1)
    p = np.array([np.interp(thr[i], F[i], qs, left=lo, right=hi)
                  for i in range(len(F))])
    clip_frac = float(((p == lo) | (p == hi)).mean())
    return p, clip_frac

for m in PROB_MODELS:
    p05, cf = probs(m, thr_raw, 0.05, 0.95)
    p00, _ = probs(m, thr_raw, 0.0, 1.0)
    pdt, _ = probs(m, thr_dt, 0.05, 0.95)
    out[f"clipfrac_{m}"] = round(cf, 4)
    out[f"AUCraw05_{m}"] = round(float(roc_auc_score(bad_raw, p05)), 4)
    out[f"AUCraw00_{m}"] = round(float(roc_auc_score(bad_raw, p00)), 4)
    out[f"AUCdetrended_{m}"] = round(float(roc_auc_score(bad_dt, pdt)), 4)
print("bad-year AUCs done", flush=True)

def auc_diff_ci(a, b, thr, badv, n_boot=2000):
    rng = np.random.default_rng(SEED)
    pa, _ = probs(a, thr, 0.05, 0.95)
    pb, _ = probs(b, thr, 0.05, 0.95)
    uniq = np.unique(skeys)
    idx_by = {u: np.where(skeys == u)[0] for u in uniq}
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[u] for u in rng.choice(uniq, len(uniq))])
        if badv[idx].min() == badv[idx].max():
            continue
        diffs.append(roc_auc_score(badv[idx], pa[idx]) -
                     roc_auc_score(badv[idx], pb[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "p_onesided": round(float((np.array(diffs) <= 0).mean()), 4)}

for b in ["ses", "gbm"]:
    out[f"AUCdiff_base_vs_{b}_raw"] = auc_diff_ci("chronos_base", b, thr_raw, bad_raw)
    out[f"AUCdiff_base_vs_{b}_detrended"] = auc_diff_ci("chronos_base", b, thr_dt, bad_dt)
print("AUC CIs done", flush=True)

# ---------------------------------------------------------------- combination baseline
res["combo"] = res[["theta", "ses", "holt_damped"]].mean(axis=1)
clim_abs = (res["clim"] - res["y_true"]).abs()
out["relMAE_combo"] = round(float((res["combo"] - res["y_true"]).abs().sum()
                                  / clim_abs.sum()), 4)

# ---------------------------------------------------------------- inference
def boot_p(a, b, n_boot, two_way=False):
    """One-sided P(a worse-or-equal b). Series-block, or two-way series+year."""
    rng = np.random.default_rng(SEED)
    d = ((res[a] - res["y_true"]).abs() - (res[b] - res["y_true"]).abs()).to_numpy()
    uniq_s = np.unique(skeys)
    uniq_y = np.unique(years)
    stats = []
    if not two_way:
        per = pd.DataFrame({"d": d, "k": skeys}).groupby("k")["d"].mean().to_numpy()
        boots = rng.choice(per, size=(n_boot, len(per))).mean(axis=1)
        return float((boots >= 0).mean())
    cell = pd.DataFrame({"d": d, "s": skeys, "t": years})
    piv = cell.pivot_table(index="s", columns="t", values="d")
    M = piv.to_numpy()
    for _ in range(n_boot):
        si = rng.integers(0, M.shape[0], M.shape[0])
        yi = rng.integers(0, M.shape[1], M.shape[1])
        sub = M[np.ix_(si, yi)]
        stats.append(np.nanmean(sub))
    return float((np.asarray(stats) >= 0).mean())

FAMILY = ["chronos_base", "chronos2", "moirai2_small", "timesfm25"]
fam = {}
for a in FAMILY:
    p1 = boot_p(a, "gbm", 20000)
    fam[a] = {"one_sided_20k": round(p1, 4), "two_sided_20k": round(min(2 * min(p1, 1 - p1), 1.0), 4),
              "two_way": round(boot_p(a, "gbm", 4000, two_way=True), 4)}
# Holm over the family of four (one-sided)
ps = sorted((v["one_sided_20k"], k) for k, v in fam.items())
adj, run = {}, 0.0
for r, (p, k) in enumerate(ps):
    run = max(run, min(p * (len(ps) - r), 1.0))
    adj[k] = round(run, 4)
for k in fam:
    fam[k]["holm4_one_sided"] = adj[k]
out["family_vs_gbm"] = fam
# combo vs TSFMs
out["p_series_base_vs_combo"] = round(boot_p("chronos_base", "combo", 20000), 4)
out["relMAE_check_combo_vs"] = {m: round(float((res[m] - res.y_true).abs().sum() / clim_abs.sum()), 4)
                                for m in ["combo", "theta", "chronos_base"]}
# year-only sign counts
for a in FAMILY:
    d = ((res[a] - res["y_true"]).abs() - (res["gbm"] - res["y_true"]).abs())
    ym = pd.DataFrame({"d": d, "t": years}).groupby("t")["d"].mean()
    out[f"year_signs_{a}_vs_gbm"] = f"{int((ym < 0).sum())}/6 years negative"
print("inference done", flush=True)

# ---------------------------------------------------------------- MASE per-series + per-country
scale = np.empty(len(points))
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    pv = vals[yrs < Y]
    scale[i] = np.abs(np.diff(pv)).mean()
scale = np.where(scale < 1e-9, np.nan, scale)
out["mase_dropped_points"] = int(np.isnan(scale).sum())
for m in ["theta", "ses", "gbm", "combo", "chronos", "chronos_base",
          "moirai2_small", "timesfm25", "chronos2"]:
    pm = (res[m] - res["y_true"]).abs() / scale
    per_series = pd.DataFrame({"v": pm, "k": skeys}).groupby("k")["v"].mean()
    out[f"MASEseries_{m}"] = round(float(per_series.mean()), 4)

cty = {}
for c, g in res.groupby("country"):
    ca = (g["clim"] - g["y_true"]).abs().sum()
    rel = lambda m: float((g[m] - g["y_true"]).abs().sum() / ca)
    cty[c] = {"n": len(g), "base": round(rel("chronos_base"), 3),
              "theta": round(rel("theta"), 3), "gbm": round(rel("gbm"), 3)}
out["per_country"] = cty
out["base_beats_theta_countries"] = sum(1 for v in cty.values() if v["base"] < v["theta"])
out["base_beats_gbm_countries"] = sum(1 for v in cty.values() if v["base"] < v["gbm"])
out["n_countries"] = len(cty)

with open(OUT_DIR / "round2_extras.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "per_country"}, indent=2))
