"""Impact analyses, all from existing prediction files:

A. Survivorship sensitivity:
   - attrition: series with >=8-obs context in year Y but NO observed outcome
     (the points excluded by the protocol);
   - was the last observed year before dropout anomalously bad?
   - worst-case bound: generate bolt-base bad-year probabilities for those
     unobserved (series, Y) pairs; if ALL of them were bad years, what
     fraction would the operating-point alarm have flagged anyway?

B. Operational operating point (raw bad-year task, base rate 0.218):
   precision / recall / F1 at a fixed alert budget (flag rate = base rate),
   and recall at 10% / 20% false-positive rate, per model.

C. Imputation/QC sensitivity: relMAE of the leaders excluding test points
   whose source record carries a QC flag (outlier or low-variance), and
   excluding "suspiciously smooth" series (>=4-year runs of identical or
   perfectly linear values in the context).

Writes out/aaai_impact.json.
Run: python exp_aaai_impact.py
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from run_bench import (KEY, MIN_HIST, OUT_DIR, QUANTILES, ROOT, SEED, TEST_YEARS,
                       load_series, test_points)

res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, _ = load_series()
points = test_points(series)
assert len(points) == len(res)
out = {}
qs = np.asarray(QUANTILES)

# ---------------------------------------------------------------- A. survivorship
missing = []  # (k, Y): context-eligible but outcome unobserved
for k, (yrs, vals) in series.items():
    for Y in TEST_YEARS:
        if (yrs < Y).sum() >= MIN_HIST and not (yrs == Y).any():
            missing.append((k, Y))
out["unobserved_eligible_pairs"] = len(missing)
out["observed_pairs"] = len(points)
out["attrition_rate"] = round(len(missing) / (len(missing) + len(points)), 4)

# last observed anomaly before a missing year vs before an observed year
def last_anom(k, Y):
    yrs, vals = series[k]
    m = yrs < Y
    pv = vals[m]
    if len(pv) < 3:
        return np.nan
    return (pv[-1] - pv[:-1].mean()) / (pv[:-1].std() + 1e-9)

anom_missing = np.array([last_anom(k, Y) for k, Y in missing])
anom_observed = np.array([last_anom(k, Y) for k, Y, _ in points])
out["last_anomaly_before_missing_mean"] = round(float(np.nanmean(anom_missing)), 3)
out["last_anomaly_before_observed_mean"] = round(float(np.nanmean(anom_observed)), 3)
out["frac_missing_after_bad_lastobs"] = round(float(np.nanmean(anom_missing < -0.5)), 3)
out["frac_observed_after_bad_lastobs"] = round(float(np.nanmean(anom_observed < -0.5)), 3)

# worst-case coverage: bolt-base P(bad) for the unobserved pairs
thr_pts = np.empty(len(points))
for i, (k, Y, _) in enumerate(points):
    yrs, vals = series[k]
    thr_pts[i] = np.percentile(vals[yrs < Y], 20)
bad = (res["y_true"].to_numpy() < thr_pts).astype(int)
F = np.sort(res[[f"chronos_base_q{int(q*100)}" for q in QUANTILES]].to_numpy(), axis=1)
pbad_obs = np.array([np.interp(thr_pts[i], F[i], qs, left=0.05, right=0.95)
                     for i in range(len(points))])

# operating threshold: flag rate = base rate on observed points
flag_rate = bad.mean()
tau = np.quantile(pbad_obs, 1 - flag_rate)

# predictions for missing pairs need a chronos-base pass on their contexts
import torch
from chronos import BaseChronosPipeline
pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base",
                                           device_map="cpu", dtype=torch.float32)
pb_miss = np.full(len(missing), np.nan)
thr_miss = np.empty(len(missing))
ctxs = []
for j, (k, Y) in enumerate(missing):
    yrs, vals = series[k]
    m = yrs < Y
    py, pv = yrs[m], vals[m]
    thr_miss[j] = np.percentile(pv, 20)
    s = pd.Series(np.nan, index=np.arange(py[0], py[-1] + 1))
    s.loc[py] = pv
    ctxs.append(torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32))
for i in range(0, len(ctxs), 256):
    q, _ = pipe.predict_quantiles(ctxs[i:i+256], prediction_length=1,
                                  quantile_levels=list(QUANTILES))
    Fm = np.sort(np.clip(q[:, 0, :].numpy(), 0, None), axis=1)
    for j in range(Fm.shape[0]):
        pb_miss[i+j] = np.interp(thr_miss[i+j], Fm[j], qs, left=0.05, right=0.95)
out["worstcase_flagged_frac_of_missing"] = round(float((pb_miss >= tau).mean()), 3)
out["operating_threshold"] = round(float(tau), 4)
print("survivorship done", flush=True)

# ---------------------------------------------------------------- B. operating points
from sklearn.metrics import roc_curve

def pbad_of(prefix):
    Fp = np.sort(res[[f"{prefix}_q{int(q*100)}" for q in QUANTILES]].to_numpy(), axis=1)
    return np.array([np.interp(thr_pts[i], Fp[i], qs, left=0.05, right=0.95)
                     for i in range(len(points))])

ops = {}
for m in ["chronos_base", "chronos", "ses", "gbm", "naive"]:
    p = pbad_of(m)
    t = np.quantile(p, 1 - flag_rate)
    flagged = p >= t
    tp = int((flagged & (bad == 1)).sum())
    prec = tp / max(flagged.sum(), 1)
    rec = tp / bad.sum()
    fpr_c, tpr_c, _ = roc_curve(bad, p)
    rec_at_fpr10 = float(np.interp(0.10, fpr_c, tpr_c))
    rec_at_fpr20 = float(np.interp(0.20, fpr_c, tpr_c))
    ops[m] = {"flag_rate": round(float(flagged.mean()), 3),
              "precision": round(prec, 3), "recall": round(rec, 3),
              "recall_at_10pct_FPR": round(rec_at_fpr10, 3),
              "recall_at_20pct_FPR": round(rec_at_fpr20, 3)}
out["operating_points"] = ops
print("operating points done", flush=True)

# ---------------------------------------------------------------- C. QC / smoothness sensitivity
tgt = pd.read_parquet(ROOT / "data" / "experiment_targets_v1.2.parquet")
tgt = tgt.groupby(KEY + ["harvest_year"], as_index=False)["qc_flag"].max()
mrg = res.merge(tgt.rename(columns={"harvest_year": "year"}),
                on=KEY + ["year"], how="left")
qc_bad = (mrg["qc_flag"].fillna(0) > 0).to_numpy()
out["test_points_qc_flagged"] = int(qc_bad.sum())

def smooth_context(k, Y):
    """>=4-year run of identical or perfectly collinear values in context."""
    yrs, vals = series[k]
    pv = vals[yrs < Y]
    if len(pv) < 4:
        return False
    d = np.diff(pv)
    for i in range(len(d) - 2):
        if np.allclose(d[i:i+3], d[i], rtol=1e-6, atol=1e-9):
            return True
    return False

smooth = np.array([smooth_context(k, Y) for k, Y, _ in points])
out["test_points_smooth_context"] = int(smooth.sum())
out["smooth_context_frac"] = round(float(smooth.mean()), 3)

clim_abs = (res["clim"] - res["y_true"]).abs()
for label, mask in [("all", np.ones(len(res), bool)),
                    ("no_qcflag", ~qc_bad),
                    ("no_smooth", ~smooth),
                    ("no_qc_no_smooth", ~qc_bad & ~smooth)]:
    sub = {}
    for m in ["theta", "gbm", "chronos_base", "bolt_ft"]:
        e = (res[m] - res["y_true"]).abs()[mask]
        sub[m] = round(float(e.sum() / clim_abs[mask].sum()), 4)
    sub["n"] = int(mask.sum())
    out[f"relMAE_{label}"] = sub
print("qc sensitivity done", flush=True)

with open(OUT_DIR / "aaai_impact.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
