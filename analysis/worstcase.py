"""Worst-case survivorship bound for bad-year detection: score Chronos-Bolt base on
the unobserved unit-level gaps as if each were a bad year. Needs out/attrition.parquet
(from attrition.py). Run from the repository root."""
import sys; sys.path.insert(0, '.')
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from chronos import BaseChronosPipeline
from run_bench import OUT_DIR, QUANTILES, load_series, test_points
qs = np.asarray(QUANTILES)
res = pd.read_parquet(OUT_DIR / "predictions_all.parquet")
series, _ = load_series(); points = test_points(series)
att = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else 'out/attrition.parquet')
cy = att.groupby(['country','product','season','Y']).rep.transform('any')
ul = att[~att.rep & cy]
thr = np.array([np.percentile(series[k][1][series[k][0] < Y], 20) for k, Y, _ in points])
bad = (res.y_true.to_numpy() < thr).astype(int)
F = np.sort(res[[f"chronos_base_q{int(q*100)}" for q in qs]].to_numpy(), axis=1)
p_obs = np.array([np.interp(thr[i], F[i], qs, left=.05, right=.95) for i in range(len(F))])
tau = np.quantile(p_obs, 1 - bad.mean())
pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cpu", dtype=torch.float32)
ctx, thm = [], []
for r in ul.itertuples():
    yrs, vals = series[(r.fnid, r.product, r.season)]; m = yrs < r.Y
    s = pd.Series(np.nan, index=np.arange(yrs[m][0], yrs[m][-1] + 1)); s.loc[yrs[m]] = vals[m]
    ctx.append(torch.tensor(s.interpolate().to_numpy(), dtype=torch.float32)); thm.append(np.percentile(vals[m], 20))
q, _ = pipe.predict_quantiles(ctx, prediction_length=1, quantile_levels=list(qs))
Fm = np.sort(np.clip(q[:, 0, :].numpy(), 0, None), axis=1)
p_m = np.array([np.interp(thm[j], Fm[j], qs, left=.05, right=.95) for j in range(len(thm))])
for name, sel in [("unit-level 765", np.ones(len(ul), bool)), ("fresh dropouts (gap==1)", (ul.gap == 1).to_numpy())]:
    pm = p_m[sel]; n = sel.sum()
    rec0 = (p_obs[bad == 1] >= tau).mean()
    rec = ((p_obs[bad == 1] >= tau).sum() + (pm >= tau).sum()) / (bad.sum() + n)
    auc0 = roc_auc_score(bad, p_obs); auc = roc_auc_score(np.r_[bad, np.ones(n)], np.r_[p_obs, pm])
    print(f"{name}: n={n}, flagged {(pm>=tau).mean():.3f}; recall {rec0:.3f}->{rec:.3f}; AUC {auc0:.3f}->{auc:.3f}")
