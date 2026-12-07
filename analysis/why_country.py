"""Context descriptors per test point (trend R2, volatility, length, gaps) and their
relation to the TSFM gain by country. Writes out/why.parquet (input of cr_mixed.py).
Run from the repository root."""
import sys; sys.path.insert(0, '.')
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from run_bench import load_series, test_points
d = pd.read_parquet('out/predictions_all.parquet')
series, _ = load_series(); pts = test_points(series)
feat = []
for k, Y, _ in pts:
    yrs, vals = series[k]; m = yrs < Y; py, pv = yrs[m], vals[m]
    b, a = np.polyfit(py, pv, 1); fit = a + b * py; res = pv - fit
    r2 = 1 - res.var() / pv.var() if pv.var() > 0 else 0
    ac1 = np.corrcoef(res[:-1], res[1:])[0, 1] if len(res) > 2 else np.nan
    feat.append(dict(n_obs=len(pv), trend_r2=r2, slope_pct=100 * b / pv.mean(),
                     cv=pv.std() / pv.mean(), ac1=ac1,
                     gap_frac=1 - len(pv) / (py[-1] - py[0] + 1),
                     yoy=np.mean(np.abs(np.diff(pv))) / pv.mean(),
                     recency=Y - py[-1]))
f = pd.DataFrame(feat); d = pd.concat([d.reset_index(drop=True), f], axis=1)
d['sid'] = d.fnid + d['product'] + d.season_name
sm = d.groupby('sid').y_true.transform('mean')
for b in ['theta', 'gbm', 'gbm_tuned']:
    d['g_' + b] = 100 * ((d[b] - d.y_true).abs() - (d.chronos_base - d.y_true).abs()) / sm
cols = ['n_obs', 'trend_r2', 'slope_pct', 'cv', 'ac1', 'gap_frac', 'yoy', 'recency']
agg = d.groupby('country').agg(n=('y_true', 'size'), **{c: (c, 'median') for c in cols},
                               g_theta=('g_theta', 'mean'), g_gbm=('g_gbm', 'mean'), g_gbm_tuned=('g_gbm_tuned', 'mean'))
print(agg.round(2).sort_values('trend_r2').to_string())
print("\ncountry-level Spearman of gain with features:")
print(agg[cols + ['g_theta', 'g_gbm', 'g_gbm_tuned']].corr('spearman')[['g_theta', 'g_gbm', 'g_gbm_tuned']].loc[cols].round(2))
d.to_parquet('out/why.parquet')
