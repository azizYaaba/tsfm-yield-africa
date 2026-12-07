"""Full result tables (all models, per crop, per country). Reads out/predictions_all.parquet,
writes out/camera_ready.json. Run from the repository root."""
import sys, json, warnings; sys.path.insert(0, '.'); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from run_bench import load_series, test_points, QUANTILES
d = pd.read_parquet('out/predictions_all.parquet')
import os
TAB = []
if os.path.exists('out/predictions_tabpfn.parquet'):
    t = pd.read_parquet('out/predictions_tabpfn.parquet')
    assert (t.fnid.values == d.fnid.values).all() and (t.year.values == d.year.values).all()
    new = [c for c in t.columns if c.startswith(('tabpfn', 'crps_tabpfn'))]
    d = pd.concat([d, t[new]], axis=1); TAB = [c for c in new if not c.startswith('crps_') and '_q' not in c]
series, _ = load_series(); pts = test_points(series)
assert len(pts) == len(d) and all(p[1] == y for p, y in zip(pts, d.year))
POINT = ['clim','naive','clim5','trend','ses','holt_damped','rwd','theta','autoets','autoarima','autotheta',
         'gbm','gbm_tuned','deepar','chronos_tiny','chronos_mini','chronos','chronos_base','chronos2',
         'moirai11_small','moirai11_base','moirai11_large','moirai2_small','timesfm25','bolt_ft']
POINT += TAB
d['combo'] = d[['theta','ses','holt_damped']].mean(axis=1); POINT.insert(8, 'combo')
QM = ['clim','naive','ses','gbm','deepar','chronos_tiny','chronos_mini','chronos','chronos_base','chronos2',
      'moirai11_small','moirai11_base','moirai11_large','moirai2_small','timesfm25','bolt_ft']
QM += TAB
y = d.y_true
def stats(g):
    o = {}
    ec = (g.clim - g.y_true)
    for m in POINT:
        e = g[m] - g.y_true
        o[m] = dict(MAE=float(e.abs().mean()), relMAE=float(e.abs().sum()/ec.abs().sum()),
                    RMSE=float(np.sqrt((e**2).mean())), relRMSE=float(np.sqrt((e**2).mean()/(ec**2).mean())),
                    bias=float(e.mean()))
        if 'crps_'+m in g: o[m]['relCRPS'] = float(g['crps_'+m].sum()/g.crps_clim.sum())
    return o
out = {'pooled': stats(d), 'n': len(d), 'mean_yield': float(y.mean())}
out['crop'] = {c: dict(n=len(g), mean_yield=float(g.y_true.mean()), **stats(g)) for c, g in d.groupby('product')}
out['country'] = {c: dict(n=len(g), **{m: v['relMAE'] for m, v in stats(g).items()}) for c, g in d.groupby('country')}
out['country_crop'] = {f"{c}|{p}": dict(n=len(g), **{m: stats(g)[m]['relMAE'] for m in ['theta','gbm','gbm_tuned','chronos_base','moirai2_small','timesfm25','bolt_ft']})
                       for (c, p), g in d.groupby(['country','product'])}
# bad years
qs = np.asarray(QUANTILES)
thr = np.array([np.percentile(series[k][1][series[k][0] < Y], 20) for k, Y, _ in pts])
bad = (y.to_numpy() < thr).astype(int)
out['bad_base_rate'] = float(bad.mean()); auc = {}; op = {}
for m in QM:
    F = np.sort(d[[f"{m}_q{int(q*100)}" for q in qs]].to_numpy(), axis=1)
    p = np.array([np.interp(thr[i], F[i], qs, left=.05, right=.95) for i in range(len(F))])
    auc[m] = float(roc_auc_score(bad, p))
    tau = np.quantile(p, 1 - bad.mean()); fl = p >= tau
    op[m] = dict(flag_rate=float(fl.mean()), precision=float(bad[fl].mean()), recall=float(fl[bad == 1].mean()))
    for c in d['product'].unique():
        s = (d['product'] == c).to_numpy(); auc[f"{m}|{c}"] = float(roc_auc_score(bad[s], p[s]))
out['auc'] = auc; out['operating_point'] = op
def block_p(a, b, n=20000):
    rng = np.random.default_rng(0)
    dd = (d[a] - d.y_true).abs() - (d[b] - d.y_true).abs()
    per = dd.groupby(d.fnid + '|' + d['product'] + '|' + d.season_name).mean().to_numpy()
    return float((rng.choice(per, size=(n, len(per))).mean(axis=1) >= 0).mean())
out['p'] = {}
for a, b in [('tabpfn','gbm'),('tabpfn','gbm_tuned'),('tabpfn','theta'),('chronos_base','tabpfn'),('moirai2_small','tabpfn'),('timesfm25','tabpfn'),('bolt_ft','tabpfn'),
             ('tabpfn_eo_L0','tabpfn'),('tabpfn_eo_L0','gbm_eo_L0'),('gbm_eo_L0','tabpfn_eo_L0'),('bolt_ft','tabpfn_eo_L0'),('tabpfn_eo_L0','chronos_base'),('tabpfn_eo_L3','chronos_base')]:
    if a in d and b in d: out['p'][f'{a}<{b}'] = block_p(a, b)
print(out['p'])
json.dump(out, open('out/camera_ready.json', 'w'), indent=1)
P = pd.DataFrame(out['pooled']).T.round(3); P['AUC'] = pd.Series({m: auc[m] for m in QM}).round(3); print(P.to_string())
for c in out['crop']:
    print('\n', c, out['crop'][c]['n'], round(out['crop'][c]['mean_yield'], 2))
    print(pd.DataFrame({m: out['crop'][c][m] for m in POINT}).T.round(3).to_string())
print(pd.DataFrame(out['country']).T.round(3).to_string())
print(pd.DataFrame(out['country_crop']).T.round(3).to_string())
print(pd.DataFrame(op).T.round(3).to_string())
print({k: round(v, 3) for k, v in auc.items() if '|' in k and k.split('|')[0] in ('chronos_base','gbm','ses','naive','chronos2','timesfm25','moirai2_small','bolt_ft')})
