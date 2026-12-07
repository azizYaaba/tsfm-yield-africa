"""Analysis of the pre-season EO(Y-1) experiment -> out/camera_ready_eoprev.json. Run from the repository root."""
import sys, json, warnings; sys.path.insert(0, '.'); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from run_bench import load_series, test_points
d = pd.read_parquet('out/predictions_all.parquet')
for f in ['tabpfn', 'eoprev_gbm', 'eoprev_tabpfn']:
    t = pd.read_parquet(f'out/predictions_{f}.parquet'); assert (t.fnid.values == d.fnid.values).all() and (t.year.values == d.year.values).all()
    for c in t.columns:
        if c not in d: d[c] = t[c].values
series, _ = load_series(); pts = test_points(series)
REGION = {'South Africa': 'Southern', 'Lesotho': 'Southern', 'Zimbabwe': 'Southern', 'Malawi': 'Southern', 'Mozambique': 'Southern',
          'Kenya': 'East', 'Somalia': 'East', 'Ethiopia': 'East', 'Sudan': 'Sudan',
          'Benin': 'West', 'Burkina Faso': 'West', 'Nigeria': 'West', 'Ghana': 'West', 'Mali': 'West', 'Niger': 'West'}
d['region'] = d.country.map(REGION); assert d.region.notna().all()
# was the last observed season a bad year (below P20 of the earlier history)?  and was Y-1 observed at all?
last_bad, has_prev = [], []
for k, Y, _ in pts:
    yrs, vals = series[k]; m = yrs < Y; pv = vals[m]
    last_bad.append(bool(pv[-1] < np.percentile(pv[:-1], 20))); has_prev.append(bool(yrs[m][-1] == Y - 1))
d['last_bad'] = last_bad; d['has_prev'] = has_prev
sid = d.fnid + '|' + d['product'] + '|' + d.season_name; ca = (d.clim - d.y_true).abs()
def rel(m, s=None):
    s = slice(None) if s is None else s; return float((d[m] - d.y_true).abs()[s].sum() / ca[s].sum())
def rmse(m): return float(np.sqrt(((d[m] - d.y_true) ** 2).mean()))
def p(a, b, s=None, n=20000):
    dd = (d[a] - d.y_true).abs() - (d[b] - d.y_true).abs(); g = sid
    if s is not None: dd, g = dd[s], sid[s]
    per = dd.groupby(g).mean().to_numpy(); rng = np.random.default_rng(0)
    return float((rng.choice(per, size=(n, len(per))).mean(axis=1) >= 0).mean())
PAIRS = [('gbm_eoprev', 'gbm'), ('tabpfn_eoprev', 'tabpfn'), ('chronos2_past', 'chronos2'), ('chronos2_lag', 'chronos2')]
out = {'n': len(d), 'share_last_bad': float(d.last_bad.mean()), 'share_has_prev': float(d.has_prev.mean()), 'pooled': {}, 'region': {}, 'last_bad': {}}
for a, b in PAIRS:
    out['pooled'][a] = dict(relMAE=rel(a), base=b, relMAE_base=rel(b), RMSE=rmse(a), RMSE_base=rmse(b), p_better=p(a, b), p_worse=p(b, a))
    for r, g in d.groupby('region'):
        s = (d.region == r)
        out['region'].setdefault(r, {'n': int(s.sum())})[a] = dict(relMAE=rel(a, s), relMAE_base=rel(b, s), p_better=p(a, b, s))
    for lab, s in [('after_bad_year', d.last_bad), ('after_normal_year', ~d.last_bad)]:
        out['last_bad'].setdefault(lab, {'n': int(s.sum())})[a] = dict(relMAE=rel(a, s), relMAE_base=rel(b, s), p_better=p(a, b, s))
for a in ['gbm_eoprev', 'tabpfn_eoprev']:
    out['pooled'][a]['p_vs_chronos_base'] = p(a, 'chronos_base'); out['pooled'][a]['p_chronos_base_better'] = p('chronos_base', a)
    out['pooled'][a]['p_vs_bolt_ft'] = p(a, 'bolt_ft'); out['pooled'][a]['p_bolt_ft_better'] = p('bolt_ft', a)
json.dump(out, open('out/camera_ready_eoprev.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
