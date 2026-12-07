"""Partial pooling (country random intercept + series variance component) and
'type of series' analysis. Usage: python analysis/cr_mixed.py <why.parquet from why_country.py>"""
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.formula.api as smf
d = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else 'out/why.parquet')
for c in ['country', 'sid', 'product']: d[c] = d[c].astype(object)
sm = d.groupby('sid').y_true.transform('mean')
out = {}
def fit(formula, col):
    return smf.mixedlm(formula.replace('g', col, 1), d, groups='country', re_formula='1',
                       vc_formula={'sid': '0 + C(sid)'}).fit(reml=True)
for base in ['gbm_tuned', 'theta', 'gbm']:
    for tsfm in ['chronos_base', 'moirai2_small', 'timesfm25']:
        for unit, scale in [('pct', 100 / sm), ('kg_ha', 1000)]:
            d['gg'] = scale * ((d[base] - d.y_true).abs() - (d[tsfm] - d.y_true).abs())
            m = fit('g ~ 1', 'gg'); fe, se = m.fe_params['Intercept'], m.bse['Intercept']
            blup = fe + pd.Series({k: v.iloc[0] for k, v in m.random_effects.items()})
            out[f'{tsfm}_vs_{base}_{unit}'] = dict(gain=fe, se=se, z=fe / se, country_sd=float(np.sqrt(m.cov_re.iloc[0, 0])),
                                                  n_pos=int((blup > 0).sum()), neg=sorted(blup[blup <= 0].index))
            print(f'{tsfm} vs {base} [{unit}]: {fe:.2f} (z {fe/se:.2f}) country SD {np.sqrt(m.cov_re.iloc[0,0]):.2f} pos {int((blup>0).sum())}/15 neg {sorted(blup[blup<=0].index)}')
# drivers
Z = ['yoy', 'trend_r2', 'n_obs', 'gap_frac']
for c in Z: d['z_' + c] = (d[c] - d[c].mean()) / d[c].std()
for base in ['theta', 'gbm_tuned']:
    d['gg'] = 100 * ((d[base] - d.y_true).abs() - (d.chronos_base - d.y_true).abs()) / sm
    m0 = fit('g ~ 1', 'gg'); m1 = fit('g ~ ' + ' + '.join('z_' + c for c in Z), 'gg')
    zs = (m1.fe_params / m1.bse).round(2).to_dict()
    out[f'drivers_{base}'] = dict(z=zs, country_sd0=float(np.sqrt(m0.cov_re.iloc[0, 0])), country_sd1=float(np.sqrt(max(m1.cov_re.iloc[0, 0], 0))))
    print(base, zs, 'country SD', out[f'drivers_{base}']['country_sd0'], '->', out[f'drivers_{base}']['country_sd1'])
# series types (descriptive; thresholds fixed here and stated in the appendix)
smooth = (d.trend_r2 >= 0.3) & (d.yoy <= 0.2); noisy = d.trend_r2 < 0.2
def rel(s_, m): return float((d[m] - d.y_true).abs()[s_].sum() / (d.clim - d.y_true).abs()[s_].sum())
for nm, s_ in [('smooth_trending', smooth), ('noisy_flat', noisy)]:
    out['type_' + nm] = dict(n=int(s_.sum()), relMAE={m: rel(s_, m) for m in ['theta', 'chronos_base', 'gbm', 'gbm_tuned']},
                             share_by_country=d.assign(s=s_).groupby('country').s.mean().round(3).to_dict())
    print(nm, out['type_' + nm])
json.dump(out, open('out/camera_ready_mixed.json', 'w'), indent=1, default=float)
