"""Emit appendix LaTeX tables from out/camera_ready.json into tables/."""
import json
J = json.load(open('out/camera_ready.json')); T = 'tables/'
NAME = {'clim': 'Climatology', 'naive': 'Naive (last value)', 'clim5': '5-year mean', 'trend': 'Linear trend', 'ses': 'SES',
        'holt_damped': 'Damped Holt', 'rwd': 'Random walk + drift', 'theta': 'Theta', 'combo': 'Combination', 'autoets': 'AutoETS',
        'autoarima': 'AutoARIMA', 'autotheta': 'AutoTheta', 'gbm': 'GBM (global)', 'gbm_tuned': 'GBM tuned (global)',
        'tabpfn': 'TabPFN-2 (global)', 'deepar': 'DeepAR (global)',
        'chronos_tiny': 'Chronos-Bolt tiny (9M)', 'chronos_mini': 'Chronos-Bolt mini (21M)', 'chronos': 'Chronos-Bolt small (48M)',
        'chronos_base': 'Chronos-Bolt base (205M)', 'chronos2': 'Chronos-2 (120M)', 'moirai11_small': 'Moirai-1.1 small (14M)',
        'moirai11_base': 'Moirai-1.1 base (91M)', 'moirai11_large': 'Moirai-1.1 large (311M)', 'moirai2_small': 'Moirai-2',
        'timesfm25': 'TimesFM-2.5 (200M)', 'bolt_ft': 'Bolt small, fine-tuned'}
SHORT = {'naive': 'Naive', 'ses': 'SES', 'theta': 'Theta', 'combo': 'Comb.', 'autoets': 'A-ETS', 'autoarima': 'A-ARIMA', 'autotheta': 'A-Theta',
         'gbm': 'GBM', 'gbm_tuned': 'GBM-t', 'tabpfn': 'TabPFN', 'deepar': 'DeepAR', 'chronos': 'Bolt-s', 'chronos_base': 'Bolt-b',
         'chronos2': 'Chr-2', 'moirai2_small': 'Moirai-2', 'timesfm25': 'TFM-2.5', 'bolt_ft': 'Bolt-FT', 'holt_damped': 'Holt', 'trend': 'Trend'}
ORDER = [m for m in NAME if m in J['pooled']]
SPEC = set(ORDER[:ORDER.index('deepar') + 1]); FT = {'bolt_ft'}
def fmt(v, best): return '---' if v is None else (r'\textbf{%.3f}' % v if abs(v - best) < 5e-4 else '%.3f' % v)
def rows(get, cols, models):
    best = [min(get(m, c) for m in models if get(m, c) is not None) for c in cols]; out = []
    for m in models:
        if m in ('chronos_tiny', 'bolt_ft'): out.append(r'    \midrule')
        out.append('    ' + NAME[m] + ' & ' + ' & '.join(fmt(get(m, c), b) for c, b in zip(cols, best)) + r' \\')
    return '\n'.join(out)
# all checkpoints, pooled
cols = ['relMAE', 'MAE', 'RMSE', 'relRMSE', 'relCRPS', 'AUC', 'PR']
def g(m, c):
    if c == 'AUC': return J['auc'].get(m)
    if c == 'PR': return None if m not in J['operating_point'] or m == 'clim' else -J['operating_point'][m]['precision']
    return J['pooled'][m].get(c)
def fmt2(v, best, c):
    if v is None: return '---'
    if c in ('AUC', 'PR'):
        v2 = abs(v); 
        return r'\textbf{%.3f}' % v2 if abs(v - best) < 5e-4 else '%.3f' % v2
    return fmt(v, best)
best = {}
for c in cols:
    vals = [(-g(m, c) if c == 'AUC' else g(m, c)) for m in ORDER if g(m, c) is not None]; best[c] = min(vals)
out = []
for m in ORDER:
    if m in ('chronos_tiny', 'bolt_ft'): out.append(r'    \midrule')
    cells = []
    for c in cols:
        v = g(m, c)
        if v is None: cells.append('---'); continue
        key = -v if c == 'AUC' else v
        s = '%.3f' % abs(v); cells.append(r'\textbf{%s}' % s if abs(key - best[c]) < 5e-4 else s)
    out.append('    ' + NAME[m] + ' & ' + ' & '.join(cells) + r' \\')
open(T + 'all_models.tex', 'w').write('\n'.join(out) + '\n    \\bottomrule\n')
# per crop, all models
out = []
bestc = {(c, k): min(J['crop'][c][m][k] for m in ORDER) for c in J['crop'] for k in ('relMAE', 'RMSE', 'relRMSE')}
for m in ORDER:
    if m in ('chronos_tiny', 'bolt_ft'): out.append(r'    \midrule')
    cells = [fmt(J['crop'][c][m][k], bestc[(c, k)]) for c in ('Maize', 'Sorghum', 'Millet') for k in ('relMAE', 'RMSE', 'relRMSE')]
    out.append('    ' + NAME[m] + ' & ' + ' & '.join(cells) + r' \\')
open(T + 'per_crop.tex', 'w').write('\n'.join(out) + '\n    \\bottomrule\n')
# per country, Table-1 models
CM = [m for m in ['naive', 'ses', 'theta', 'combo', 'autoets', 'autoarima', 'autotheta', 'gbm', 'gbm_tuned', 'tabpfn', 'deepar',
                  'chronos', 'chronos_base', 'chronos2', 'moirai2_small', 'timesfm25', 'bolt_ft'] if m in J['pooled']]
out = ['    Country & $n$ & ' + ' & '.join(SHORT[m] for m in CM) + r' \\', r'    \midrule']
for c, r in J['country'].items():
    b = min(r[m] for m in CM)
    out.append('    ' + c + ' & %d & ' % r['n'] + ' & '.join((r'\textbf{%.2f}' if abs(r[m] - b) < 5e-4 else '%.2f') % r[m] for m in CM) + r' \\')
out += [r'    \midrule', '    Pooled & %d & ' % J['n'] + ' & '.join('%.2f' % J['pooled'][m]['relMAE'] for m in CM) + r' \\']
open(T + 'per_country.tex', 'w').write('  \\begin{tabular}{lr' + 'c' * len(CM) + '}\n    \\toprule\n' + '\n'.join(out) + '\n    \\bottomrule\n  \\end{tabular}\n')
# country x crop
KM = ['theta', 'gbm', 'gbm_tuned', 'chronos_base', 'moirai2_small', 'timesfm25', 'bolt_ft']; out = []
for k, r in J['country_crop'].items():
    c, p = k.split('|'); b = min(r[m] for m in KM)
    out.append('    %s & %s & %d & ' % (c, p, r['n']) + ' & '.join((r'\textbf{%.3f}' if abs(r[m] - b) < 5e-4 else '%.3f') % r[m] for m in KM) + r' \\')
open(T + 'country_crop.tex', 'w').write('\n'.join(out) + '\n    \\bottomrule\n')
zs = ['chronos_base', 'chronos2', 'moirai2_small', 'timesfm25']
wins = sum(min(r[m] for m in ['chronos_base', 'moirai2_small', 'timesfm25']) < min(r['theta'], r['gbm_tuned']) for r in J['country_crop'].values())
print('country-crop cells where best zero-shot (base/moirai2/timesfm) beats both Theta and tuned GBM:', wins, 'of', len(J['country_crop']))
print('Bolt base < tuned GBM:', sum(r['chronos_base'] < r['gbm_tuned'] for r in J['country_crop'].values()), ' < Theta:', sum(r['chronos_base'] < r['theta'] for r in J['country_crop'].values()))
print(open(T + 'all_models.tex').read())
