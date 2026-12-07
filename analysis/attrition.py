"""Who is missing from the test set? Characterises the context-eligible (series, Y)
pairs with no observed outcome (system-wide vs unit-level gaps, prior yield level,
last value before dropout). Writes out/attrition.parquet. Run from the repository root."""
import sys; sys.path.insert(0, '.')
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from run_bench import KEY, MIN_HIST, TEST_YEARS, load_series, test_points
series, country = load_series()
points = test_points(series)
rows = []
for k, (yrs, vals) in series.items():
    for Y in TEST_YEARS:
        if (yrs < Y).sum() >= MIN_HIST:
            obs = (yrs == Y).any()
            pv = vals[yrs < Y]
            rows.append(dict(fnid=k[0], product=k[1], season=k[2], country=country[k] if isinstance(country, dict) else None,
                             Y=Y, rep=obs, gap=Y - yrs[yrs < Y].max(), last_obs_year=yrs[yrs < Y].max(),
                             mean_y=pv.mean(), last_z=(pv[-1]-pv[:-1].mean())/(pv[:-1].std()+1e-9)))
d = pd.DataFrame(rows)
print(d.rep.value_counts())
m = d[~d.rep]
print("\nyears since last obs among missing:\n", m.gap.describe().round(2))
print("share of missing whose series stopped before 2019 (last obs <=2018 and gap>1):",
      round(((m.last_obs_year < 2018)).mean(), 3))
print("\nmissing rate by crop:\n", d.groupby('product').rep.apply(lambda s: 1-s.mean()).round(3))
print("\nmissing rate by country:\n", d.groupby('country').agg(n=('rep','size'), miss=('rep', lambda s: round(1-s.mean(),3))).sort_values('miss'))
print("\nmissing rate by Y:\n", d.groupby('Y').rep.apply(lambda s: 1-s.mean()).round(3))
# prior yield level: within country x crop, percentile of series mean yield
d['mean_pct'] = d.groupby(['country','product']).mean_y.rank(pct=True)
print("\nprior-yield percentile (within country x crop): missing %.3f vs observed %.3f" % (m.index.map(d.mean_pct).to_series().mean(), d[d.rep].mean_pct.mean()))
# within reporting country-crop-season-years: unit-level vs whole-system gaps
cy = d.groupby(['country','product','season','Y']).rep.transform('any')
print("\nmissing pairs where the same country x crop x season reported in Y (unit-level gap):",
      int((~d.rep & cy).sum()), "of", int((~d.rep).sum()))
u = d[cy]  # only country-crop-season-years that reported
print("within reporting country-years: missing rate %.3f" % (1-u.rep.mean()))
print("  last_z<-0.5: missing %.3f vs observed %.3f" % ((u[~u.rep].last_z < -0.5).mean(), (u[u.rep].last_z < -0.5).mean()))
print("  mean last_z: missing %.3f vs observed %.3f" % (u[~u.rep].last_z.mean(), u[u.rep].last_z.mean()))
print("  only gap==1 (series was reporting last year): n=%d" % ((~u.rep)&(u.gap==1)).sum())
g1 = u[u.gap == 1]
print("  gap1: missing rate %.3f; last_z<-0.5 missing %.3f vs observed %.3f" % (1-g1.rep.mean(), (g1[~g1.rep].last_z<-0.5).mean(), (g1[g1.rep].last_z<-0.5).mean()))
d.to_parquet('out/attrition.parquet')
