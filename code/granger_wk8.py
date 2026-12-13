"""Week 8: the Granger test named in the Week 1 statistics section, and the prewhitened
cross-correlation chart over the full 2021-2026 series.

Run from the repository root: python3 code/granger_wk8.py
Reads data/COICLAIMS.csv and data/warn_notices_deduped.csv (from code/dedupe_warn.py).
Writes week8/wk8_granger.json, week8/Wk8_prewhitened_ccf.png and week8/Wk8_claims_with_big_notices.png.

Week 1 promised: a Granger F-test of the WARN series on claims at lags 1 to 8, run with and
without January-March 2021 and with a 50-plus-worker sensitivity series. Week 4 ran a
Granger-style F test on the training window only (two WARN terms, p = 0.002). This script runs
the test as it was proposed, on the whole series, so the proposal's question gets its own answer.

Series, as in code/method_wk4.py:
  claims  = log weekly initial claims minus the 2010-2019 week-of-year seasonal index
  warn    = Colorado workers named in new notices, by week of the notice date, in thousands
  warn50  = the same, counting only notices naming 50 or more Colorado workers
"""
import json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
os.makedirs('week8', exist_ok=True)

cl = pd.read_csv('data/COICLAIMS.csv'); cl.columns = ['wk', 'y']; cl['wk'] = pd.to_datetime(cl.wk); cl = cl.set_index('wk')
pre = cl['2010':'2019'].copy(); pre['woy'] = np.minimum(pre.index.isocalendar().week.values, 52); pre['ly'] = np.log(pre.y)
pre['dev'] = pre.ly - pre.groupby(pre.index.year).ly.transform('mean'); S = pre.groupby('woy').dev.median()
c = cl[cl.index >= pd.Timestamp('2021-01-02')].copy()
c['woy'] = np.minimum(c.index.isocalendar().week.values, 52); c['d'] = np.log(c.y) - c.woy.map(S).values

a = pd.read_csv('data/warn_notices_deduped.csv', parse_dates=['warn_date']); a = a[a.co_workers.notna() & (a.co_workers > 0)].copy()
a['wk'] = a.warn_date + pd.to_timedelta((5 - a.warn_date.dt.weekday) % 7, unit='D')
c['warn'] = a.groupby('wk').co_workers.sum().reindex(c.index).fillna(0).values / 1000
c['warn50'] = a[a.co_workers >= 50].groupby('wk').co_workers.sum().reindex(c.index).fillna(0).values / 1000

MAXLAG = 8
def granger(df, x):
    res = grangercausalitytests(df[['d', x]].values, maxlag=MAXLAG)
    return {int(lag): {'F': float(r[0]['ssr_ftest'][0]), 'p': float(r[0]['ssr_ftest'][1])} for lag, r in res.items()}

runs = {
    'with_jan_mar_2021_workers': (c, 'warn'),
    'without_jan_mar_2021_workers': (c[c.index >= '2021-04-03'], 'warn'),
    'with_jan_mar_2021_50plus': (c, 'warn50'),
    'without_jan_mar_2021_50plus': (c[c.index >= '2021-04-03'], 'warn50'),
}
out = {'series': 'log claims minus 2010-2019 seasonal index; WARN workers noticed by notice week (thousands)',
       'weeks_with': int(len(c)), 'weeks_without': int((c.index >= '2021-04-03').sum()),
       'last_week': str(c.index[-1].date()), 'granger': {}}
for name, (df, x) in runs.items():
    g = granger(df, x)
    out['granger'][name] = {'n': int(len(df)), 'by_lag': g,
                            'min_p': min(v['p'] for v in g.values()),
                            'lags_p_below_0.05': [int(l) for l, v in g.items() if v['p'] < 0.05],
                            'lags_p_below_0.05_bonferroni_8': [int(l) for l, v in g.items() if v['p'] < 0.05 / 8]}

# prewhitened cross-correlation, whole window without Jan-Mar 2021, AR(4) filter on each series
cc = c[c.index >= '2021-04-03']
def ar_resid(x, p=4):
    X = np.column_stack([np.ones(len(x) - p)] + [x[p - k - 1:len(x) - k - 1] for k in range(p)])
    b = np.linalg.lstsq(X, x[p:], rcond=None)[0]; return x[p:] - X @ b
rc, rw = ar_resid(cc.d.values), ar_resid(cc.warn.values); n = len(rc)
ccf = {k: float(np.corrcoef(rw[:n - k], rc[k:])[0, 1]) for k in range(0, 13)}
bound = 1.96 / np.sqrt(n)
out['prewhitened_ccf'] = {'n': n, 'bound_95': float(bound), 'lags_0_12': ccf,
                          'lags_outside_bound': [k for k, v in ccf.items() if abs(v) > bound]}
json.dump(out, open('week8/wk8_granger.json', 'w'), indent=1)

fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
ks = list(ccf); ax.bar(ks, [ccf[k] for k in ks], color='#2F6FB0', width=0.6)
ax.axhline(bound, ls='--', color='#F0643C'); ax.axhline(-bound, ls='--', color='#F0643C'); ax.axhline(0, color='#16192E', lw=0.8)
ax.set_xlabel('Weeks after the notice week'); ax.set_ylabel('Correlation (prewhitened)')
ax.set_title('Only the week right after a notice crosses the 95% bound, and only just', loc='left', fontsize=11)
ax.text(12.4, bound, '95% bound', va='bottom', ha='right', color='#F0643C', fontsize=8)
ax.set_xticks(ks); ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig('week8/Wk8_prewhitened_ccf.png')

# the coordinator chart from the Week 1 coverage map: claims with each large-notice week marked
big = c[(c.index >= '2021-04-03') & (c.warn >= 0.5)]
cw = c[c.index >= '2021-04-03']
fig, ax = plt.subplots(figsize=(9, 3.8), dpi=200)
ax.plot(cw.index, cw.y, color='#2F6FB0', lw=1.2, label='Weekly new claims')
for d in big.index: ax.axvline(d, color='#F0643C', lw=1, alpha=0.8)
ax.plot([], [], color='#F0643C', label='Week with 500+ workers noticed')
ax.set_ylabel('New claims per week'); ax.legend(frameon=False, loc='upper left', fontsize=8)
ax.set_title('The biggest claims rises are the January peaks, not the weeks after large notices', loc='left', fontsize=11)
ax.spines[['top', 'right']].set_visible(False); plt.tight_layout(); plt.savefig('week8/Wk8_claims_with_big_notices.png')
out['big_notice_weeks_500plus'] = [str(d.date()) for d in big.index]
json.dump(out, open('week8/wk8_granger.json', 'w'), indent=1)

for name, r in out['granger'].items():
    print(f"{name:32s} n={r['n']}  min p={r['min_p']:.3f}  p<0.05 at lags {r['lags_p_below_0.05']}  after Bonferroni {r['lags_p_below_0.05_bonferroni_8']}")
print('CCF lags outside 95% bound:', out['prewhitened_ccf']['lags_outside_bound'], 'bound', round(bound, 3))
