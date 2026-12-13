"""Week 5: the one number, its range, and the caveat checks. Run from the course folder: python3 code/recommend_wk5.py
Reads week4/wk4_holdout_predictions.csv (every holdout forecast from code/method_wk4.py), week4/wk4_results.json,
data/COICLAIMS.csv, data/warn_notices_deduped.csv. Writes week5/wk5_results.json and week5/Wk5_recommendation_chart.png.

PRE-STATED TEST (written down in Week 4's plan and fixed here before running it):
  Big-layoff weeks = holdout target weeks with >= 500 workers scheduled to begin in the 4 weeks ending at the target,
  counted only from notices on file at the forecast date (the 'sched' column). 500 is Week 3's threshold, not re-tuned.
  Measure = baseline's signed miss (actual - forecast) in big weeks minus the same in all other weeks, in claims a week.
  PASS only if (a) the gap is > 0 with a 4-week block-bootstrap 95% interval that excludes 0, AND
              (b) the gap is positive in both 2025 and 2026 separately.
  If it passes, WARN is worth keeping as a big-layoff alert even though it does not help the weekly forecast.
"""
import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=pd.read_csv('week4/wk4_holdout_predictions.csv',parse_dates=['target','origin']); R4=json.load(open('week4/wk4_results.json'))
B='last_value_x_season'; M='ar_plus_warn'; out={}
def boot(d,B_=5000,L=4,seed=1):
    rng=np.random.default_rng(seed); n=len(d); o=[]
    for _ in range(B_):
        idx=np.concatenate([np.arange(s,s+L)%n for s in rng.integers(0,n,int(np.ceil(n/L)))])[:n]; o.append(d[idx].mean())
    return [float(v) for v in np.percentile(o,[2.5,97.5])]
# ---- the one number
eB=(P[B]-P.y).abs(); eM=(P[M]-P.y).abs(); d=(eM-eB).values
out['one_number']={'baseline_mae':float(eB.mean()),'warn_mae':float(eM.mean()),'diff':float(d.mean()),'diff_ci':R4['comparisons'][f'{M} minus {B}']['block_boot_ci'],
  'se_baseline_mae':float(eB.std()/np.sqrt(len(P))),'se_warn_mae':float(eM.std()/np.sqrt(len(P))),'mean_claims':float(P.y.mean()),'n':len(P),
  'baseline_within_10pct_share':float((eB/P.y<=0.10).mean()),'warn_within_10pct_share':float((eM/P.y<=0.10).mean()),
  'weeks_warn_better':int((d<0).sum())}
# ---- pre-stated big-layoff test
e=(P.y-P[B]).values; big=(P.sched>=500).values; yr=P.target.dt.year.values
gap=e[big].mean()-e[~big].mean()
# bootstrap the gap by resampling 4-week blocks of (error, flag) pairs
rng=np.random.default_rng(2); n=len(e); g=[]
for _ in range(5000):
    idx=np.concatenate([np.arange(s,s+4)%n for s in rng.integers(0,n,int(np.ceil(n/4)))])[:n]; f=big[idx]
    if f.sum()>1 and (~f).sum()>1: g.append(e[idx][f].mean()-e[idx][~f].mean())
ci=[float(v) for v in np.percentile(g,[2.5,97.5])]
by={int(y):{'n_big':int((big&(yr==y)).sum()),'n_rest':int((~big&(yr==y)).sum()),'gap':float(e[big&(yr==y)].mean()-e[~big&(yr==y)].mean())} for y in (2025,2026)}
passed=bool(gap>0 and ci[0]>0 and all(v['gap']>0 for v in by.values()))
out['big_layoff_test']={'threshold':500,'n_big':int(big.sum()),'n_rest':int((~big).sum()),'mean_miss_big':float(e[big].mean()),'mean_miss_rest':float(e[~big].mean()),
  'gap':float(gap),'ci':ci,'by_year':by,'passed':passed,'mean_sched_big':float(P.sched[big].mean()),
  'warn_mae_big':float(eM[big].mean()),'baseline_mae_big':float(eB[big].mean())}
# ---- caveat 1: is the 2010-2019 seasonal index stale after COVID? rebuild it from 2022-2024 (training years only) and rescore the baseline
cl=pd.read_csv('data/COICLAIMS.csv'); cl.columns=['wk','y']; cl['wk']=pd.to_datetime(cl.wk); cl=cl.set_index('wk')
def index(a,b):
    pre=cl[a:b].copy(); pre['woy']=np.minimum(pre.index.isocalendar().week.values,52); pre['ly']=np.log(pre.y)
    pre['dev']=pre.ly-pre.groupby(pre.index.year).ly.transform('mean'); return pre.groupby('woy').dev.median()
S_new=index('2022','2024'); woy=lambda s: np.minimum(s.dt.isocalendar().week.values,52)
alt=np.exp(np.log(P.last_value)-S_new.reindex(woy(P.origin)).values+S_new.reindex(woy(P.target)).values)
out['caveat_seasonal_index']={'mae_2010_2019_index':float(eB.mean()),'mae_2022_2024_index':float((alt-P.y).abs().mean()),
  'same_week_last_year_mae':R4['holdout']['same_week_last_year']['mae'],
  'mae_2026_only_old':float(eB[yr==2026].mean()),'mae_2026_only_new':float((alt-P.y).abs()[yr==2026].mean())}
# ---- caveat 2: is it one odd stretch of the holdout? (half-years, from Week 4)
out['caveat_period']={k:R4['comparisons'][f'{M} minus {B}']['by_period'][k] for k in R4['comparisons'][f'{M} minus {B}']['by_period']}
# ---- caveat 3: how big can the WARN signal be at all?
a=pd.read_csv('data/warn_notices_deduped.csv',parse_dates=['warn_date','begin_date']); a=a[a.co_workers>0]
hw=a[(a.begin_date>='2025-01-01')&(a.begin_date<='2026-10-24')]
weeks=(pd.Timestamp('2026-10-24')-pd.Timestamp('2025-01-01')).days/7
out['caveat_signal_size']={'warn_workers_holdout':float(hw.co_workers.sum()),'weeks':float(weeks),'warn_workers_per_week':float(hw.co_workers.sum()/weeks),
  'claims_per_week':float(P.y.mean()),'share':float(hw.co_workers.sum()/weeks/P.y.mean()),'baseline_mae':float(eB.mean()),'two_se_bar':40}
# ---- caveat 4: did the holdout contain a downturn?
pre=cl.loc['2010':'2019'].y
out['caveat_no_downturn']={'holdout_max_week':float(P.y.max()),'holdout_max_date':str(P.target[P.y.idxmax()].date()),'holdout_p90':float(P.y.quantile(.9)),
  'pre_covid_2010_median':float(cl.loc['2010'].y.median()),'pre_covid_2019_median':float(cl.loc['2019'].y.median()),
  'covid_peak':float(cl.loc['2020'].y.max()),'holdout_vs_2019_median':float(P.y.median()/cl.loc['2019'].y.median())}
json.dump(out,open('week5/wk5_results.json','w'),indent=1)
print(json.dumps(out,indent=1))
# ---- the one chart
o=out['one_number']; fig,ax=plt.subplots(figsize=(7.5,4.4),dpi=200)
vals=[o['baseline_mae'],o['warn_mae']]; ses=[1.96*o['se_baseline_mae'],1.96*o['se_warn_mae']]
labs=['Simple forecast\n(last week x seasonal pattern)','Forecast with layoff notices\n(WARN model)']
bars=ax.bar([0,1],vals,0.55,yerr=ses,capsize=6,color=['#4a6fa5','#b0b0b0'],error_kw={'ecolor':'#333','lw':1})
for x,v,s in zip([0,1],vals,ses): ax.text(x+0.31,v,f'{v:.0f}',va='center',fontsize=12,fontweight='bold')
ax.set_xticks([0,1]); ax.set_xticklabels(labs,fontsize=9.5); ax.set_xlim(-0.6,1.75)
ax.set_ylabel('Average miss, claims per week\n(out of about %s claims a week)'%f"{round(o['mean_claims'],-2):,.0f}",fontsize=9); ax.set_ylim(0,360)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.annotate(f"+{o['diff']:.0f} claims a week\n(range {o['diff_ci'][0]:+.0f} to {o['diff_ci'][1]:+.0f})",xy=(1,vals[1]+ses[1]+6),xytext=(0.5,335),ha='center',fontsize=9.5,
  arrowprops=dict(arrowstyle='->',color='#555'))
fig.suptitle('Adding layoff notices does not make the 4-week claims forecast better:\nthe simple forecast misses by 235 claims a week, the notice model by 280',x=0.02,ha='left',fontsize=11,fontweight='bold')
fig.text(0.02,0.01,f"Colorado initial claims, {o['n']} weeks Jan 2025 - Oct 2026, each forecast made 4 weeks ahead from data known at the time. Bars: 95% range.\nSources: FRED COICLAIMS; CDLE Colorado WARN lists 2021-2026. Code: code/method_wk4.py, code/recommend_wk5.py",fontsize=6.8,color='#555')
plt.tight_layout(rect=(0,0.06,1,0.9)); plt.savefig('week5/Wk5_recommendation_chart.png')
