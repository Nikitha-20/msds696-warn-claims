"""Week 3: the five candidate numbers, the three findings, the checks, and the chart. Reads data/weekly_warn_claims_v2.csv and data/warn_notices_deduped.csv (from code/dedupe_warn.py)."""
import pandas as pd, numpy as np, json
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
w=pd.read_csv('data/weekly_warn_claims_v2.csv',parse_dates=['week_ending_sat']); a=pd.read_csv('data/warn_notices_deduped.csv',parse_dates=['warn_date','begin_date'])
w['yr']=w.week_ending_sat.dt.year; w['month']=w.week_ending_sat.dt.month
post=w[w.week_ending_sat>='2021-04-03'].copy()   # drop the COVID tail (Jan-Mar 2021: claims 2-9x the median)
out={}
# ---- Finding A (biggest): scale. workers noticed vs initial claims, same weeks
A={'claims':int(post.initial_claims.sum()),'workers':int(post.workers_noticed.sum()),'weeks':len(post),'notices':int(post.notices.sum())}
A['share']=A['workers']/A['claims']
yr=w.groupby('yr').agg(workers=('workers_noticed','sum'),claims=('initial_claims','sum'),weeks=('initial_claims','size')); yr['share']=(yr.workers/yr.claims).round(4)
A['by_year']=yr.reset_index().to_dict('records')
n0=pd.read_csv('data/warn_notices_normalised.csv'); n0['warn_date']=pd.to_datetime(n0.warn_date,errors='coerce')
raw=n0[n0.warn_date>='2021-04-01'].co_workers.sum(); A['share_if_no_dedupe']=raw/A['claims']
A['median_notice']=float(a.co_workers.median()); A['median_week_claims']=float(post.initial_claims.median())
out['A_scale']=A
# ---- Finding B: notice lead time vs the 60-day rule
ld=a[a.lead_days.notna()&(a.lead_days>-30)&(a.lead_days<400)].copy()
k=int((ld.lead_days<60).sum()); n=len(ld); ci=stats.binomtest(k,n).proportion_ci(method='wilson')
B={'n':n,'under60':k,'share_under60':k/n,'wilson':[ci.low,ci.high],'median_days':float(ld.lead_days.median()),'exactly60':float((ld.lead_days==60).mean()),
   'excluded':int(a.lead_days.notna().sum()-n),'missing_begin':int(a.lead_days.isna().sum())}
ld['era']=np.where(ld.sheet_year<=2023,'form 2021-23','curated 2024-26')
B['by_era']={e:{'n':int(len(g)),'share_under60':float((g.lead_days<60).mean())} for e,g in ld.groupby('era')}
B['by_year']={int(y):{'n':int(len(g)),'share_under60':float((g.lead_days<60).mean())} for y,g in ld.groupby('sheet_year')}
B['by_size']={s:{'n':int(len(g)),'share_under60':float((g.lead_days<60).mean())} for s,g in ld.groupby(np.where(ld.co_workers>=100,'100+','under100'))}
out['B_leadtime']=B
# ---- Finding C: claims in the 4 weeks after a 500+ worker notice week
def after_vs_other(thr):
    big=post.index[post.workers_noticed>=thr]; aft=set()
    for i in big: aft.update(range(i+1,i+5))
    aft=sorted(i for i in aft if i in post.index); oth=[i for i in post.index if i not in aft and i not in set(big)]
    x=post.loc[aft,'initial_claims']; y=post.loc[oth,'initial_claims']
    rng=np.random.default_rng(1); bs=[np.median(rng.choice(x.values,len(x)))-np.median(rng.choice(y.values,len(y))) for _ in range(5000)]
    r={'thr':thr,'big_weeks':len(big),'n_after':len(x),'n_other':len(y),'median_after':float(x.median()),'median_other':float(y.median()),'diff':float(x.median()-y.median()),
       'boot_ci':[float(v) for v in np.percentile(bs,[2.5,97.5])],'mw_p':float(stats.mannwhitneyu(x,y).pvalue)}
    # other cause: season (month of year) and year
    for name,keys in [('year',['yr']),('month',['month'])]:
        ratio=post.initial_claims/post.groupby(keys).initial_claims.transform('median')
        r[f'ratio_{name}']={'after':float(ratio.loc[aft].median()),'other':float(ratio.loc[oth].median()),'mw_p':float(stats.mannwhitneyu(ratio.loc[aft],ratio.loc[oth]).pvalue)}
    ev=[]
    for i in big:
        b=post.loc[[j for j in range(i-4,i) if j in post.index],'initial_claims'].mean(); f=post.loc[[j for j in range(i+1,i+5) if j in post.index],'initial_claims'].mean()
        ev.append({'week':str(post.loc[i,'week_ending_sat'].date()),'workers':int(post.loc[i,'workers_noticed']),'before4':round(b),'after4':round(f),'pct':round(100*(f/b-1),1)})
    r['events']=ev; return r
out['C_after_big']={str(t):after_vs_other(t) for t in (200,300,500)}
# ---- Dead finding: lead-lag correlation
c=post.initial_claims.values; wn=post.workers_noticed.values; lags={}
for k in range(0,9): lags[k]=float(np.corrcoef(wn[:len(wn)-k],c[k:])[0,1])
out['D_crosscorr']={'lags':lags,'two_se':2/np.sqrt(len(post)),'n':len(post)}
# ---- Candidate not used: January seasonality
out['E_january']={'jan_median':float(post[post.month==1].initial_claims.median()),'rest_median':float(post[post.month!=1].initial_claims.median())}
json.dump(out,open('week3/wk3_findings.json','w'),indent=1,default=str)
# ---- chart: two bars
fig,ax=plt.subplots(figsize=(7.5,4.2),dpi=200)
vals=[A['claims'],A['workers']]; labels=["Initial unemployment claims filed","Workers named in WARN notices"]
bars=ax.bar([0,1],vals,color=['#4a6fa5','#c0504d'],width=0.55)
ax.set_xticks([0,1]); ax.set_xticklabels(labels,fontsize=10)
ax.set_yticks([]); 
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.set_title("WARN notices name 3 workers for every 100 initial claims filed\nColorado, Apr 2021 – Oct 2026, same 291 weeks",fontsize=11.5,loc='left')
ax.text(1,A['workers']+A['claims']*0.02,f"{A['workers']:,}  ({A['share']:.1%} of claims)",ha='center',fontsize=10)
ax.text(0,A['claims']*1.02,f"{A['claims']:,}",ha='center',fontsize=10)
ax.set_ylim(0,A['claims']*1.15)
fig.text(0.01,0.01,"Sources: FRED COICLAIMS (weekly, NSA); CDLE Colorado WARN lists 2021–2026, 274 notices after collapsing update and multi-location rows.",fontsize=7,color='#555')
plt.tight_layout(rect=(0,0.04,1,1)); plt.savefig('week3/Wk3_biggest_finding_chart.png'); print('chart saved')
print(json.dumps({k:(v if k!='C_after_big' else {t:{kk:vv for kk,vv in r.items() if kk!='events'} for t,r in v.items()}) for k,v in out.items()},indent=1,default=str)[:6000])
