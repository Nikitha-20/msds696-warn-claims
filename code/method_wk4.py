"""Week 4: method, baseline, alternative, holdout. Run from the course folder: python3 code/method_wk4.py
Question shape: how much -> regression (a forecast). Target: Colorado initial claims in week t+h (h = 4 primary), forecast at the end of week t.
Everything a model sees at origin t is dated on or before week t. WARN features are rebuilt from notice-level rows so a notice filed after week t is never used.
Reads data/COICLAIMS.csv and data/warn_notices_deduped.csv. Writes week4/wk4_results.json, week4/wk4_holdout_predictions.csv, week4/Wk4_holdout_chart.png
"""
import pandas as pd, numpy as np, json, warnings
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
START=pd.Timestamp('2021-04-03'); HOLD=pd.Timestamp('2025-01-04'); H_MAIN=4
cl=pd.read_csv('data/COICLAIMS.csv'); cl.columns=['wk','y']; cl['wk']=pd.to_datetime(cl.wk); cl=cl.set_index('wk')
# ---- seasonal index from 2010-2019 only (before COVID, before the analysis window, never in the holdout)
pre=cl['2010':'2019'].copy(); pre['woy']=np.minimum(pre.index.isocalendar().week.values,52); pre['ly']=np.log(pre.y)
pre['dev']=pre.ly-pre.groupby(pre.index.year).ly.transform('mean'); S=pre.groupby('woy').dev.median()
c=cl[cl.index>=pd.Timestamp('2021-01-02')].copy(); c['woy']=np.minimum(c.index.isocalendar().week.values,52); c['s']=c.woy.map(S).values; c['ly']=np.log(c.y); c['d']=c.ly-c.s
weeks=c.index
a=pd.read_csv('data/warn_notices_deduped.csv',parse_dates=['warn_date','begin_date']); a=a[a.co_workers.notna()&(a.co_workers>0)].copy()
sat=lambda d: d+pd.to_timedelta((5-d.dt.weekday)%7,unit='D')
a['wk_notice']=sat(a.warn_date); a['wk_begin']=sat(a.begin_date)
wn=a.groupby('wk_notice').co_workers.sum().reindex(weeks).fillna(0)
def build(h):
    rows=[]
    for i,t in enumerate(weeks):
        if i<7 or i+h>=len(weeks): continue
        tgt=weeks[i+h]
        if weeks[i-3]<START: continue          # claims lags stay out of the Jan-Mar 2021 COVID tail
        known=a[a.wk_notice<=t]                # notices on file at the origin
        sched=known[(known.wk_begin>weeks[i+h-4])&(known.wk_begin<=tgt)].co_workers.sum()   # stated begin date in the 4 weeks ending at the target week
        rows.append(dict(origin=t,target=tgt,y=c.y.iloc[i+h],y_t=c.y.iloc[i],s_t=c.s.iloc[i],s_tgt=c.s.iloc[i+h],
            d_tgt=c.d.iloc[i+h],d0=c.d.iloc[i],d1=c.d.iloc[i-1],d4=c.d.iloc[i-3:i+1].mean(),
            y_ly=cl.y.get(tgt-pd.Timedelta(weeks=52),np.nan),
            wn4=wn.iloc[i-3:i+1].sum()/1000,wn8=wn.iloc[i-7:i+1].sum()/1000,sched=sched/1000))
    return pd.DataFrame(rows)
CL=['d0','d1','d4']; WA=['sched','wn4']
def ols(X,y): X1=np.column_stack([np.ones(len(X)),X]); b=np.linalg.lstsq(X1,y,rcond=None)[0]; return b
def run(h,boost=True):
    df=build(h); P=[]
    for j in df.index[df.target>=HOLD]:
        r=df.loc[j]; tr=df[df.target<=r.origin]       # only pairs whose answer is known at the origin
        o=dict(target=r.target,origin=r.origin,y=r.y,sched=r.sched*1000,wn4=r.wn4*1000,n_train=len(tr))
        o['last_value']=r.y_t; o['same_week_last_year']=r.y_ly; o['last_value_x_season']=np.exp(np.log(r.y_t)-r.s_t+r.s_tgt)
        b=ols(tr[CL].values,tr.d_tgt.values); o['claims_only_ar']=np.exp(b[0]+r[CL].values.astype(float)@b[1:]+r.s_tgt)
        b=ols(tr[CL+WA].values,tr.d_tgt.values); o['ar_plus_warn']=np.exp(b[0]+r[CL+WA].values.astype(float)@b[1:]+r.s_tgt); o['b_sched']=b[4]; o['b_wn4']=b[5]
        # POST-HOC variant, added after the first holdout run showed the fitted AR was biased low: keep the no-fit seasonal baseline and fit only the WARN part on its error
        b=ols(tr[WA].values,(tr.d_tgt-tr.d0).values); o['season_naive_plus_warn']=np.exp(b[0]+r[WA].values.astype(float)@b[1:]+r.d0+r.s_tgt)
        if boost:
            for name,cols in [('boost_claims_only',CL),('boost_plus_warn',CL+WA+['wn8'])]:
                g=GradientBoostingRegressor(n_estimators=200,learning_rate=0.05,max_depth=3,min_samples_leaf=5,subsample=0.8,random_state=0)
                g.fit(tr[cols].values,(tr.d_tgt-tr.d0).values); o[name]=np.exp(g.predict(r[cols].values.astype(float).reshape(1,-1))[0]+r.d0+r.s_tgt)
        P.append(o)
    return df,pd.DataFrame(P)
def dm(e1,e2,h):   # Diebold-Mariano on absolute error, Newey-West with h-1 lags, Harvey small-sample correction
    d=np.abs(e1)-np.abs(e2); n=len(d); m=d.mean(); g=[np.sum((d[k:]-m)*(d[:n-k]-m))/n for k in range(h)]
    v=(g[0]+2*sum(g[1:]))/n
    if v<=0: v=g[0]/n
    st=m/np.sqrt(v)*np.sqrt((n+1-2*h+h*(h-1)/n)/n); return float(m),float(st),float(2*stats.t.sf(abs(st),n-1))
def block_boot(d,h,B=5000,seed=1):
    rng=np.random.default_rng(seed); n=len(d); L=max(h,4); out=[]
    for _ in range(B):
        idx=np.concatenate([np.arange(s,s+L)%n for s in rng.integers(0,n,int(np.ceil(n/L)))])[:n]; out.append(d[idx].mean())
    return [float(v) for v in np.percentile(out,[2.5,97.5])]
MODELS=['last_value','same_week_last_year','last_value_x_season','claims_only_ar','ar_plus_warn','season_naive_plus_warn','boost_claims_only','boost_plus_warn']
out={'setup':{'window_start':str(START.date()),'holdout_start':str(HOLD.date()),'last_week':str(weeks[-1].date()),'h_main':H_MAIN,'seasonal_index':'median week-of-year deviation of log claims, 2010-2019'}}
df,P=run(H_MAIN); P['period']=P.target.dt.year.astype(str)+np.where(P.target.dt.month<=6,' H1',' H2')
out['setup'].update(n_pairs=len(df),n_train_first=int(P.n_train.iloc[0]),n_train_last=int(P.n_train.iloc[-1]),n_holdout=len(P),holdout_mean_claims=float(P.y.mean()),holdout_median_claims=float(P.y.median()),
    first_train_target=str(df.target.min().date()),holdout_first=str(P.target.min().date()),holdout_last=str(P.target.max().date()))
res={}
for m in MODELS:
    e=P[m]-P.y; res[m]={'mae':float(e.abs().mean()),'mape':float((e.abs()/P.y).mean()),'rmse':float(np.sqrt((e**2).mean())),'bias':float(e.mean()),
        'by_period':{k:float(g.abs().mean()) for k,g in e.groupby(P.period)}}
out['holdout']=res; out['period_n']={k:int(v) for k,v in P.period.value_counts().sort_index().items()}
cmp={}
for x,y in [('ar_plus_warn','last_value_x_season'),('season_naive_plus_warn','last_value_x_season'),('boost_plus_warn','last_value_x_season'),('ar_plus_warn','claims_only_ar'),('boost_plus_warn','claims_only_ar'),('boost_plus_warn','ar_plus_warn'),('boost_plus_warn','boost_claims_only'),('claims_only_ar','last_value_x_season'),('claims_only_ar','last_value')]:
    e1=(P[x]-P.y).values; e2=(P[y]-P.y).values; m,st,p=dm(e1,e2,H_MAIN); d=np.abs(e1)-np.abs(e2)
    cmp[f'{x} minus {y}']={'mae_diff':m,'dm_stat':st,'dm_p':p,'block_boot_ci':block_boot(d,H_MAIN),'share_weeks_first_better':float((d<0).mean()),
        'by_period':{k:float(pd.Series(d)[(P.period==k).values].mean()) for k in sorted(P.period.unique())}}
out['comparisons']=cmp
out['margin']={'rule_1_over_sqrt_n':float(1/np.sqrt(len(P))),'se_of_mae_claims_only_ar':float((P.claims_only_ar-P.y).abs().std()/np.sqrt(len(P)))}
out['warn_coefs']={'b_sched_first':float(P.b_sched.iloc[0]),'b_sched_last':float(P.b_sched.iloc[-1]),'b_wn4_first':float(P.b_wn4.iloc[0]),'b_wn4_last':float(P.b_wn4.iloc[-1]),
    'sched_holdout_median':float(P.sched.median()),'sched_holdout_max':float(P.sched.max()),'share_holdout_weeks_sched_0':float((P.sched==0).mean())}
# where WARN should matter most (exploratory, labelled as such): target weeks with 300+ workers scheduled to begin in the prior 4 weeks
big=P.sched>=300
out['exploratory_big_sched']={'n_big':int(big.sum()),'n_rest':int((~big).sum()),**{f'{m}_{k}':float((P[m]-P.y)[msk].abs().mean()) for m in ['last_value_x_season','claims_only_ar','ar_plus_warn','season_naive_plus_warn','boost_plus_warn'] for k,msk in [('big',big),('rest',~big)]}}
# ---- horizons 1 and 8 (linear models only), same split
hz={}
for h in (1,8):
    _,Q=run(h,boost=False); hz[h]={'n':len(Q),**{m:float((Q[m]-Q.y).abs().mean()) for m in ['last_value','last_value_x_season','claims_only_ar','ar_plus_warn']}}
    m,st,p=dm((Q.ar_plus_warn-Q.y).values,(Q.claims_only_ar-Q.y).values,h); hz[h]['dm_p_warn_vs_claims_only']=p
out['other_horizons']=hz
# ---- in-sample tests on the training window only (targets before the holdout): Granger-style F test and prewhitened cross-correlation
tr=df[df.target<HOLD]
def rss(cols): X=np.column_stack([np.ones(len(tr)),tr[cols].values]); b=np.linalg.lstsq(X,tr.d_tgt.values,rcond=None)[0]; r=tr.d_tgt.values-X@b; return float(r@r),X.shape[1]
r0,k0=rss(CL); r1,k1=rss(CL+WA); F=((r0-r1)/(k1-k0))/(r1/(len(tr)-k1))
out['train_f_test']={'n':len(tr),'F':float(F),'df':[k1-k0,len(tr)-k1],'p':float(stats.f.sf(F,k1-k0,len(tr)-k1)),'r2_claims_only':float(1-r0/((tr.d_tgt-tr.d_tgt.mean())**2).sum()),'r2_plus_warn':float(1-r1/((tr.d_tgt-tr.d_tgt.mean())**2).sum()),'note':'overlapping 4-week targets: the F p-value is optimistic'}
cc=c[(c.index>=START)&(c.index<HOLD)].copy(); cc['wn']=wn.reindex(cc.index).values/1000
def ar_resid(x,p=4):
    X=np.column_stack([np.ones(len(x)-p)]+[x[p-k-1:len(x)-k-1] for k in range(p)]); b=np.linalg.lstsq(X,x[p:],rcond=None)[0]; return x[p:]-X@b
rc=ar_resid(cc.d.values); rw=ar_resid(cc.wn.values); n=len(rc)
out['prewhitened_ccf']={'n':n,'two_se':float(2/np.sqrt(n)),'lags':{k:float(np.corrcoef(rw[:n-k],rc[k:])[0,1]) for k in range(0,9)},'note':'WARN residual at week t against claims residual at week t+k, training window only'}
wb=a[a.wk_begin.notna()].groupby('wk_begin').co_workers.sum().reindex(cc.index).fillna(0).values/1000; rb=ar_resid(wb)
out['prewhitened_ccf_begin_date']={'n':n,'two_se':float(2/np.sqrt(n)),'lags':{k:float(np.corrcoef(rb[:n-k],rc[k:])[0,1]) for k in range(0,9)},'note':'workers by stated begin week t against claims residual at week t+k, training window only'}
json.dump(out,open('week4/wk4_results.json','w'),indent=1,default=str)
P.drop(columns=['b_sched','b_wn4']).round(1).to_csv('week4/wk4_holdout_predictions.csv',index=False)
# ---- chart: MAE by half-year, three bars per period
fig,ax=plt.subplots(figsize=(8,4.2),dpi=200); per=sorted(P.period.unique()); show=[('last_value_x_season','Baseline: last value x seasonal ratio (no fit)','#8a8a8a'),('ar_plus_warn','Method: seasonal AR + WARN','#4a6fa5'),('boost_plus_warn','Alternative: gradient boosting + WARN','#c0504d')]
for k,(m,lab,col) in enumerate(show):
    v=[res[m]['by_period'][p] for p in per]; bars=ax.bar(np.arange(len(per))+(k-1)*0.27,v,0.25,label=lab,color=col)
    for x,val in zip(np.arange(len(per))+(k-1)*0.27,v): ax.text(x,val+6,f'{val:.0f}',ha='center',fontsize=8)
ax.set_xticks(range(len(per))); ax.set_xticklabels([f"{p}\n(n = {out['period_n'][p]})" for p in per]); ax.set_ylabel('Mean absolute error, claims per week')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.set_title(f"4-week-ahead forecast error on the holdout, Colorado initial claims\nJan 2025 - Oct 2026, {len(P)} weeks, refit every week on past data only",fontsize=11,loc='left'); ax.set_ylim(0,470); ax.legend(frameon=False,fontsize=8.5,loc='upper left',ncol=1)
fig.text(0.01,0.01,"Sources: FRED COICLAIMS (weekly, NSA); CDLE Colorado WARN lists 2021-2026. Code: code/method_wk4.py",fontsize=7,color='#555')
plt.tight_layout(rect=(0,0.03,1,1)); plt.savefig('week4/Wk4_holdout_chart.png')
print(json.dumps({k:out[k] for k in ['exploratory_big_sched','prewhitened_ccf','prewhitened_ccf_begin_date','train_f_test','other_horizons','setup']},indent=1)); 
for m in MODELS: print(f"{m:26s} MAE {res[m]['mae']:6.1f}  MAPE {res[m]['mape']:.3f}  bias {res[m]['bias']:7.1f}  "+'  '.join(f"{k} {v:5.0f}" for k,v in res[m]['by_period'].items()))
for k,v in cmp.items(): print(f"{k:48s} diff {v['mae_diff']:6.1f}  DM p {v['dm_p']:.3f}  CI {v['block_boot_ci'][0]:.0f}..{v['block_boot_ci'][1]:.0f}  first better {v['share_weeks_first_better']:.0%}  "+' '.join(f"{x:.0f}" for x in v['by_period'].values()))
