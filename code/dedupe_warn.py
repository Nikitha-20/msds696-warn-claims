"""Week 3: collapse WARN filing lines to notices and rebuild the weekly series.
Rule 1 (multi-location): non-update rows with the same notice date and the same first word of the employer name are one notice; Colorado workers summed. The 2023-02-27 block (19 rows, one SSI Venture closure across Aspen/Snowmass/Telluride stores) is one notice by hand.
Rule 2 (updates): an update/supplement/correction row is matched to the most recent earlier notice from the same employer (first word) within 365 days. If it carries a positive headcount: an Update/Correction/Revision replaces the original's headcount, a Supplement adds to it (a supplement is a second letter naming more workers). The update row is then dropped. Unmatched updates stay as their own notice.
"""
import pandas as pd, numpy as np, re
D='data/'
n=pd.read_csv(D+'warn_notices_normalised.csv')
n['warn_date']=pd.to_datetime(n.warn_date,errors='coerce'); n['begin_date']=pd.to_datetime(n.begin_date,errors='coerce')
def key(c):
    c=re.sub(r'[^a-z0-9 ]',' ',str(c).lower()).split()
    if not c: return ''
    return c[0] if len(c[0])>2 or len(c)==1 else c[0]+'_'+c[1]   # 'T&H' -> 't_h', not 't'
n['key']=n.company.map(key)
n.loc[n.warn_date.eq('2023-02-27')&(n.is_update==0),'key']='ssi_venture_2023'
base=n[n.is_update==0].copy(); upd=n[n.is_update==1].copy()
before=len(base)
agg=base.groupby(['key','warn_date'],as_index=False).agg(company=('company','first'),sheet_year=('sheet_year','first'),rows=('company','size'),
    co_workers=('co_workers',lambda s: s.sum(min_count=1)),total_notified=('total_notified',lambda s: s.sum(min_count=1)),
    begin_date=('begin_date','min'),naics_raw=('naics_raw','first'))
print(f'multi-location collapse: {before} non-update rows -> {len(agg)} notices ({(agg.rows>1).sum()} groups held {agg.rows[agg.rows>1].sum()} rows)')
agg['updated']=0; agg['headcount_original']=agg.co_workers
matched=0; replaced=0; added=0; kept=[]
for _,u in upd.sort_values('warn_date').iterrows():
    cand=agg[(agg.key==u.key)&(agg.warn_date<=u.warn_date)&(agg.warn_date>=u.warn_date-pd.Timedelta(days=365))]
    if len(cand):
        i=cand.warn_date.idxmax(); matched+=1; agg.loc[i,'updated']+=1
        if pd.notna(u.co_workers) and u.co_workers>0:
            if re.search('supplement',str(u.company),re.I): agg.loc[i,'co_workers']=(agg.loc[i,'co_workers'] if pd.notna(agg.loc[i,'co_workers']) else 0)+u.co_workers; added+=1
            else: agg.loc[i,'co_workers']=u.co_workers; replaced+=1
    else:
        kept.append(u)
print(f'updates: {len(upd)} rows, {matched} matched to an original ({replaced} updates/corrections replaced the headcount, {added} supplements added to it), {len(kept)} unmatched kept as notices')
if kept:
    k=pd.DataFrame(kept)[['key','warn_date','company','sheet_year','co_workers','total_notified','begin_date','naics_raw']]; k['rows']=1; k['updated']=0; k['headcount_original']=k.co_workers
    agg=pd.concat([agg,k],ignore_index=True)
agg=agg.sort_values('warn_date').reset_index(drop=True)
print(f'final: {len(agg)} notices from {len(n)} rows; CO workers total {agg.co_workers.sum():,.0f} (was {n.co_workers.sum():,.0f} summing every row)')
agg['lead_days']=(agg.begin_date-agg.warn_date).dt.days
agg.to_csv(D+'warn_notices_deduped.csv',index=False)
# weekly series, window 2021-01-02 .. last claims week
cl=pd.read_csv(D+'COICLAIMS.csv'); cl.columns=['week_ending_sat','initial_claims']; cl['week_ending_sat']=pd.to_datetime(cl.week_ending_sat)
cl=cl[cl.week_ending_sat>='2021-01-02']
def wk(d): return d+pd.to_timedelta((5-d.dt.weekday)%7,unit='D')  # Saturday on/after
a=agg[agg.warn_date>='2021-01-01'].copy(); a['wk_notice']=wk(a.warn_date)
b=agg[agg.begin_date.notna()&(agg.begin_date>='2021-01-01')].copy(); b['wk_begin']=wk(b.begin_date)
w=cl.set_index('week_ending_sat')
w['notices']=a.groupby('wk_notice').size(); w['workers_noticed']=a.groupby('wk_notice').co_workers.sum()
w['notices_50plus']=a[a.co_workers>=50].groupby('wk_notice').size()
w['workers_begin']=b.groupby('wk_begin').co_workers.sum()
w=w.fillna(0).reset_index()
w.to_csv(D+'weekly_warn_claims_v2.csv',index=False)
print(f'weekly file: {len(w)} weeks; weeks with no new notice {(w.notices==0).mean():.1%}; max notices in a week {int(w.notices.max())}')
