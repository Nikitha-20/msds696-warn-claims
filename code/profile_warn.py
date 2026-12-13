"""Week 2 Data Profile Card - Colorado WARN notices 2021-2026 + FRED COICLAIMS.
Reads the raw CSVs in ../data, normalises the two schemas, and prints the facts,
traps and the missing-values test used in the Week 2 status report."""
import csv, re, statistics, math, datetime as dt
from collections import Counter, defaultdict
D='data/'
# ---------- column maps per year (raw header -> normalised field) ----------
MAPS={
 2021:{'company':'Company Name','warn':'WARN Date','perm':'Total number of permanent layoffs ','temp':'Total number of temporary layoffs ','furl':'Total number of furloughs ','begin':'Begin date of layoffs','end':'End date of layoffs','naics':'NAICS','rev':'Is this a NEW WARN or a REVISION?'},
 2022:{'company':'Company Name','warn':'WARN Date','total':'Total Layoffs','perm':'# Perm','temp':'#Temp','furl':'#Furloughs','begin':'Begin Date','end':'End Date','naics':'Sector 33 (6414) Guided Missle & Space Vehicle','rev':'Is this a NEW WARN or a REVISION?'},
 2023:{'company':'Company ','warn':'WARN Date','received':'Received','total':'Total Layoffs','co':'Total CO','perm':'# Perm','temp':'#Temp','furl':'#Furloughs','begin':'Begin Date','end':'End Date','naics':'NAICS','rev':'Is this a NEW WARN or a REVISION?'},
 2024:{'company':'Company Name','warn':'WARN Date','received':'Received','total':'Total Layoffs','co':'CO Layoffs','perm':'# Permanent','temp':'#Temp','furl':'#Furloughs','begin':'Begin Date','end':'End Date','naics':'NAICS'},
 2025:{'company':'Company','warn':'WARN Date','received':'Received','total':'Total Notified','co':'CO Layoffs','perm':'# Permanent','temp':'#Temp','furl':'#Furloughs','begin':'Begin Date','end':'End Date','naics':'NAICS'},
 2026:{'company':'Company','warn':'WARN Date','received':'Received','total':'Total Notified','co':'CO Notifications','perm':'# Permanent','temp':'#Temp','furl':'#Furloughs','begin':'Begin Date','end':'End Date','naics':'NAICS'},
}
def num(s):
    s=(s or '').strip().replace(',','')
    return int(s) if re.fullmatch(r'\d+',s) else None
DATE_PATTERNS=[('%m/%d/%y',r'\d{1,2}/\d{1,2}/\d{2}'),('%m/%d/%Y',r'\d{1,2}/\d{1,2}/\d{4}'),('%m-%d-%y',r'\d{1,2}-\d{1,2}-\d{2}'),('%m-%d-%Y',r'\d{1,2}-\d{1,2}-\d{4}')]
def pdate(s):
    s=(s or '').strip()
    if not s: return None,'blank'
    for fmt,rx in DATE_PATTERNS:
        if re.fullmatch(rx,s):
            try: return dt.datetime.strptime(s,fmt).date(),fmt
            except ValueError: return None,'invalid'
    if re.fullmatch(r'\d{1,2}/\d{2}',s): return None,'month-only'
    return None,'unparseable'
rows=[]; raw_counts={}; junk={}
for y,m in MAPS.items():
    r=list(csv.reader(open(f'{D}CO_WARN_{y}.csv',encoding='utf-8')))
    h=r[0]; idx={k:h.index(v) for k,v in m.items()}
    raw_counts[y]=len(r)-1; junk[y]=[]
    for line in r[1:]:
        g=lambda k: line[idx[k]].strip() if k in idx and idx[k]<len(line) else ''
        comp=g('company')
        # trailing total / blank / note rows
        if comp=='' or comp.upper().startswith('NOTE'):
            junk[y].append(line[:6]); continue
        rec=dict(year=y,company=comp,warn_raw=g('warn'),begin_raw=g('begin'),end_raw=g('end'),received_raw=g('received'),
                 total=num(g('total')),co=num(g('co')),perm=num(g('perm')),temp=num(g('temp')),furl=num(g('furl')),naics=g('naics'),
                 rev_field=g('rev'))
        rec['is_update']=bool(re.search(r'update|supplement|correction|revision',comp,re.I)) or rec['rev_field'].lower().startswith('rev')
        rec['warn'],rec['warn_fmt']=pdate(rec['warn_raw']); rec['begin'],rec['begin_fmt']=pdate(rec['begin_raw'])
        # Colorado-specific headcount: CO column when present, else permanent+temp+furlough
        # blank CO column + blank permanent column = missing, not zero (temp/furlough cells are often 0 by default)
        if rec['co'] is not None: rec['co_workers']=rec['co']
        elif rec['perm'] is not None: rec['co_workers']=rec['perm']+(rec['temp'] or 0)+(rec['furl'] or 0)
        else: rec['co_workers']=None
        rows.append(rec)
N=len(rows)
print('=== FACT 1: rows per year (raw sheet rows -> notice rows after dropping total/blank/note rows)')
for y in MAPS: print(f'  {y}: raw {raw_counts[y]:3d} -> notices {sum(r["year"]==y for r in rows):3d}   dropped: {[j[:5] for j in junk[y]]}')
print(f'  TOTAL notice rows: {N}')
print('\n=== FACT 2: schemas')
for y in MAPS:
    h=list(csv.reader(open(f'{D}CO_WARN_{y}.csv',encoding='utf-8')))[0]; print(f'  {y}: {len(h)} columns; headcount col = {MAPS[y].get("co") or MAPS[y].get("total") or "perm+temp+furl"}; begin col = {MAPS[y]["begin"]!r}')
upd=[r for r in rows if r['is_update']]
print(f'\n=== FACT 3 / TRAP A: update/supplement/correction/revision rows: {len(upd)} of {N} ({100*len(upd)/N:.1f}%)')
print('  examples:', [(r["year"],r["company"][:40],r["co_workers"]) for r in upd[:8]])
new=[r for r in rows if not r['is_update']]
cw=[r['co_workers'] for r in new if r['co_workers'] is not None]
print(f'\n=== FACT 4: Colorado workers per NEW notice (n={len(cw)} with a count; {len(new)-len(cw)} blank)')
cw_s=sorted(cw); q=lambda p: cw_s[int(p*(len(cw_s)-1))]
print(f'  min {min(cw)}  q1 {q(.25)}  median {statistics.median(cw)}  q3 {q(.75)}  max {max(cw)}  sum {sum(cw)}')
for thr in (50,100): print(f'  notices with >= {thr} CO workers: {sum(c>=thr for c in cw)} ({100*sum(c>=thr for c in cw)/len(cw):.1f}%)  workers covered: {sum(c for c in cw if c>=thr)} ({100*sum(c for c in cw if c>=thr)/sum(cw):.1f}%)')
print('  per year new notices / with count / median / n>=100:')
for y in MAPS:
    yy=[r for r in new if r['year']==y]; c=[r['co_workers'] for r in yy if r['co_workers'] is not None]
    print(f'    {y}: {len(yy):3d} / {len(c):3d} / {statistics.median(c) if c else None} / {sum(x>=100 for x in c)}')
print('\n=== FACT 5 / TRAP C: date formats')
print('  WARN Date formats:', Counter(r['warn_fmt'] for r in rows))
print('  Begin Date formats:', Counter(r['begin_fmt'] for r in rows))
odd=[(r['year'],r['company'][:30],r['warn_raw'],r['begin_raw'],r['received_raw']) for r in rows if r['warn_fmt'] in ('blank','invalid','month-only','unparseable') or r['begin_fmt'] in ('invalid','month-only','unparseable')]
print('  odd WARN/Begin values:', odd)
lead=[(r['begin']-r['warn']).days for r in rows if r['warn'] and r['begin']]
neg=[(r['year'],r['company'][:30],r['warn_raw'],r['begin_raw']) for r in rows if r['warn'] and r['begin'] and (r['begin']-r['warn']).days<0]
far=[(r['year'],r['company'][:30],r['warn_raw'],r['begin_raw']) for r in rows if r['warn'] and r['begin'] and (r['begin']-r['warn']).days>400]
yr_mismatch=[(r['year'],r['company'][:30],r['warn_raw']) for r in rows if r['warn'] and abs(r['warn'].year-r['year'])>1]
print(f'  lead time notice->begin (n={len(lead)}): median {statistics.median(lead)} days, q1 {sorted(lead)[len(lead)//4]}, q3 {sorted(lead)[3*len(lead)//4]}; negative: {len(neg)}; >400 days: {len(far)}')
print('  negative examples:', neg[:6]); print('  >400d examples:', far); print('  WARN year far from sheet year:', yr_mismatch)
print('\n=== FACT 6: NAICS text formats'); 
pat=Counter()
for r in rows:
    s=r['naics']
    if not s: pat['blank']+=1
    elif re.match(r'^\s*Sector',s,re.I): pat['"Sector NN: text"']+=1
    elif re.match(r'^\s*\d{2},\s?\d{3,4}',s): pat['"NN,NNNN: text"']+=1
    elif re.match(r'^\s*\d{5,6}',s): pat['"NNNNNN - text"']+=1
    elif re.match(r'^\s*\d{2}[:\-]',s) or re.match(r'^\s*\d{2}-\d{2}',s): pat['"NN: text" / "31-33"']+=1
    else: pat['other free text']+=1
print('  ',pat); print('  distinct NAICS strings:',len(set(r["naics"].strip().lower() for r in rows)))
print('\n=== TRAP B: company-wide vs Colorado headcount disagree')
dis=[(r['year'],r['company'][:30],r['total'],r['co']) for r in rows if r['total'] is not None and r['co'] is not None and r['total']!=r['co']]
print(f'  rows where Total != CO: {len(dis)} of {sum(1 for r in rows if r["total"] is not None and r["co"] is not None)} with both;', dis[:10])
print('\n=== "No Change" / text in numeric columns')
txt=[(r['year'],r['company'][:30],k,r[k+'_raw'] if k+'_raw' in r else None) for r in rows for k in ()]
for y,m in MAPS.items():
    r_=list(csv.reader(open(f'{D}CO_WARN_{y}.csv',encoding='utf-8'))); h=r_[0]
    for key in ('co','total','perm'):
        if key in m:
            i=h.index(m[key]); bad=[(line[0] if y>=2024 else line[3], line[i]) for line in r_[1:] if i<len(line) and line[i].strip() and num(line[i]) is None]
            if bad: print(f'  {y} {m[key]!r}: non-numeric values {bad}')
print('\n=== MISSING-VALUES CHECK: is a blank Colorado headcount independent of update status? (Fisher exact, 2x2)')
a=sum(1 for r in rows if r['is_update'] and r['co_workers'] is None); b=sum(1 for r in rows if r['is_update'] and r['co_workers'] is not None)
c=sum(1 for r in rows if not r['is_update'] and r['co_workers'] is None); d=sum(1 for r in rows if not r['is_update'] and r['co_workers'] is not None)
print(f'  update rows: blank {a}, has count {b} -> {100*a/(a+b):.1f}% blank');print(f'  new rows:    blank {c}, has count {d} -> {100*c/(c+d):.1f}% blank')
def fisher(a,b,c,d):
    n=a+b+c+d; r1=a+b; c1=a+c
    def p(x): return math.comb(r1,x)*math.comb(n-r1,c1-x)/math.comb(n,c1)
    p0=p(a); return sum(p(x) for x in range(max(0,c1-(n-r1)),min(r1,c1)+1) if p(x)<=p0+1e-12)
print(f'  two-sided Fisher exact p = {fisher(a,b,c,d):.4f};  odds ratio = {(a*d)/(b*c) if b*c else float("inf"):.2f}')
print('\n=== MISSING-VALUES CHECK 2: blank Begin Date by schema era (chi-square 2x2)')
e1=[r for r in rows if r['year']<=2023]; e2=[r for r in rows if r['year']>=2024]
a2=sum(r['begin'] is None for r in e1); b2=len(e1)-a2; c2=sum(r['begin'] is None for r in e2); d2=len(e2)-c2
n=a2+b2+c2+d2; exp=lambda rt,ct: rt*ct/n
chi=sum((o-e)**2/e for o,e in [(a2,exp(a2+b2,a2+c2)),(b2,exp(a2+b2,b2+d2)),(c2,exp(c2+d2,a2+c2)),(d2,exp(c2+d2,b2+d2))])
pchi=math.erfc(math.sqrt(chi/2))  # df=1
print(f'  2021-23 form era: blank begin {a2}/{len(e1)} ({100*a2/len(e1):.1f}%);  2024-26 curated: {c2}/{len(e2)} ({100*c2/len(e2):.1f}%);  chi2={chi:.2f}, p={pchi:.4f}; Fisher p={fisher(a2,b2,c2,d2):.4f}')
print('\n=== CLAIMS (FRED COICLAIMS)')
cl=[(dt.date.fromisoformat(a),int(b)) for a,b in csv.reader(open(D+'COICLAIMS.csv')) if a!='observation_date' and b not in ('','.')]
w=[(d_,v) for d_,v in cl if d_>=dt.date(2021,1,2)]
v=[x for _,x in w]; print(f'  all rows {len(cl)}, range {cl[0][0]}..{cl[-1][0]};  2021-01-02..{w[-1][0]}: {len(w)} weeks, median {statistics.median(v)}, min {min(v)} ({w[v.index(min(v))][0]}), max {max(v)} ({w[v.index(max(v))][0]})')
v20=[x for d_,x in cl if d_.year==2020]; print(f'  2020 for comparison: max {max(v20)}, median {statistics.median(v20)}')
gaps=[(w[i][0],(w[i][0]-w[i-1][0]).days) for i in range(1,len(w)) if (w[i][0]-w[i-1][0]).days!=7]; print('  non-7-day gaps:',gaps)
print('\n=== WEEKLY WARN COUNTS (new notices, by notice week ending Saturday)')
wk=Counter()
for r in new:
    if r['warn']: 
        sat=r['warn']+dt.timedelta(days=(5-r['warn'].weekday())%7); wk[sat]+=1
weeks=[d_ for d_,_ in w]; counts=[wk.get(d_,0) for d_ in weeks]
print(f'  weeks {len(weeks)}, weeks with 0 notices {sum(c==0 for c in counts)} ({100*sum(c==0 for c in counts)/len(counts):.0f}%), mean {statistics.mean(counts):.2f}, max {max(counts)}')
import json; json.dump([{k:(str(v) if isinstance(v,dt.date) else v) for k,v in r.items()} for r in rows],open(D+'warn_normalised_preview.json','w'),indent=0)

# ---------- write the normalised notice table and the weekly join ----------
with open(D+'warn_notices_normalised.csv','w',newline='',encoding='utf-8') as f:
    wtr=csv.writer(f); wtr.writerow(['sheet_year','company','is_update','warn_date_raw','warn_date','begin_date_raw','begin_date','total_notified','co_workers','perm','temp','furlough','naics_raw'])
    for r in rows: wtr.writerow([r['year'],r['company'],int(r['is_update']),r['warn_raw'],r['warn'] or '',r['begin_raw'],r['begin'] or '',r['total'] if r['total'] is not None else '',r['co_workers'] if r['co_workers'] is not None else '',r['perm'] if r['perm'] is not None else '',r['temp'] if r['temp'] is not None else '',r['furl'] if r['furl'] is not None else '',r['naics']])
wk_workers=Counter(); wk_50=Counter()
for r in new:
    if r['warn'] and r['co_workers'] is not None:
        sat=r['warn']+dt.timedelta(days=(5-r['warn'].weekday())%7); wk_workers[sat]+=r['co_workers']
        if r['co_workers']>=50: wk_50[sat]+=1
with open(D+'weekly_warn_claims.csv','w',newline='') as f:
    wtr=csv.writer(f); wtr.writerow(['week_ending_sat','initial_claims','warn_notices','warn_notices_50plus','warn_co_workers'])
    for d_,v_ in w: wtr.writerow([d_,v_,wk.get(d_,0),wk_50.get(d_,0),wk_workers.get(d_,0)])
print('\nwrote data/warn_notices_normalised.csv and data/weekly_warn_claims.csv')
