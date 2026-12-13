"""Week 7 appendix slide: does the answer depend on the seasonal pattern? Numbers from week4/wk4_results.json and week5/wk5_results.json."""
import json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
w4=json.load(open('week4/wk4_results.json')); w5=json.load(open('week5/wk5_results.json'))
h=w4['holdout']; c=w5['caveat_seasonal_index']
rows=[('Simple forecast\n(2010–2019 pattern)\n— the one I recommend',c['mae_2010_2019_index'],'#2f6f9f'),
      ('Same week\nlast year\n(no pattern at all)',c['same_week_last_year_mae'],'#2f6f9f'),
      ('Simple forecast\n(2022–2024 pattern)',c['mae_2022_2024_index'],'#9fb8cc'),
      ('Forecast with\nlayoff notices',h['ar_plus_warn']['mae'],'#c0504d')]
fig,ax=plt.subplots(figsize=(9,4.8),dpi=150)
b=ax.bar([r[0] for r in rows],[r[1] for r in rows],color=[r[2] for r in rows],width=0.6)
for bar,r in zip(b,rows): ax.text(bar.get_x()+bar.get_width()/2,r[1]+6,f'{r[1]:.0f}',ha='center',fontsize=12,fontweight='bold')
ax.set_ylabel('Average miss, claims a week'); ax.set_ylim(0,370)
ax.set_title('Two of three forecasts without notices beat the forecast with notices\n95 weeks, Jan 2025 – Oct 2026, four weeks ahead',fontsize=11,loc='left')
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.text(0,-0.30,'Source: FRED COICLAIMS and CDLE WARN notices; holdout results from week4/wk4_results.json and week5/wk5_results.json.',transform=ax.transAxes,fontsize=7.5,color='#555')
plt.tight_layout(); plt.savefig('week7/Wk7_appendix_seasonal_check.png'); print([ (r[0].split(chr(10))[0],round(r[1],1)) for r in rows])
