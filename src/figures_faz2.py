from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, json
from matplotlib.ticker import FuncFormatter
from src.load_data import load_caltech_sessions
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y','grid.color':'#dcdfe3','axes.linewidth':.65,'xtick.major.size':0,'ytick.major.size':0,'axes.labelpad':3})
P=Path('reports/faz2');D=Path('reports/figures');c='#064664'; a='#ad4417';g='#247365'
def save(name):
 plt.savefig(D/f'{name}.png',dpi=350,bbox_inches='tight',pad_inches=.025);plt.close()
fig,ax=plt.subplots(figsize=(3.46,1.42))
m=load_caltech_sessions().set_index('connectionTime_utc').resample('MS').size();t=np.arange(len(m))
ax.bar(t,m,color=[c if x<'2019-10' else g if x<'2020-03' else '#bbb' if x<'2020-11' else a for x in m.index.strftime('%Y-%m')],width=.86)
ax.set_xticks([0,9,21,31,41],['04/18','01/19','01/20','11/20','09/21'])
ax.set_ylim(0,2700);ax.set_ylabel('Aylık oturum');ax.text(26.5,1700,'Hariç',ha='center',color='#555');ax.axvspan(22.5,30.5,color='#888',alpha=.12)
save('faz2_sessions')
r=json.loads((P/'acn_diagnostics.json').read_text())
fig,ax=plt.subplots(figsize=(3.46,1.75));ix=np.arange(5)
for key,h,col,label in [('corrected',-.18,g,'Düzeltilen'),('introduced',.18,a,'Yeni hata')]:
 v=[r[m][key] for m in ['linear','rf','xgb','bilstm','hybrid']]
 b=ax.barh(ix+h,v,.32,color=col,label=label);ax.bar_label(b,padding=2,fontsize=7.4)
ax.set_yticks(ix,['Lojistik','Orman','XGBoost','BiLSTM','Hibrit']);ax.invert_yaxis();ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.45,.95),frameon=False)
ax.set_xlim(0,155);ax.set_xticks([0,50,100,150]);ax.grid(False);ax.grid(axis='x')
save('faz2_changes')
d=np.load(P/'norway_test.npz');s=pd.to_datetime(d['hour'],utc=True).tz_convert('Europe/Oslo'); mask=(s>='2020-01-06') & (s<'2020-01-08')
fig,ax=plt.subplots(figsize=(3.46,1.59))
for k,col,label in [('y',c,'Gözlem'),('linear',g,'Doğrusal'),('rf',a,'Orman')]:
 ax.plot(d[k][mask,list(d['id']).index('TRO_R')],color=col,label=label,lw=1.3,ls={'y':'-','linear':'--','rf':':'}[k])
ax.set_xticks([0,12,24,36,47],['6 Oca.','12.00','7 Oca.','12.00','23.00']);ax.legend(ncol=3,bbox_to_anchor=(.5,1.21),loc='upper center',frameon=False,columnspacing=.85,handlelength=1.5)
ax.set_ylabel('Bağlı oturum');ax.set_yticks([0,10,20,30]);ax.set_ylim(-1,37);save('faz2_norway')

# Ham envanter paydasıyla veri setinin tam dönem saat profili.
from src.urbanev import load_zone_tables
tables = load_zone_tables(Path('data/raw/UrbanEVDataset'))
counts = tables['occupancy']
hourly = counts.sum(axis=1).groupby(counts.index.hour).mean()
profile = 100 * hourly / tables['zones'].loc[counts.columns, 'charge_count'].sum()
fig, ax = plt.subplots(figsize=(3.46, 1.34))
ax.plot(profile.index, profile, color=c, lw=1.5)
ax.scatter([1, 15], profile.loc[[1, 15]], color=a, zorder=3, s=12)
ax.set_xticks([0, 6, 12, 18, 23])
ax.set_ylim(15, 27)
ax.set_yticks([16, 19, 22, 25])
ax.set_ylabel('Doluluk (%)')
ax.set_xlabel('Shenzhen yerel saati')
save('faz2_urban_profile')
print(profile.loc[[1, 15]])
