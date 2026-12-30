import json, pandas as pd, numpy as np, seaborn as sns, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Nimbus Roman','TeX Gyre Termes','DejaVu Serif'],'font.size':8,'pdf.fonttype':42})
nm={'Degree/SALSA':'Degree/SALSA','Power +0.5':'Power +0.5','Power -0.5':'Power −0.5'}
fig,ax=plt.subplots(2,3,figsize=(7.16,5.0),sharex=True,sharey=True)
for j,d in enumerate(['Trade','Pollination','Movies']):
    for i,s in enumerate(['rows','cols']):
        C=pd.read_csv(f'agree_{s}_{d}.csv',index_col=0).rename(index=nm,columns=nm); a=ax[i,j]
        an=C.map(lambda v:f'{v:.2f}'.replace('0.','.').replace('-','−').replace('1.00','1'))
        sns.heatmap(C,ax=a,vmin=-1,vmax=1,cmap='RdBu',center=0,annot=an,fmt='',annot_kws={'size':4.8},cbar=False,linewidths=.3,square=True)
        side={'Trade':('countries','products'),'Pollination':('plants','insects'),'Movies':('users','movies')}[d][i]
        a.set_title(f'{d}: {side}',fontsize=8); a.tick_params(labelsize=6,length=0)
fig.tight_layout(pad=.4); cb=fig.colorbar(ax[0,0].collections[0],ax=ax,shrink=.5,pad=.01); cb.set_label('Spearman correlation',fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig('fig_agree.pdf',bbox_inches='tight')
r=json.load(open('results.json')); x=json.load(open('extra.json'))
fig,ax=plt.subplots(1,4,figsize=(7.16,2.25),gridspec_kw={'width_ratios':[1,1,1,.8]}); hi='#1f5a93'; lo='#b9c4cf'
def bars(a,d,err=None,t='',xl=''):
    s=pd.Series(d).sort_values(); a.barh(s.index.str.replace('-0','−0'),s.values,color=[hi if k==s.index[-1] else lo for k in s.index],height=.72,
      xerr=None if err is None else np.array([err[k] for k in s.index]).T,error_kw=dict(lw=.7,ecolor='#444'))
    a.set_title(t,fontsize=8,loc='left'); a.set_xlabel(xl,fontsize=7); a.tick_params(labelsize=6); sns.despine(ax=a)
g=x['gdp_ci']; bars(ax[0],{k:v[0] for k,v in g.items()},{k:(v[0]-v[1],v[2]-v[0]) for k,v in g.items()},'(a) Income per capita','Spearman correlation')
bars(ax[1],r['ext'],None,'(b) Extinction area','area (larger is better)')
c={k.replace('Co-occurrence*','Unnormalized pass*'):v for k,v in x['rec'].items() if k not in('Prior only','Item cosine*') and '(' not in k}; bars(ax[2],{k:v[0] for k,v in c.items()},{k:(v[1],v[1]) for k,v in c.items()},'(c) Recommendation','hit rate at 10')
p=x['table']; bars_=[('raw','Raw sample'),('rows only','Rows only'),('columns only','Columns only'),('IPFP','IPFP')]; a=ax[3]; a.barh([b for _,b in bars_][::-1],[p[k] for k,_ in bars_][::-1],color=[hi]+[lo]*3,height=.6); a.set_title('(d) Table repair',fontsize=8,loc='left'); a.set_xlabel('error (smaller is better)',fontsize=7); a.tick_params(labelsize=6); sns.despine(ax=a)
fig.tight_layout(pad=.4,w_pad=.8); fig.savefig('fig_tasks.pdf')
