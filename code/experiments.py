import numpy as np, pandas as pd, scipy.sparse as sp, json, time, sys
from scipy.stats import spearmanr, kendalltau, rankdata
from bna import *
np.seterr(all='ignore')
rng=np.random.default_rng(2026); out={}
# ---------- data
t=pd.read_csv('data/trade.csv'); g=pd.read_csv('data/gdp.csv').dropna(); g=g[g.value>0]
tot=t.groupby('country').value.sum(); keep=[c for c in tot.index if tot[c]>=1e6 and c in set(g.country)]
t=t[t.country.isin(keep)]; X=t.pivot_table(index='country',columns='product',values='value',aggfunc='sum',fill_value=0)
R=(X.values/X.values.sum(1,keepdims=True))/(X.values.sum(0)/X.values.sum()); T,r,c=largest_component(R>=1); tn=X.index[r]; tp=X.columns[c]
K=pd.read_csv('data/kato1990.csv',index_col=0); P,r2,c2=largest_component(K.values>0)
mv=pd.read_csv('data/movielens.csv'); pos=mv[mv.rating>=4]; uid,ui=np.unique(pos.userId,return_inverse=True); iid,ii=np.unique(pos.movieId,return_inverse=True)
Mv,ru,ci=largest_component(sp.csr_matrix((np.ones(len(pos)),(ui,ii))))
D={'Trade':T.astype(float),'Pollination':P.astype(float),'Movies':Mv.astype(float)}
def fcs(A,**k): a,b,i=fc(A,**k); return a,b,i
METH={'Degree/SALSA':degree,'HITS':hits,'PageRank':pagerank,'BiRank':birank,'ECI':eci,'Power +0.5':lambda A:power_map(A,.5),'Power -0.5':lambda A:power_map(A,-.5),
      'NEC-max':nec_max,'FC':lambda A:fcs(A,maxit=3000),'FC-reg':fc_reg}
# ---------- 1 structure
S={}
for n,A in D.items():
    st,W=support_test(A); f=fc(A,maxit=3000)[2]; f2=fc(A,maxit=5000,delta=1.)[2]
    S[n]=dict(m=A.shape[0],n=A.shape[1],links=int(A.nnz),density=round(A.nnz/np.prod(A.shape),4),support=st,witness=len(W),witness_neigh=int((A[W].sum(0)>0).sum()) if len(W) else 0,
      fc_conv=bool(f['converged']),fc_it=f['it'],fc_spread=round(float(f['log10spread']),1),fr_conv=bool(f2['converged']),fr_it=f2['it'],reg_it=fc_reg(A)[2]['it'],rho_reg_rows=[round(spearmanr(fc_reg(A,d)[0],fc_reg(A,.1)[0])[0],3) for d in (.01,.03,.3,1.)],rho_reg_cols=[round(spearmanr(fc_reg(A,d)[1],fc_reg(A,.1)[1])[0],3) for d in (.01,.03,.3,1.)])
    B=A.T.tocsr(); 
out['structure']=S; print(pd.DataFrame(S).T.to_string())
# ---------- 2 agreement
res={}; ag={}
for n,A in D.items():
    res[n]={}; it={}
    for k,f in METH.items():
        t0=time.time(); a,b,i=f(A); it[k]=(i['it'],round(time.time()-t0,3)); res[n][k]=(a,b)
    C=pd.DataFrame({k:rankdata(v[0]) for k,v in res[n].items()}).corr(); C2=pd.DataFrame({k:rankdata(v[1]) for k,v in res[n].items()}).corr()
    ag[n]=(C,C2); print('\nROWS',n,flush=True); print(C.round(2).to_string()); print('COLS',n); print(C2.round(2).to_string()); print(it)
    C.to_csv(f'agree_rows_{n}.csv'); C2.to_csv(f'agree_cols_{n}.csv')
    out['iters_'+n]=it
# ---------- 3 one weak link added to 40 random columns (same columns for every method)
# weakest row = lowest degree, ties broken by the lowest FC-reg score
wl=[]
for n,A in D.items():
    dr=np.asarray(A.sum(1)).ravel(); dc=np.asarray(A.sum(0)).ravel(); w=int(np.lexsort((fc_reg(A)[0],dr))[0]); N=A.shape[1]
    S=rng.choice([j for j in np.where(dc>=3)[0] if A[w,j]==0],40,replace=False)
    for k,f in METH.items():
        if k=='FC': continue                                     # FC does not converge on two datasets
        rk=rankdata(f(A)[1])/N; dl=[]
        for j in S:
            B=A.tolil(); B[w,j]=1; dl.append(100*(rankdata(f(B.tocsr())[1])[j]/N-rk[j]))
        q=np.percentile(dl,[50,25,75]).round(1)+0.; wl.append((n,k,*q))
wl=pd.DataFrame(wl,columns=['data','method','median','q25','q75']); print(wl.to_string()); wl.to_csv('weaklink.csv',index=False)
# ---------- 4 stability under 10% link removal (Trade and Pollination; FC left out because it does not converge on Pollination)
sb=[]
for n,A in D.items():
    if n=='Movies': continue
    co=A.tocoo()
    for rep in range(30):
        k=rng.random(co.nnz)>.1; B=sp.csr_matrix((co.data[k],(co.row[k],co.col[k])),shape=A.shape); L,rr,cc=largest_component(B)
        for q,f in METH.items():
            if q=='FC': continue
            sb.append((n,q,spearmanr(f(L)[0],res[n][q][0][rr])[0]))
sb=pd.DataFrame(sb,columns=['data','method','rho']).groupby(['data','method']).rho.agg(['mean','min']).round(3); print(sb.to_string()); sb.to_csv('stability.csv')
# ---------- 5a trade scores vs GDP per capita
gd=np.log(g.set_index('country').value.loc[tn].values)
gt={k:round(spearmanr(v[0],gd)[0],3) for k,v in res['Trade'].items()}; print('GDP pc spearman',gt); out['gdp']=gt
out['top']={k:[tn[i] for i in np.argsort(-res['Trade'][k][0])[:10]] for k in METH}; out['bottom']={k:[tn[i] for i in np.argsort(res['Trade'][k][0])[:5]] for k in METH}
for k in METH: print(k,out['top'][k],out['bottom'][k])
# ---------- 5b extinction area: remove active species (insects=columns) from most to least important; plants = rows go extinct when they lose all partners
def ext(A,order):
    A=np.asarray(A.todense())>0; left=A.sum(1).astype(int); alive=[1.]
    for j in order: left=left-A[:,j]; alive.append((left>0).mean())
    y=1-np.array(alive); return (y[1:]+y[:-1]).sum()/2/len(order)
P0=D['Pollination']; Pt=P0.T.tocsr()
def tied(sc,R=200):                                   # random order within ties
    sc=np.round(np.asarray(sc)/np.abs(sc).max(),12); return [ext(P0,np.lexsort((rng.random(len(sc)),-sc))) for _ in range(R)]
ex={k:round(np.mean(tied(f(Pt)[0])),4) for k,f in METH.items()}
ex['Random']=round(np.mean([ext(P0,rng.permutation(P0.shape[1])) for _ in range(200)]),4); print('extinction area',ex); out['ext']=ex
out['ext_deg_range']=[round(x,3) for x in (min(tied(degree(Pt)[0])),max(tied(degree(Pt)[0])))]
out['ext_cycles']={T:round(np.mean(tied(fc(Pt,maxit=T)[0],20)),4) for T in (5,10,30,100,300,1000,3000,10000,30000)}; print(out['ext_cycles'],out['ext_deg_range'])
_,W=support_test(P0); r=rankdata(fc(P0,maxit=3000)[0]); out['witness_is_bottom']=[len(W),float(r[W].max()),float(np.delete(r,W).min())]; print(out['witness_is_bottom'])
out['wl']=wl.values.tolist(); json.dump(out,open('results.json','w'),indent=1,default=str)
import pickle; pickle.dump((res,list(tn)),open('res.pkl','wb'))
