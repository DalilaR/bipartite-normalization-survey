import numpy as np, pandas as pd, scipy.sparse as sp, json, io, contextlib
from scipy.stats import spearmanr
np.seterr(all='ignore')
src=open('experiments.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index('# ---------- 1 structure')])
o={}
# toy
M=np.array([[1,1,1,1,1,1],[1,1,1,1,0,0],[1,1,0,0,1,0],[1,1,0,0,0,0],[1,0,1,0,0,0]],float); print('toy',support_test(M),fc(M)[2])
rows={};cols={}
for k,f in METH.items():
    if k in('FC',):
        a,b,_=f(M); a,b=np.exp(a),np.exp(b)
    else: a,b,_=f(M)
    if k!='ECI': a,b=a/a.max(),b/b.max()
    rows[k]=a.round(2);cols[k]=b.round(2)
print(pd.DataFrame(rows).T.to_string());print(pd.DataFrame(cols).T.to_string())
X,i=ipfp(M,np.full(5,6.),np.full(6,5.)); print('SK scaled',X.round(2),i)
o['toy']=dict(rows={k:list(v) for k,v in rows.items()},cols={k:list(v) for k,v in cols.items()})
# GDP bootstrap
gd=np.log(g.set_index('country').value.loc[tn].values); sc={k:np.asarray(f(D['Trade'])[0]) for k,f in METH.items()}
bs={k:[] for k in sc}
for _ in range(2000):
    q=rng.integers(0,len(gd),len(gd))
    for k in sc: bs[k].append(spearmanr(sc[k][q],gd[q])[0])
o['gdp_ci']={k:(round(spearmanr(sc[k],gd)[0],3),*np.percentile(v,[2.5,97.5]).round(3)) for k,v in bs.items()}
o['eci_minus_fc']=list(np.percentile(np.array(bs['ECI'])-np.array(bs['FC']),[2.5,97.5]).round(3)); print(o['gdp_ci'],o['eci_minus_fc'])
# recommendation: 10 random hold-outs, hit rate at 10; * = uses the user's own films
A=D['Movies'].tocsr(); m,n=A.shape; U=np.where(np.asarray(A.sum(1)).ravel()>=5)[0]; H={}; o['users']=[len(U),m]
for rep in range(10):
    B=A.tolil(); held={}
    for u in U: j=rng.choice(A[u].indices); B[u,j]=0; held[u]=j
    B=B.tocsr(); B.eliminate_zeros(); ok=np.asarray(B.sum(0)).ravel()>0; Bc=B[:,ok].toarray(); pos_=np.full(n,-1); pos_[ok]=np.arange(ok.sum()); dr=np.maximum(Bc.sum(1),1); dc=Bc.sum(0)
    S=Bc/np.sqrt(dr)[:,None]/np.sqrt(dc); V0=Bc/dr[:,None]
    def hr(X):
        X=np.where(Bc[U]>0,-np.inf,X[U] if len(X)==m else X); h=[]
        for i,u in enumerate(U):
            j=pos_[held[u]]
            if j<0: h.append(0); continue
            s=X[i]; h.append((1+(s>s[j]).sum()+((s==s[j]).sum()-1)/2)<=10)
        return np.mean(h)
    G=S@S.T; I=np.eye(m)
    def bi(al,be): X=(al*(1-be)*V0@S.T+(1-al)*I)@np.linalg.inv(I-al*be*G); return be*(X@S)+(1-be)*V0
    def add(k,X): H.setdefault(k,[]).append(hr(X))
    mm=Bc.sum(1)>0; Bs=sp.csr_matrix(Bc[mm])
    for k in ['Degree/SALSA','HITS','PageRank','BiRank','NEC-max']: add(k,np.tile(METH[k](Bs)[1],(m,1)))
    add('Random',rng.random(Bc.shape))
    add('Prior only',V0)
    add('Co-occurrence*',(Bc@Bc.T)@Bc)
    Z=Bc/np.sqrt(dc); add('Item cosine*',(Z@Bc.T)@Z)
    add('One pass*',(V0@S.T)@S)
    add('BiRank*',bi(.85,.85))
    for al in (.1,.3,.5,.7,.95): add(f'BiRank* ({al})',bi(al,al))
    # personalised PageRank on bipartite graph, restart at user
    P=(Bc/dc)@(Bc/dr[:,None]).T; X=.15*np.linalg.inv(I-.85**2*P); Y=.85*((X/1).T@(Bc/dr[:,None]))
    add('PageRank*',Y)
o['rec']={k:(round(np.mean(v),3),round(np.std(v,ddof=1),3)) for k,v in H.items()}
o['rec_onepass_beats_birank']=int((np.array(H['One pass*'])>np.array(H['BiRank*'])).sum()); print(o['rec'],o['users'],o['rec_onepass_beats_birank'])
# table repair with known totals
dec=(mv.year//10*10).clip(lower=1970).fillna(1970).astype(int); gen=mv.genres.fillna('x').str.split('|').str[0]; top=gen.value_counts().index[:8]; ok=gen.isin(top)
N=pd.crosstab(gen[ok],dec[ok]).values.astype(float); r0,s0=N.sum(1),N.sum(0); w=(1/(1+np.arange(5)))[None]*np.linspace(1,3,8)[:,None]; p=(N*w)/(N*w).sum(); E={}; KL={}
for _ in range(200):
    s=rng.multinomial(2000,p.ravel()).reshape(N.shape)+.5
    for k,X in {'raw':s/s.sum()*N.sum(),'rows only':s*(r0/s.sum(1))[:,None],'columns only':s*(s0/s.sum(0)),'independence r*s/total':np.outer(r0,s0)/N.sum(),'IPFP':ipfp(s,r0,s0)[0]}.items(): E.setdefault(k,[]).append(abs(X-N).sum()/N.sum()); KL.setdefault(k,[]).append((N*np.log(N/X)-N+X).sum()/N.sum())
o['table']={k:round(np.mean(v),3) for k,v in E.items()}; o['table_I']={k:round(np.mean(v),4) for k,v in KL.items()}; o['table_down']=[float((np.array(d['raw'])>np.array(d['IPFP'])).mean()) for d in (E,KL)]; print(o['table'],o['table_I'],o['table_down'],'min cell',N.min())
json.dump(o,open('extra.json','w'),default=lambda x:float(x))
