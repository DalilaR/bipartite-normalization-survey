import numpy as np, itertools
from bna import *
r=np.random.default_rng(0); cnt={}
for k in range(600):
    m,n=r.integers(2,6),r.integers(2,8); M=(r.random((m,n))<r.uniform(.35,.85)).astype(float)
    if (M.sum(0)==0).any() or (M.sum(1)==0).any(): continue
    if largest_component(M)[0].shape!=(m,n): continue
    d=min([m*int((M[list(S)].sum(0)>0).sum())-n*len(S) for q in range(1,m) for S in itertools.combinations(range(m),q)] or [1])
    truth='full' if d>0 else 'partial' if d==0 else 'none'
    got,S=support_test(M); assert got==truth,(M,got,truth)
    if got!='full':
        v=m*int((M[S].sum(0)>0).sum())-n*len(S); assert (v==0) if got=='partial' else v<0,(M,S,v)
    f=fc(M,maxit=4000)[2]; assert f['converged']==(truth=='full'),(M,truth,f)
    cnt[truth]=cnt.get(truth,0)+1
print('support test = brute force = observed FC convergence:',cnt)
M=(r.random((12,20))<.4).astype(float); M=largest_component(M)[0].toarray()
print('SALSA=degree',np.abs(salsa(M)[0]-degree(M)[0]).max())
U,s,V=np.linalg.svd(M); h=hits(M)[0]; print('HITS=svd',np.abs(h/np.linalg.norm(h)-abs(U[:,0])).max())
lf=fc(M)[0]; X,i=ipfp(M,np.full(M.shape[0],M.shape[1]*1.),np.full(M.shape[1],M.shape[0]*1.))
u=X.sum(1)*0+np.array([ (X[a]/np.where(M[a]>0,1,np.inf)).max() for a in range(len(M))])
W=np.exp(-lf)[:,None]*M*np.exp(fc(M)[1])[None]; print('FC scaled matrix = IPFP',np.abs(W/W.sum()-X/X.sum()).max())
x=power_map(M,-1+1e-9)[0]; print('power map g->-1 = FC, spearman',np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(lf)))[0,1])
print('power g=0 = degree',np.ptp(power_map(M,0.)[0]/M.sum(1)))
