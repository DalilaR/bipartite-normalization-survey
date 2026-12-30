"""Reference implementations used in the survey. Dense/sparse numpy only.
Rows = layer U, columns = layer V. Every ranking method returns (row_scores, col_scores, info)."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.sparse.csgraph import maximum_flow, connected_components
from scipy.special import logsumexp

def largest_component(A):
    A=sp.csr_matrix(A); m,n=A.shape
    _,lab=connected_components(sp.bmat([[None,A],[A.T,None]]),directed=False)
    k=np.bincount(lab).argmax(); r=np.where(lab[:m]==k)[0]; c=np.where(lab[m:]==k)[0]
    return A[r][:,c],r,c

def _iterate(step,x,tol,maxit):
    for t in range(1,maxit+1):
        y=step(x)
        if np.abs(y-x).sum()<tol: return y,t
        x=y
    return x,maxit

def degree(A):
    A=sp.csr_matrix(A); r=np.asarray(A.sum(1)).ravel(); c=np.asarray(A.sum(0)).ravel()
    return r/r.sum(),c/c.sum(),dict(it=0)

def hits(A,tol=1e-10,maxit=10000):
    A=sp.csr_matrix(A)
    f=lambda h:(lambda z:z/z.sum())(A@(A.T@h))
    h,t=_iterate(f,np.ones(A.shape[0])/A.shape[0],tol,maxit); a=A.T@h
    return h,a/a.sum(),dict(it=t)

def salsa(A,tol=1e-10,maxit=10000):
    A=sp.csr_matrix(A).astype(float); dr=np.asarray(A.sum(1)).ravel(); dc=np.asarray(A.sum(0)).ravel()
    f=lambda h:A@((A.T@(h/dr))/dc)
    h,t=_iterate(f,np.ones(A.shape[0])/A.shape[0],tol,maxit); a=A.T@(h/dr)
    return h,a/a.sum(),dict(it=t)

def pagerank(A,alpha=.85,tol=1e-10,maxit=10000):
    A=sp.csr_matrix(A).astype(float); m,n=A.shape; B=sp.bmat([[None,A],[A.T,None]]).tocsr()
    d=np.asarray(B.sum(0)).ravel(); f=lambda p:alpha*(B@(p/d))+(1-alpha)/(m+n)
    p,t=_iterate(f,np.ones(m+n)/(m+n),tol,maxit); return p[:m],p[m:],dict(it=t)

def birank(A,u0=None,v0=None,alpha=.85,beta=.85,tol=1e-10,maxit=10000):
    A=sp.csr_matrix(A).astype(float); m,n=A.shape
    dr=np.asarray(A.sum(1)).ravel(); dc=np.asarray(A.sum(0)).ravel()
    S=sp.diags(dr**-.5)@A@sp.diags(dc**-.5)
    u0=np.ones(m)/m if u0 is None else u0; v0=np.ones(n)/n if v0 is None else v0
    f=lambda u:alpha*(S@(beta*(S.T@u)+(1-beta)*v0))+(1-alpha)*u0
    u,t=_iterate(f,u0.copy(),tol,maxit); return u,beta*(S.T@u)+(1-beta)*v0,dict(it=t)

def eci(A):
    A=sp.csr_matrix(A).astype(float); dr=np.asarray(A.sum(1)).ravel(); dc=np.asarray(A.sum(0)).ravel()
    S=(sp.diags(dr**-.5)@A@sp.diags(dc**-.5)).tocsr()
    if min(S.shape)<200: U,s,Vt=np.linalg.svd(S.toarray(),full_matrices=False)
    else:                                             # sparse solver, top three only
        U,s,Vt=svds(S,k=3,tol=1e-10,v0=np.ones(min(S.shape))/min(S.shape)**.5,maxiter=5000); o=np.argsort(-s); U,s,Vt=U[:,o],s[o],Vt[o]
    x=U[:,1]/np.sqrt(dr); y=Vt[1]/np.sqrt(dc)
    if np.corrcoef(x,dr)[0,1]<0: x,y=-x,-y
    z=lambda w:(w-w.mean())/w.std()
    return z(x),z(y),dict(it=0,gap=s[1]**2)

def _lse(vals,ptr):
    """log-sum-exp over consecutive nonempty segments given by ptr."""
    mx=np.maximum.reduceat(vals,ptr[:-1]); k=np.diff(ptr)
    return mx+np.log(np.add.reduceat(np.exp(vals-np.repeat(mx,k)),ptr[:-1]))

def fc(A,tol=1e-10,maxit=5000,delta=0.):
    """Fitness-Complexity in logarithms (no underflow). Returns log-scores.
    delta>0 adds a fixed fictitious row of ones with reciprocal fitness delta."""
    A=sp.csr_matrix(A).astype(float); A.sort_indices(); B=A.T.tocsr(); B.sort_indices()
    la,lb=np.log(A.data),np.log(B.data); m=A.shape[0]; lf=np.zeros(m); conv=False
    def Q(lf):
        s=_lse(lb-lf[B.indices],B.indptr)
        return -(np.logaddexp(s,np.log(delta)) if delta>0 else s)
    for t in range(1,maxit+1):
        new=_lse(la+Q(lf)[A.indices],A.indptr)
        if delta==0: new-=np.log(np.exp(new-new.max()).mean())+new.max()
        d=np.ptp(new-lf) if delta==0 else np.abs(new-lf).max()
        lf=new
        if d<tol: conv=True; break
    return lf,Q(lf),dict(it=t,converged=conv,log10spread=np.ptp(lf)/np.log(10))

def fc_reg(A,delta=.1,tol=1e-10,maxit=200000):
    """Non-homogeneous FC: x=delta+A(1/y), y=delta+A'(1/x); F=x, Q=1/y. Converges for every matrix."""
    A=sp.csr_matrix(A).astype(float); B=A.T.tocsr()
    x=np.ones(A.shape[0]); y=np.ones(A.shape[1])
    for t in range(1,maxit+1):
        y=delta+B@(1/x); z=delta+A@(1/y); d=np.abs(np.log(z/x)).max(); x=z
        if d<tol: break
    return x,1/(delta+B@(1/x)),dict(it=t,converged=d<tol)

def power_map(A,g,tol=1e-10,maxit=10000):
    A=sp.csr_matrix(A).astype(float)
    n1=lambda z:z/z.mean()
    f=lambda x:n1(A@(n1(A.T@(x**g))**g))
    x,t=_iterate(f,np.ones(A.shape[0]),tol,maxit); y=n1(A.T@x**g); return x,(1/y if g<0 else y),dict(it=t)   # for g<0 report 1/y, the complexity-like score

def nec_max(A,p=10.,tol=1e-10,maxit=10000):
    """Node-edge hypergraph centrality, 'max' maps: rows=nodes, columns=hyperedges."""
    A=sp.csr_matrix(A).astype(float); n1=lambda z:z/z.sum()
    e=lambda x:n1((A.T@((x/x.max())**p))**(1/p))
    f=lambda x:n1(A@e(x))
    x,t=_iterate(f,np.ones(A.shape[0])/A.shape[0],tol,maxit); return x,e(x),dict(it=t)

def ipfp(A,r,s,tol=1e-10,maxit=20000):
    X=np.asarray(A,float).copy()
    for t in range(1,maxit+1):
        X*=(r/X.sum(1))[:,None]; X*=s/X.sum(0)
        if np.abs(X.sum(1)-r).sum()<tol*r.sum(): return X,dict(it=t,converged=True)
    return X,dict(it=t,converged=False)

def support_test(A):
    """Max-flow test of |S|/m <= |N(S)|/n for all row sets S (uniform targets n, m).
    Returns 'full' (interior FC solution), 'partial', or 'none', plus a violating/tight row set."""
    A=sp.csr_matrix(A); m,n=A.shape; g=int(np.gcd(m,n)); R,C=n//g,m//g
    big=m*R; rows,cols=A.nonzero(); s,t=m+n,m+n+1
    i=np.r_[np.full(m,s),rows,np.arange(m,m+n)]; j=np.r_[np.arange(m),rows*0+m+cols,np.full(n,t)]
    w=np.r_[np.full(m,R),np.full(len(rows),big),np.full(n,C)].astype(np.int32)
    G=sp.csr_matrix((w,(i,j)),shape=(m+n+2,)*2); res=maximum_flow(G,s,t); F=res.flow
    resid=(G-F).tocsr(); resid.data[resid.data<0]=0; resid.eliminate_zeros()
    if res.flow_value<big:
        from scipy.sparse.csgraph import breadth_first_order
        reach=breadth_first_order(resid,s,return_predecessors=False); return 'none',reach[reach<m]
    core=resid[:m+n][:,:m+n]                       # residual graph on the two layers
    k,lab=connected_components(core,directed=True,connection='strong')
    if k==1: return 'full',np.array([],int)
    # a closed strongly connected class gives a tight set
    q=sp.coo_matrix(core); out=np.ones(k,bool); out[lab[q.row[lab[q.row]!=lab[q.col]]]]=False
    c=np.where(out)[0]; best=min((np.where(lab[:m]==z)[0] for z in c if (lab[:m]==z).any()),key=len); return 'partial',best
