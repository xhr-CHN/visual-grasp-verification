"""Run in place. Uses adjoining opening records and compact Gram matrices."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
D=Path(__file__).resolve().parent
O=D.parent/'v91'
if not O.exists():O=D.parent/'opening'
s,q=[pd.read_csv(O/(tag+'.csv'),float_precision='round_trip') for tag in ['support','query']]
Z=np.load(D/'grid.npz')
xyz=pd.read_csv(D/'positions.csv',float_precision='round_trip')
def pred(K,y):
 n=len(y)
 if len(set(y))<2:return np.full(len(K)-n,2*y[0]-1.)
 H=np.ones((n+1,n+1))
 H[:n,:n]=K[:n]+np.diag(.24*np.bincount(y)[y]/n);H[n,n]=0
 a=np.linalg.solve(H,np.r_[2*y-1,0])
 return K[n:]@a[:-1]+a[-1]
def threshold(x,y):
 if len(set(y))<2:return 0.
 z=np.unique(x)
 t=np.unique(np.r_[0.,np.nextafter(z[0],-np.inf),.5*(z[1:]+z[:-1]),np.nextafter(z[-1],np.inf)])
 loss=np.where(x[None,:]>=t[:,None],5*(1-y),y).sum(axis=1)
 return t[np.lexsort((-t,abs(t),loss))[0]]
def solve(keep,hold):
 ix=np.r_[keep,hold];n=len(keep)
 raw=U[np.ix_(ix,keep)].astype(float)
 v=raw.mean(1);mu=v[:n].mean()
 nr=np.sqrt(np.maximum(diag[ix].astype(float)-2*v+mu,1e-6))
 c=(raw-v[:,None]-v[:n]+mu)/(nr[:,None]*nr[:n])
 V=.65*c+.35*np.exp(-1.5*(1-c.clip(-1,1)))
 V[:n]=.5*(V[:n]+V[:n].T)
 x=X[ix].copy()
 x=(x-x[:n].mean(0))/x[:n].std(0).clip(.001)
 dif=(x[:,None,:]-x[None,:n,:])**2
 G=np.exp(-.5*dif[:,:,0]);L=np.exp(-.5*dif[:,:,1:].sum(-1));P=G*L
 return np.column_stack([pred(k,y[keep]) for k in (V,G,L,P,.8*V+.2*G,.8*V+.2*L,.8*V+.2*P)])
names='W6 Grip XYZ GripXYZ VG VX VP'.split()
output=[];cuts=[];err=[]
for ds,a in s.groupby('ds'):
 pos=xyz[xyz.ds==ds].set_index('idx').sort_index()
 pool=sorted(a.idx.unique())
 for seed,t in a.groupby('seed'):
    b=q[(q.ds==ds)&(q.seed==seed)]
    assert len(t)==16 and set(t.ep).isdisjoint(b.ep) and set(t.idx).isdisjoint(b.idx)
    ids=np.r_[t.idx,b.idx]
    r=pos.index.get_indexer(ids); assert min(r)>=0
    U=Z[ds][np.ix_(r,[pool.index(i) for i in t.idx])]
    diag=Z[ds+'diag'][r]
    X=np.column_stack([np.r_[t.g,b.g],pos.loc[ids,['x','ypos','z']].values]).astype('f')
    y=t.y.to_numpy(int);ii=np.arange(16)
    oof=np.zeros((16,len(names)))
    for ep in t.ep.unique():
        hold=ii[t.ep.values==ep];keep=np.setdiff1d(ii,hold)
        assert len(keep)
        oof[hold]=solve(keep,hold)
    test=solve(ii,np.arange(16,len(ids)))
    for part,mx in [(t,oof),(b,test)]:
        err.append(np.abs(mx[:,:2]-part[['W6','Grip']].values).max())
        assert ((mx[:,:2]>=0)==(part[['W6','Grip']].values>=0)).all(),(ds,seed,max(err))
    Q=b[['ds','seed','idx','ep','y','g']].copy()
    for j,key in enumerate(names):
        cut=threshold(oof[:,j],y)
        Q[key]=test[:,j];Q[key+'5']=test[:,j]-cut
        cuts.append([ds,seed,key,cut])
    # Reference MLP recipe. No target labels or restarts.
    xf=X.astype(float);xf=((xf-xf[:16].mean(0))/xf[:16].std(0).clip(1e-6)).clip(-8,8)
    for j,key in [(0,'GripXYZnet'),(1,'XYZnet')]:
        if len(set(y))==1:Q[key]=2*y[0]-1
        else:
            model=MLPClassifier(hidden_layer_sizes=(16,),activation='tanh',alpha=.1,solver='lbfgs',random_state=int(seed),max_iter=1500)
            model.fit(xf[:16,j:],y,sample_weight=compute_sample_weight('balanced',y))
            Q[key]=2*model.predict_proba(xf[16:,j:])[:,1]-1
    output.append(Q)
 print(ds,max(err),flush=True)
p=pd.concat(output,ignore_index=True)
assert np.isfinite(p[names].values).all() and len(p)==26940
p.to_csv(D/'scores.csv',index=False)
pd.DataFrame(cuts,columns=['ds','seed','method','cut']).to_csv(D/'cuts.csv',index=False)

