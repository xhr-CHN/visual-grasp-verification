"""Refit from compact matrices. Writes only in this script's directory."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
O=D.parent/('v91' if (D.parent/'v91').exists() else 'opening')
R=D.parent/('v92' if (D.parent/'v92').exists() else 'state')
read=lambda x:pd.read_csv(x,float_precision='round_trip')
s,q=read(O/'support.csv'),read(O/'query.csv')
z=np.load(R/'grid.npz');pos=read(R/'positions.csv');orig=read(R/'scores.csv')
assert np.array_equal(q[['ds','seed','idx','ep','y']],orig[['ds','seed','idx','ep','y']])
def fit(K,y):
    n=len(y);ct=np.bincount(y,minlength=2)
    if not ct.min():return np.full(len(K)-n,2*y[0]-1.)
    H=np.ones((n+1,n+1));H[n,n]=0
    H[:n,:n]=K[:n]+np.diag(.24*ct[y]/n)
    a=np.linalg.solve(H,np.r_[2*y-1,0])
    return K[n:]@a[:-1]+a[-1]
def state_kernels(x):
    x=(x-x[:16].mean(0))/x[:16].std(0).clip(.001)
    dist=(x[:,None,:]-x[None,:16,:])**2
    for h in [.5,1.,2.]:
        G=np.exp(-.5*dist[:,:,0]/h**2);X=np.exp(-.5*dist[:,:,1:].sum(-1)/h**2)
        yield h,'P',G*X
        yield h,'N',G*np.exp(-.5*dist[:,:,1:].mean(-1)/h**2)
        for j in [2,5,8]:yield h,'A'+str(j),G*(j/10)+X*(1-j/10)
def kernels(k,h):
    n=len(k);ii=np.r_[k,h]
    u=raw[np.ix_(ii,k)].astype(float)
    a=u.mean(1);c=a[:n].mean()
    r=np.sqrt((diag[ii].astype(float)-2*a+c).clip(1e-6))
    dot=(u-a[:,None]-a[:n]+c)/(r[:,None]*r[:n])
    V=.65*dot+.35*np.exp(1.5*(dot.clip(-1,1)-1));V[:n]=(V[:n]+V[:n].T)/2
    x=state[ii]
    x=(x-x[:n].mean(0))/x[:n].std(0).clip(.001)
    d=(x[:,None,:]-x[None,:n,:])**2
    G=np.exp(-.5*d[:,:,0]);X=np.exp(-.5*d[:,:,1:].sum(-1))
    P=G*X;A=.8*G+.2*X
    return dict(G=G,P=P,A8=A,V=V,VP=.8*V+.2*P,VA8=.8*V+.2*A)
def threshold(x,y,floor,scalar):
    if len(set(y))==1:return 0.
    v=np.unique(x)
    ends=[-np.inf,np.inf] if scalar else [np.nextafter(v[0],-np.inf),np.nextafter(v[-1],np.inf),0.]
    ts=np.unique(np.r_[ends,(v[:-1]+v[1:])/2])
    hit=x[:,None]>=ts[None,:]
    loss=np.where(hit,5*(1-y[:,None]),y[:,None]).sum(0)
    ok=(hit[y==1].sum(0)*100>=floor*y.sum())
    idx=np.flatnonzero(ok)
    j=np.lexsort((-ts[idx],loss[idx])) if scalar else np.lexsort((-ts[idx],abs(ts[idx]),loss[idx]))
    return ts[idx[j[0]]]
def metrics(y,hit):
    tp=sum(y*hit);tn=sum((1-y)*~hit);fp=len(y)-sum(y)-tn;fn=sum(y)-tp
    return [100*(tp/(tp+sum(y==1)+fp)+tn/(tn+sum(y==0)+fn)),100*tp/sum(y),100*fp/sum(y==0),100*(5*fp+fn)/len(y),100*hit.mean()]
base=[];grids=[];oper=[];banks=[];folds=[];maxerr=0
for ds,T in s.groupby('ds'):
    coord=pos[pos.ds==ds].set_index('idx').sort_index()
    pool=sorted(T.idx.unique())
    for seed,t in T.groupby('seed'):
        b=q[(q.ds==ds)&(q.seed==seed)];ii=np.arange(16)
        assert len(t)==16 and set(t.ep).isdisjoint(b.ep) and set(t.idx).isdisjoint(b.idx)
        ids=np.r_[t.idx,b.idx];ix=coord.index.get_indexer(ids)
        assert min(ix)>=0
        raw=z[ds][np.ix_(ix,[pool.index(i) for i in t.idx])]
        diag=z[ds+'diag'][ix]
        state=np.column_stack([np.r_[t.g,b.g],coord.loc[ids,['x','ypos','z']].values]).astype('f')
        y=t.y.values;Y=b.y.values
        allK=kernels(ii,np.arange(16,len(ids)));V=allK['V']
        scores={k:fit(M,y) for k,M in allK.items()}
        pred={k:v>=0 for k,v in scores.items()}
        for bw,rule,K in state_kernels(state):
            for w in [0,.2,.5,.8]:
                fitted=fit(K if w==0 else w*V+(1-w)*K,y)
                hit=fitted>=0
                grids.append([ds,seed,rule,bw,w,*metrics(Y,hit)])
                if bw==1 and w in (0,.8):
                    nm=('V' if w else '')+rule
                    if nm in pred:assert np.array_equal(pred[nm],hit)
                    pred[nm]=hit
        grids.append([ds,seed,'V',1.,1.,*metrics(Y,pred['V'])])
        old=orig.loc[b.index]
        for k,col in [('V','W6'),('P','GripXYZ'),('G','Grip'),('VP','VP')]:
            assert np.array_equal(pred[k],old[col].values>=0)
            maxerr=max(maxerr,max(abs(scores[k]-old[col].values)))
        for k,col in [('VX','VX'),('VG','VG'),('Pnet','GripXYZnet')]:pred[k]=old[col].values>=0
        oof={k:np.full(16,np.nan) for k in allK}
        for ep in t.ep.unique():
            hold=ii[t.ep.values==ep];keep=np.setdiff1d(ii,hold)
            for k,K in kernels(keep,hold).items():oof[k][hold]=fit(K,y[keep])
        sign=-1 if y.sum() and t.g.values[y==1].mean()<t.g.values[y==0].mean() else 1
        oof['T']=sign*t.g.values if y.sum() else -np.ones(16)
        scores['T']=sign*b.g.values if y.sum() else -np.ones(len(b))
        for key,x in oof.items():
            assert np.isfinite(x).all()
            last=np.inf
            for target in [0,50,70,90]:
                cut=threshold(x,y,target,key=='T')
                assert cut<=last
                last=cut
                held=100*(x[y==1]>=cut).mean() if y.sum() else np.nan
                assert not y.sum() or held+1e-10>=target
                hit=scores[key]>=cut
                if target==0:pred[key+'5']=hit
                vals=metrics(Y,hit)
                oper.append([ds,seed,key,target,cut,y.sum(),held,*vals,int(vals[1]+1e-9>=target),int(hit.sum()==0)])
        for k,col in [('V5','W65'),('P5','GripXYZ5'),('G5','Grip5'),('VP5','VP5')]:
            assert np.array_equal(pred[k],old[col].values>=0)
        folds.append(pd.concat([b[['ds','seed','idx','ep','y']].reset_index(drop=True),pd.DataFrame(pred).astype(int)],axis=1))
    print(ds,maxerr,flush=True)
assert maxerr<1e-5
pd.concat(folds,ignore_index=True).to_csv(D/'decisions.csv',index=False)
cols=['F1','recall','etr','cost','approval']
for nm,tab,params,tail in [('grid',grids,['rule','bw','w'],cols),('floor',oper,['method','target'],['threshold','n_pos','inner']+cols+['achieved','no_release'])]:
    f=pd.DataFrame(tab,columns=['ds','seed']+params+tail)
    f.to_csv(D/(nm+'_banks.csv'),index=False)
    g=f.groupby(['ds']+params)
    assert g.size().eq(30).all()
    r=g[cols].mean()
    if nm=='floor':
        r['assessable']=g.inner.count()
        r['query_met']=g.achieved.sum();r['no_release']=g.no_release.sum()
        r['query_met_assessable']=f[f.n_pos>0].groupby(['ds']+params).achieved.sum()
    r.to_csv(D/(nm+'.csv'))
