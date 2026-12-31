"""Additional scalar controls on fixed banks. Run python replay.py. No GPU."""
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
s,q=[pd.read_csv(D/(k+'.csv'),float_precision='round_trip') for k in ('support','query')]
methods=['Mid','ERM1','ERM5','Logit','Grip','W6','Means','Loose5','Grip5','W65']
def fit(x,y,t):
    n=len(x); n1=y.sum()
    if n1 in (0,n):
        return [np.full(len(t),int(n1>0)) for _ in range(6)],np.full(len(t),1 if n1 else -1.),[0,np.nan,np.nan,np.nan]
    sign=1 if x[y==1].mean()>=x[y==0].mean() else -1
    h=x*sign; v=t*sign
    mid=(max(h[y==0])+min(h[y==1]))/2
    m=np.unique(h)
    cuts=np.r_[-np.inf,(m[:-1]+m[1:])/2,np.inf]
    def choose(r):
        costs=[r*sum(h[y==0]>=u)+sum(h[y==1]<u) for u in cuts]
        return cuts[np.flatnonzero(costs==np.min(costs))[-1]]
    u1,u5=choose(1),choose(5)
    scale=max(x.std(),.001)
    X=np.column_stack((np.ones(n),(x-x.mean())/scale))
    w=np.zeros(2)
    for i in range(60):
        p=1/(1+np.exp(-np.clip(X@w,-50,50)))
        grad=X.T@(p-y)+[0,w[1]]
        if abs(grad).max()<1e-10:break
        w-=np.linalg.solve((X.T*(p*(1-p)))@X+np.diag([0,1]),grad)
    assert abs(grad).max()<1e-8
    logistic=w[0]+w[1]*(t-x.mean())/scale
    b=x.astype('f')
    z=(np.r_[b,t.astype('f')]-float(b.mean()))/max(float(b.std()),.001)
    K=np.exp(-.5*(z[:,None]-z[:n][None,:])**2).astype(float)
    diag=.24*np.bincount(y)[y]/n
    H=np.ones((n+1,n+1));H[:n,:n]=K[:n]+np.diag(diag);H[n,n]=0
    a=np.linalg.solve(H,np.r_[2*y-1,0])
    loose=cuts[np.argmin([5*sum(h[y==0]>=u)+sum(h[y==1]<u) for u in cuts])]
    return [v>=mid,v>=u1,v>=u5,logistic>=0,v>=(h[y==0].mean()+h[y==1].mean())/2,v>=loose],K[n:]@a[:-1]+a[-1],[sign,mid,u1,u5]
def stat(y,d):
    fp=sum((y==0)&(d==1));fn=sum((y==1)&(d==0))
    tp=sum(y)-fn;tn=len(y)-sum(y)-fp
    return [fp,fn,100*(1-(fp+fn)/len(y)),100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)),100*(fp+fn)/len(y),100*(2*fp+fn)/len(y),100*(5*fp+fn)/len(y)]
def tune(T,Q,key):
    x=T[key].values; y=T.y.values
    if len(set(y))==1:return Q[key].values>=0
    z=np.unique(x)
    t=np.unique(np.r_[0.,np.nextafter(z[0],-np.inf),.5*(z[1:]+z[:-1]),np.nextafter(z[-1],np.inf)])
    loss=np.where(x[None,:]>=t[:,None],5*(1-y),y).sum(axis=1)
    return Q[key].values>=t[np.lexsort((-t,abs(t),loss))[0]]
bank=[];folds=[];pred=[]
for (ds,seed),T in s.groupby(['ds','seed']):
    Q=q[(q.ds==ds)&(q.seed==seed)].copy()
    assert len(T)==T.idx.nunique()==16 and len(Q)==Q.idx.nunique()==(298 if ds=='d30' else 300)
    assert set(T.ep).isdisjoint(Q.ep) and set(T.idx).isdisjoint(Q.idx)
    preds,rbf,pars=fit(T.g.values,T.y.values,Q.g.values)
    assert np.array_equal(rbf>=0,Q.Grip.values>=0)
    bank.append([ds,seed,T.y.sum(),*pars,max(abs(rbf-Q.Grip.values))])
    P=Q[['ds','seed','idx','ep','y']].copy()
    for key,d in zip(methods,[*preds[:4],rbf>=0,Q.W6.values>=0,*preds[4:],tune(T,Q,'Grip'),tune(T,Q,'W6')]):
        P[key]=d.astype(int)
        folds.append([ds,seed,key,*stat(Q.y.values,d)])
    pred.append(P)
pd.DataFrame(bank,columns='ds seed npos sign mid erm1 erm5 maxGripError'.split()).to_csv(D/'fits.csv',index=False)
p=pd.concat(pred,ignore_index=True)
p.to_csv(D/'pred.csv',index=False)
a=pd.DataFrame(folds,columns='ds seed rule fp fn acc f1 c1 c2 c5'.split())
a.to_csv(D/'banks.csv',index=False)
summary=[];rng=np.random.default_rng(91001)
for ds,Q in p.groupby('ds'):
    assert Q.seed.nunique()==30 and Q.ep.nunique()==30
    assert Q.groupby('idx').y.nunique().max()==1 and Q.groupby('idx').size().eq(30).all()
    y=Q.y.values
    draws=rng.multinomial(30,np.ones(30)/30,size=10000)
    def losses(m):
        return pd.DataFrame({'ep':Q.ep,'cost':(Q[m]!=Q.y)*(5-4*Q.y)}).groupby('ep').cost.sum().values
    size=Q.groupby('ep').size().values
    for key in methods:
        B=a[(a.ds==ds)&(a.rule==key)]
        fp,fn=B.fp.sum(),B.fn.sum()
        diff=100*(draws@(losses('W6')-losses(key)))/(draws@size)
        A=a[(a.ds==ds)&(a.rule=='W6')]
        x=fp-A.fp.sum();z=A.fn.sum()-fn
        if x==0 and z==0:rule='tie'
        elif x>=0 and z<=0:rule='V'
        elif x<=0 and z>=0:rule='G'
        else:rule=('>' if x>0 else '<')+('%.5f'%(z/x))
        summary.append([ds,key,fp,fn,fp/sum(y==0),fn/sum(y),*B[['acc','f1','c1','c2','c5']].mean().values,A.c5.mean()-B.c5.mean(),*np.quantile(diff,[.025,.975]),rule])
o=pd.DataFrame(summary,columns='ds rule fp fn etr urr acc f1 c1 c2 c5 delta lo hi switch'.split())
assert np.allclose(o[o.rule=='Grip'].c5,[56.53,212.99,2.67],atol=.005)
assert np.allclose(o[o.rule=='W6'].c5,[41.70,24.12,6.86],atol=.005)
o.to_csv(D/'summary.csv',index=False)
print(o.round(3).to_string(index=False))

assert np.allclose(o[o.rule=='Grip5'].c5,[38.60,29.80,2.67],atol=.005)
assert np.allclose(o[o.rule=='W65'].c5,[37.02,23.68,8.31],atol=.005)
for ds,qb in p.groupby('ds'):
    print(ds,'zero-approval banks',int((qb.groupby('seed').ERM5.sum()==0).sum()))

# Paired checks and analytic amplitude identity on synthetic positive weights
assert len(bank)==90
assert max(row[-1] for row in bank)<1e-5
assert p.groupby(['ds','seed']).size().shape[0]==90
assert p.query("ds=='r30'").ERM5.sum()==0
for k in ['ERM1','ERM5','Logit','Means']:
    assert (p.loc[p.ds=='u',k]==p.loc[p.ds=='u','Grip']).all()
rnd=np.random.default_rng(912)
tokens=rnd.normal(size=(1000,2,16,12));w=rnd.uniform(.2,1,(1000,2,16))
def logratio(x):
    v=w.copy();v[:,0]+=x
    den=v.mean(axis=2)
    a=(v[:,:,:,None]*tokens).mean(axis=2)
    b=a*(w.mean(axis=2)/den)[:,:,None]
    def lr(h):
        h=h/np.linalg.norm(h.reshape(len(h),-1),axis=1)[:,None,None]
        n=np.linalg.norm(h,axis=2)
        return np.log(n[:,0]/n[:,1])
    return lr(a)-lr(b)
err=np.max(abs((logratio(.300001)-logratio(.299999))/2e-6-1/(w[:,0].mean(1)+.3)))
print('synthetic derivative max error',err)
assert err<1e-7
