"""Paired crossed bootstrap, support sensitivity and post-hoc threshold ceiling."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
O=D.parent/'v91'
if not O.exists():O=D.parent/'opening'
p=pd.read_csv(D/'scores.csv',float_precision='round_trip')
s=pd.read_csv(O/'support.csv')
a=pd.read_csv(O/'query.csv')
assert np.array_equal(p[['ds','seed','idx','ep','y']],a[['ds','seed','idx','ep','y']])
def f1(tp,tn,fp,fn):
 return 100*(tp/np.maximum(1,2*tp+fp+fn)+tn/np.maximum(1,2*tn+fp+fn))
rng=np.random.default_rng(91001)
rb=np.random.default_rng(92002)
out=[];boot=[];ceiling=[];byseed=[];comp=[]
for ds,q in p.groupby('ds'):
 seeds=q.seed.unique();ep=np.sort(q.ep.unique());n=q.idx.nunique()
 assert len(seeds)==len(ep)==30 and q.groupby('idx').y.nunique().max()==1
 assert (q.idx.to_numpy().reshape(30,n)==q.idx.to_numpy()[:n]).all()
 ref=q.iloc[:n];y=ref.y.values;g=ref.g.values
 def oracle():
    scores=[]
    for sign in (1,-1):
        z=sign*g
        for t in np.r_[np.unique(z),np.inf]:
            pred=z>=t
            tp=sum(y*pred);tn=sum((1-y)*~pred)
            scores.append((f1(tp,tn,n-y.sum()-tn,y.sum()-tp),sign,t,tp,tn))
    return max(scores)
 best=oracle()
 B=10000
 E=rng.multinomial(30,np.ones(30)/30,B)
 S=rb.multinomial(30,np.ones(30)/30,B)
 I=(ref.ep.values[:,None]==ep).astype(float)
 def counts(ind):return (np.asarray(ind,float).reshape(30,n)@I)
 def resamp(h):return E@h.T
 N=E@I.sum(0)
 scores={}
 tr=s[s.ds==ds].groupby('seed').y.sum().loc[seeds].to_numpy()
 for key in q.columns[6:]:
    d=(q[key].values>=0).reshape(30,n)
    tp,tn,fp,fn=[counts(x) for x in [d*y,(~d)*(1-y),d*(1-y),(~d)*y]]
    F=f1(*[x.sum(1) for x in (tp,tn,fp,fn)])
    C=100*(5*fp+fn).sum(1)/n
    if key=='W6':ceiling.append([ds,*best,F.mean(),sum(F>best[0]),F.mean()-best[0]])
    costs=resamp(5*fp+fn)*100/N[:,None]
    fs=f1(*map(resamp,(tp,tn,fp,fn)))
    scores[key]=[F.mean(),C.mean(),fs.mean(1),costs.mean(1),(fs*S).sum(1)/30,(costs*S).sum(1)/30]
    r=100*tp.sum(1)/sum(y);e=100*fp.sum(1)/(n-y.sum())
    agg=[ds,key,F.mean(),100*(tp+tn).sum()/len(q),r.mean(),e.mean(),C.mean(),*np.percentile(C,[25,50,75]),np.sort(C)[-3:].mean(),min(C),max(C),sum(r==0),pd.Series(tr).rank().corr(pd.Series(C).rank()) if np.ptp(C)>1e-9 else np.nan]
    out.append(agg)
    for seed,k,ff,cc,rr,ee in zip(seeds,tr,F,C,r,e):byseed.append([ds,seed,key,k,ff,cc,rr,ee])
    for label,h in [('0-2',tr<=2),('3-5',(tr>=3)&(tr<=5)),('6+',tr>=6)]:
        if sum(h):comp.append([ds,key,label,sum(h),F[h].mean(),C[h].mean(),r[h].mean()])
 for l,r in [('W65','Grip5'),('W6','GripXYZ'),('VP','GripXYZ'),('VP','W6'),('VP5','GripXYZ5'),('VP5','W65'),('GripXYZ','XYZ'),('GripXYZnet','XYZnet'),('W6','GripXYZnet'),('W6','Grip'),('VP','GripXYZnet'),('VP','VX'),('VP','VG'),('VP5','VG5'),('VP5','VX5'),('VP5','Grip5'),('VP','Grip')]:
    z=[x-y for x,y in zip(scores[l],scores[r])]
    boot.append([ds,l,r,z[0],z[1],*[v for a1 in z[2:] for v in np.percentile(a1,[2.5,97.5])]])
for name,data,head in [('metrics',out,'ds method F1 acc recall etr C q25 median q75 worst3 min max no_tp rho'),('intervals',boot,'ds left right dF dC ef0 ef1 ec0 ec1 bf0 bf1 bc0 bc1'),('ceiling',ceiling,'ds maxF sign threshold tp tn W6 above difference'),('banks',byseed,'ds seed method held F1 cost recall etr'),('composition',comp,'ds method group count F1 C recall')]:
    pd.DataFrame(data,columns=head.split()).to_csv(D/(name+'.csv'),index=False)
print(pd.DataFrame(ceiling))
print(pd.DataFrame(out).iloc[:,[0,1,2,4,6,8,10]].round(2).to_string(index=False))


