"""Shared-noise paired comparison. The 50 replicates are not independent scenes."""
import numpy as np,pandas as pd
from pathlib import Path
from sim_math import fit_rbf_krr,add_sensor_noise
D=Path(__file__).resolve().parent
df=pd.read_csv(D.parent/'motor_telemetry/panda_motor_telemetry_72.csv')
def f(y,d):
 tp=((y==1)&d).sum(-1);tn=((y==0)&~d).sum(-1)
 return (100*(tp/np.maximum(1,len(y)-tn+tp)+tn/np.maximum(1,len(y)-tp+tn))).mean(-1)
res=[];record=[]
for bench,G in df.groupby('benchmark'):
 cols=['opening_mm','vel_mm_s','grip_force','track_err_mm']
 x=G[cols].values;y=G.truth.values
 seeds=G.seed.values;ids=np.unique(seeds);n=len(ids)
 assert n==12
 rng=np.random.default_rng(100072)
 A=np.stack([add_sensor_noise(x,cols,rng) for i in range(50)])
 for noise in ['independent','coupled']:
    X=A.copy()
    if noise=='coupled':X[:,:,3]=x[:,3]-(X[:,:,0]-x[:,0])
    hit={}
    for m,k in [('opening',1),('motor',4)]:
        scores=np.zeros((50,len(G)))
        for i in range(50):
            for seed in ids:
                test=seeds==seed
                scores[i,test]=fit_rbf_krr(X[i,~test,:k],y[~test],X[i,test,:k])
        hit[m]=scores>=0
    hit['vision']=np.tile(G.w6_score.values>=0,(50,1))
    np.savez_compressed(D/(bench+'_'+noise+'.npz'),**hit,seeds=seeds,y=y)
    mask=((np.arange(2**n)[:,None]>>np.searchsorted(ids,seeds))&1).astype(bool)
    for a,b in [('motor','opening'),('vision','motor')]:
        l,r=hit[a],hit[b]
        d=f(y,l)-f(y,r)
        null=[]
        for sl in np.array_split(mask,32):
            null.extend(f(y,np.where(sl[:,None,:],r,l))-f(y,np.where(sl[:,None,:],l,r)))
        prob=np.mean(abs(np.array(null))>=abs(d)-1e-9)
        res.append([bench,noise,a,b,f(y,l),f(y,r),d,prob])
r=pd.DataFrame(res,columns='bench noise A B F1a F1b diff p'.split())
ix=r.p.argsort().values;r.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(r.p.values[ix]*np.arange(len(r),0,-1)))
print(r.round(4).to_string(index=False))
r.to_csv(D/'sim_pairs.csv',index=False)
