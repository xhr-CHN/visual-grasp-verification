"""Stratified paired bootstrap and block swaps. No images or accelerator required."""
import os
for key in ['OPENBLAS_NUM_THREADS','OPENBLAS_DEFAULT_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
z=np.load(D/'labels.npz');y=z['y'];ep=z['ep'];ds=z['ds']
ids=np.unique(ep)
assert len(ids)==150 and len(y)==2000
I=(ep[:,None]==ids).astype(float)
rng=np.random.default_rng(100031)
B=10000;M=19999
A=np.zeros((B,len(ids)))
for j in (0,1):
 mask=np.isin(ids,ep[ds==j])
 A[:,mask]=rng.multinomial(mask.sum(),np.full(mask.sum(),1./mask.sum()),B)
S=rng.integers(0,2,(M,len(ids))).astype(float)
F=np.vstack((np.ones(len(ids)),A))
H=(F@(y@I))[:,None];N=(F@I.sum(0))[:,None]
def f(tp,fp,h,n):
 tn=n-h-fp
 return 100*(tp/(tp+fp+h)+tn/(tn+n-tp))
def scores(x):
 x=x.reshape(-1,len(y))
 return (x*y)@I,(x*(1-y))@I
def diff(x,a,kind):
 if kind=='flip':
    v=(x.astype(float)-a).mean(0)@I
    eff=100*(F@v)/N[:,0];null=100*(v.sum()-2*(S@v))/len(y)
 else:
    t,l=scores(x);u,k=scores(a)
    eff=(f(F@t.T,F@l.T,H,N)-f(F@u.T,F@k.T,H,N)).mean(1)
    dt=S@(u-t).T;dl=S@(k-l).T
    null=(f(t.sum(1)+dt,l.sum(1)+dl,H[0],N[0])-f(u.sum(1)-dt,k.sum(1)-dl,H[0],N[0])).mean(1)
 return [eff[0],*np.percentile(eff[1:],[2.5,97.5]),(1+sum(abs(null)>=abs(eff[0])-1e-10))/(M+1)]
rows=[];stats=[]
old=pd.read_csv(D.parent/'generality/learnable_attn_bm.csv')
sp=pd.read_csv(D.parent/'generality/spatial_generality.csv')
for r in sp.itertuples():
 bb=r.backbone;b=r.budget
 mat=np.load(D/f'{bb}_space_{b}.npz')['pred']
 assert mat.shape==(9,3,2000)
 gain=diff(mat[3::2],np.tile(mat[0],(3,1,1)),'F')
 assert abs(gain[0]-r.sketch_gain_over_J1)<.011
 rows.append([bb,b,'sketch','F',*gain])
 for head in ['mlp_cell','cross_attn']:
    d={k:np.load(D/f'{bb}_{head}_{b}_{k}.npz') for k in ('additive','bm','paired')}
    for k,v in d.items():
        tp,fp=scores(v['score']>=0)
        point=f(tp.sum(1),fp.sum(1),y.sum(),len(y)).mean()
        stats.append([bb,b,head,k,point,100*v['flip'].mean(),100*v['local'].mean()])
        if k!='paired':
            row=old[(old.backbone==bb)&(old.budget==b)&(old.arch==head)&(old['mode']==k)].iloc[0]
            assert np.allclose(stats[-1][4:],row[['macro_f1','flip_full_pct','flip_local_pct']].to_numpy(float),atol=.0051)
    for k in ('bm','paired'):
        for measure in ['F','flip']:
            x,a=d[k],d['additive']
            out=diff(x['score']>=0,a['score']>=0,'F') if measure=='F' else diff(x['flip'],a['flip'],'flip')
            rows.append([bb,b,head+'_'+k,measure,*out])
t=pd.DataFrame(rows,columns='backbone budget pair metric diff low high p'.split())
for flag in [True,False]:
 idx=t[t.pair.str.endswith('_bm')==flag].sort_values('p').index
 t.loc[idx,'holm']=np.minimum(1,np.maximum.accumulate(t.loc[idx,'p'].values*np.arange(len(idx),0,-1)))
t.to_csv(D/'paired.csv',index=False)
s=pd.DataFrame(stats,columns='backbone budget head mode F1 flip local'.split())
s.to_csv(D/'tradeoff.csv',index=False)
print(t.groupby(['pair','metric']).agg(n=('p','size'),adjusted=('holm',lambda v:sum(v<.05)),positive=('diff',lambda v:sum(v>0)),mean=('diff','mean'),minimum=('diff','min'),maximum=('diff','max')))
print(t[t.pair=='sketch'].round(4).to_string(index=False))


