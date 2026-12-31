"""Crossed uncertainty, episode swaps, multiplicity and wrist interaction diagnostics."""
import os
for k in ['OPENBLAS_NUM_THREADS','OPENBLAS_DEFAULT_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
P=pd.read_csv(D/'decisions.csv')
W=pd.read_csv(D/'wrists.csv')
assert W.idx.nunique()==len(W)==300 and W.groupby(['ep','side']).size().eq(5).all()
E_rng=np.random.default_rng(91001);S_rng=np.random.default_rng(92002);sw=np.random.default_rng(93003)
B=10000;M=49999
pairs=[('VP',k) for k in ['G','P','A8','N','Pnet','V','VX','VG']]+[('VA8','A8'),('VP5','P5'),('VP5','V5'),('V5','G5')]
arm=[('VP',k) for k in ('P','V','A8')]
def measures(n,h,tp,fp):
    f=100*(tp/np.maximum(1,h+tp+fp)+(n-h-fp)/np.maximum(1,2*n-h-tp-fp))
    return f,100*(h-tp+5*fp)/n
def exact_cost(a,b):
    # Integer cost contrast per episode, summed over banks. Every sign vector is equiprobable.
    delta=(5*(a[3]-b[3])-(a[2]-b[2])).sum(0).astype(int)
    ways=np.array([1],dtype=np.int64)
    for w in abs(delta):
        ways=np.pad(ways,(2*w,0))+np.pad(ways,(0,2*w))
    assert ways.sum()==2**len(delta)
    return ways[abs(np.arange(len(ways))-len(ways)//2)>=abs(delta.sum())].sum()/ways.sum()
def CI(v):return np.quantile(v,[.025,.975])
records=[];tests=[];interaction=[];gain=[]
for ds,d in P.groupby('ds'):
    E=E_rng.multinomial(30,np.full(30,1/30),B)
    S=S_rng.multinomial(30,np.full(30,1/30),B)
    swaps=sw.integers(0,2,(M,30)).astype(float)
    subset={'both':d}
    if ds=='r30':
        z=d.merge(W,on=['ep','idx'],how='left',validate='many_to_one')
        assert z.side.notna().all()
        subset.update({k:z[z.side==k] for k in ['left','right']})
    wd={}
    for side,q in subset.items():
        q=q.sort_values(['seed','idx'])
        n=q.idx.nunique();ref=q.iloc[:n]
        assert q.seed.nunique()==30 and (q.idx.values.reshape(30,n)==ref.idx.values).all()
        assert (q.y.values.reshape(30,n)==ref.y.values).all() and (q.ep.values.reshape(30,n)==ref.ep.values).all()
        I=(ref.ep.values[:,None]==np.sort(d.ep.unique())).astype(float)
        y=ref.y.values;h=y.sum();assert 0<h<n and I.shape[1]==30
        N=(E@I.sum(0))[:,None];H=(E@(y@I))[:,None]
        data={}
        for k in q.columns:
            if k in ['ds','idx','y','ep','seed','side']:continue
            hit=q[k].values.reshape(30,n)
            tp=(hit*y)@I;fp=(hit*(1-y))@I
            point=np.array(measures(n,h,tp.sum(1),fp.sum(1))).mean(1)
            records.append([ds,side,k,n,h,*point,100*tp.sum()/h/30,100*fp.sum()/(n-h)/30])
            fs,cs=measures(N,H,E@tp.T,E@fp.T)
            data[k]=(point,np.array([(z*S).sum(1)/30 for z in [fs,cs]]),tp,fp)
        if side=='both':
            for i,metric in enumerate(['F1','C']):
                a0,a1=[data['VP'][j][i]-data['P'][j][i]-data['VA8'][j][i]+data['A8'][j][i] for j in (0,1)]
                gain.append([ds,metric,a0,*CI(a1)])
        for l,r in (pairs if side=='both' else arm):
            a,b=data[l],data[r]
            obs=a[0]-b[0];boot=a[1]-b[1]
            if side!='both':wd[side,l,r]=obs,boot
            # Swap the full paired prediction vectors for one episode across all support banks.
            diff_t=swaps@(b[2]-a[2]).T;diff_f=swaps@(b[3]-a[3]).T
            fa,ca=measures(n,h,a[2].sum(1)+diff_t,a[3].sum(1)+diff_f)
            fb,cb=measures(n,h,b[2].sum(1)-diff_t,b[3].sum(1)-diff_f)
            for j,diff in enumerate([fa-fb,ca-cb]):
                p=(1+(abs(diff.mean(1))>=abs(obs[j])-1e-10).sum())/(M+1)
                if j==1:
                    exact=exact_cost(a,b)
                    assert abs(p-exact)<.012
                    p=exact
                tests.append([ds,side,l,r,['F1','C'][j],obs[j],*CI(boot[j]),p])
    if ds=='r30':
        for l,r in arm:
            point=wd['left',l,r][0]-wd['right',l,r][0]
            vals=wd['left',l,r][1]-wd['right',l,r][1]
            for j in [0,1]:interaction.append([l,r,['F1','C'][j],point[j],*CI(vals[j])])
    print(ds,flush=True)
t=pd.DataFrame(tests,columns='ds side lhs rhs measure diff low high p'.split())
assert len(t)==84
ix=t.p.argsort().values
t.loc[ix,'holm']=np.maximum.accumulate(t.p.values[ix]*np.arange(len(t),0,-1)).clip(0,1)
t['reject']=t.holm<=.05
assert t.sort_values('p').holm.is_monotonic_increasing
t.to_csv(D/'tests.csv',index=False)
pd.DataFrame(records,columns='ds side method n held F1 cost recall etr'.split()).to_csv(D/'wrists_metrics.csv',index=False)
pd.DataFrame(interaction,columns='lhs rhs measure diff low high'.split()).to_csv(D/'interaction.csv',index=False)
print(t.groupby(['ds','side','measure']).reject.sum())
print(t.query("ds=='r30'").round(5).to_string(index=False))

pd.DataFrame(gain,columns='ds measure difference low high'.split()).to_csv(D/'kernel_interaction.csv',index=False)
