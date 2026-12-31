"""python replay.py; Python 3.10+, numpy, pandas. Uses compact score/radius inputs."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
m=pd.read_csv(D/'mech.csv')
b=m.query('batch==2')
a=m.query('batch==1 and y==0')
f=b.query('attempt==1')
p=pd.read_csv(D/'panda.csv').rename(columns={'truth':'y'})
assert len(a)==19 and len(b)==43 and len(f)==32
assert (f.y==(f.placement=='center')).all()
assert len(p)==192 and p.groupby(['seed','case']).mount.nunique().eq(4).all()
assert p.groupby(['seed','case']).y.nunique().eq(1).all()
assert (abs(p.W6-p.W6_sealed)<.0001).all() and ((p.W6>=0)==(p.W6_sealed>=0)).all()
rows=[]
def audit(domain,fold,ref,anchor,q,score='W6'):
    assert ref.y.sum()==anchor.y.sum()==0
    mu=ref[score].mean()
    assert mu<0
    ratio=ref.radius.mean()/anchor.radius.mean()
    for method,c in [('raw',None),('shift',1),('mean',0),('fixed50',.5),('fixed55',.55),('fixed60',.6),('fixed65',.65),('fixed70',.7),('radius',ratio)]:
        cut=0 if c is None else anchor[score].mean()-c*mu
        for i,t in q.iterrows():
            rows.append((domain,fold,i,method,c,cut,t[score],t.y,int(t[score]>=cut)))
for obj,g in b.groupby('object'):
    h=f.query('object!=@obj and y==0')
    assert len(h)==14
    audit('first',obj,a,h,g[g.attempt==1])
    audit('all43',obj,a,h,g)
    audit('mdfirst',obj,a,h,g[g.attempt==1],'W6MD')
    z=h.groupby('object')[['W6','radius','y']].mean()
    for k in range(1,8):
        for ids in combinations(z.index,k):
            audit('k'+str(k),obj+'|'+'+'.join(ids),a,z.loc[list(ids)],g[g.attempt==1])
for mount in ['rotate','shift','both']:
    for seed,q in p[p.mount==mount].groupby('seed'):
        h=p.query('seed!=@seed and y==0')
        audit(mount,seed,h[h.mount=='base'],h[h.mount==mount],q)
r=pd.DataFrame(rows,columns='domain fold index method c threshold score y pred'.split())
r.to_csv(D/'predictions.csv',index=False)
def metrics(y,d):
    tp=sum((y==1)&(d==1));tn=sum((y==0)&(d==0))
    fp=sum((y==0)&(d==1));fn=sum((y==1)&(d==0))
    return [len(y),tp,fn,tn,fp,100*(tp+tn)/len(y),100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)),100*(5*fp+fn)/len(y)]
out=[]
for (domain,key),g in r.groupby(['domain','method'],sort=False):
    out.append([domain,key,*metrics(g.y,g.pred)])
out=pd.DataFrame(out,columns='domain rule n tp fn tn fp accuracy f1 cost5'.split())
out.to_csv(D/'results.csv',index=False)
print(out.query('domain in ["first","rotate","shift","both","mdfirst","all43"] and rule in ["raw","shift","fixed50","fixed60","radius"]').round(3).to_string(index=False))
v=pd.read_csv(D.parent/'reference/prop4_radius_scaled_enum.csv')
for t in v.itertuples():
    key='radius' if t.rule=='tau_rad' else 'shift'
    s=out[(out.rule==key)&(out.domain=='k'+str(t.k_objects))].iloc[0]
    assert np.allclose([s.f1,s.cost5],[t.f1_pooled,t.cost5])
# Paired descriptive counts: differences grouped by object/seed; diagnostic only.
pairs=[]
for domain in ['first','rotate','shift','both']:
    h=r[r.domain==domain].copy()
    h['loss']=np.where(h.y==h.pred,0,np.where(h.y==0,5,1))
    mat=h.pivot_table(index='fold',columns='method',values='loss',aggfunc='sum')
    for ref in ['shift','fixed50','fixed60']:
        delta=mat.radius-mat[ref]
        pairs.append([domain,ref,sum(delta<0),sum(delta==0),sum(delta>0)])
pd.DataFrame(pairs,columns=['domain','vs','lower','equal','higher']).to_csv(D/'group_cost.csv',index=False)
print(pairs[:3])
for rho in [.05,.15]:
    print(rho,(.875-rho)/(rho+1/3))

# Offline separability and feasible common scale (query labels only for diagnostics).
diag=[]
for domain in ['first','rotate','shift','both']:
    h=r[r.domain==domain]
    anchor=h[h.method=='mean'].threshold.to_numpy()
    step=h[h.method=='shift'].threshold.to_numpy()-anchor
    assert (step>0).all()
    g=h[h.method=='raw']
    y=g.y.to_numpy()
    s=g.score.to_numpy()
    z=(s-anchor)/step
    auc=lambda x: ((x[y==1,None]>x[y==0]).mean()+.5*(x[y==1,None]==x[y==0]).mean())
    diag.append([domain,auc(s),auc(z),max(z[y==0]),min(z[y==1]),sum((y==1)&(z<0)),sum(y)])
d=pd.DataFrame(diag,columns='domain auc normalized_auc lower_open upper_closed below_anchor positives'.split())
d.to_csv(D/'feasibility.csv',index=False)
print(d)

first=r[r.domain=='first']
assert np.array_equal(first[first.method=='radius'].pred.values,first[first.method=='fixed60'].pred.values)
assert len(first[first.method=='radius'])==32
# Independent vectorized frame calibration, balanced class weights as in S89.
f0=f[f.y==0]
neg=f0.W6.to_numpy();rad=f0.radius.to_numpy();pos=f[f.y==1].W6.to_numpy()
frame=[]
for k in range(1,7):
    ids=np.array(list(combinations(range(16),k)))
    mask=np.ones((len(ids),16),bool)
    mask[np.arange(len(ids))[:,None],ids]=False
    for key,c in [('tau_shift',1),('tau_rad',a.radius.mean()/rad[ids].mean(1))]:
        cut=neg[ids].mean(1)-c*a.W6.mean()
        e=((neg>=cut[:,None])&mask).sum(1)/(16-k)
        u=(pos<cut[:,None]).mean(1)
        f1=100*((1-u)/(2-u+e)+(1-e)/(2-e+u))
        v=neg if key=='tau_shift' else neg+a.W6.mean()*a.radius.mean()/rad.mean()**2*rad
        frame.append([key,k,len(ids),cut.mean(),cut.std(),100*e.mean(),100*u.mean(),f1.mean(),50*(5*e+u).mean(),v.std()*np.sqrt((16-k)/(15*k))])
base=pd.read_csv(D.parent/'reference/prop4_radius_scaled_frames.csv')
fr=pd.DataFrame(frame,columns=[*base.columns,'pred_sd'])
assert np.allclose(fr.values[:,1:-1].astype(float),base.values[:,1:].astype(float))
fr.to_csv(D/'frame_check.csv',index=False)
cost=pd.read_csv(D.parent/'reference/prop5_switching_audit.csv')
for name in ['G','V']:
    for ratio in [1,2,5]:
        assert np.allclose(cost[f'cost{ratio}_{name}'],100*((1-cost.pi)*ratio*cost['etr_'+name]+cost.pi*cost['urr_'+name]))
cl=pd.read_csv(D.parent/'reference/prop5_closedloop_audit.csv')
assert np.allclose((cl.tp1+cl.tn1*cl.p2_given_0.fillna(0)+cl.fn1*cl.p2_given_1.fillna(0))/cl.tasks,cl.obs_ret)
print('Verified all 12 frame rows, 14 object-budget rows, logged cost comparisons and retained counts.')
