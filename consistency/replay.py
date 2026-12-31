"""Recompute matched-grid descriptive contrasts from frozen records. No model selection."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D.parent/('v93' if (D.parent/'v93').exists() else 'sensitivity')
B=D.parent/('v87' if (D.parent/'v87').exists() else 'online')
def read(path):return pd.read_csv(path,float_precision='round_trip')
g=read(R/'grid_banks.csv')
keys=['ds','seed','rule','bw']
anchor=g[g.w==0]
d=g[(g.w>0)&(g.w<1)].merge(anchor,on=keys,suffixes=('','_base'),validate='many_to_one')
assert len(d)==4050 and not d.duplicated(keys+['w']).any()
for k in ['F1','recall','cost']:
    d['delta_'+k]=d[k]-d[k+'_base']
v=d.groupby(['ds','rule','bw','w'])[['delta_F1','delta_recall','delta_cost']].mean().reset_index()
assert len(v)==135 and d.groupby(['ds','rule','bw','w']).size().eq(30).all()
v.to_csv(D/'matched.csv',index=False)
summary=[];sweep=[]
for ds,t in v.groupby('ds'):
    for w in [0,.2,.5,.8]:
        q=t[t.w==w] if w else t
        win=q.delta_F1>1e-9;save=q.delta_cost< -1e-9
        summary.append([ds,w,len(q),win.sum(),save.sum(),(win&save).sum(),(q.delta_recall>1e-9).sum(),*np.quantile(q.delta_F1,[0,.5,1]),*np.quantile(q.delta_cost,[0,.5,1])])
    for price in [0,.01,.025,.05,.075,.10,.125,.15,.20]:
        sweep.append([ds,price,(t.delta_cost+100*price< -1e-9).sum(),np.median(t.delta_cost+100*price)])
summary=pd.DataFrame(summary,columns='ds w_or_zero_for_all n gain save both recall_up minF medF maxF minC medC maxC'.split())
summary.to_csv(D/'directions.csv',index=False)
pd.DataFrame(sweep,columns='ds extra_per_check cheaper_count median_delta'.split()).to_csv(D/'charge_sweep.csv',index=False)
print(summary[summary.n==45].round(3).to_string(index=False))

f=read(R/'floor_banks.csv')
f=f.merge(f[f.target==0][['ds','method','seed','cost','recall','etr']].rename(columns={'cost':'base','recall':'rec0','etr':'etr0'}),on=['ds','method','seed'],validate='many_to_one')
f['delta']=f.cost-f.base
prev=dict(d30=78/298,r30=57/300,u=94/300)
f['fp_add']=5*(1-f.ds.map(prev))*(f.etr-f.etr0)
f['fn_add']=f.ds.map(prev)*(f.rec0-f.recall)
assert np.allclose(f.delta,f.fp_add+f.fn_add)
out=[]
for (ds,k,b),t in f[f.target>0].groupby(['ds','method','target']):
    assert len(t)==30
    for name,mask in [('all',t.n_pos>=0),('zero',t.n_pos==0),('one',t.n_pos==1),('two_plus',t.n_pos>=2)]:
        q=t[mask]
        if q.empty:continue
        share=q.delta.sum()/t.delta.sum() if abs(t.delta.sum())>1e-8 else np.nan
        out.append([ds,k,b,name,len(q),q.base.mean(),q.cost.mean(),q.recall.mean(),q.etr.mean(),q.delta.sum()/30,q.fp_add.sum()/30,q.fn_add.sum()/30,100*share])
parts=pd.DataFrame(out,columns='ds method target group n base cost recall etr contribution fp_component fn_component percent'.split())
parts.to_csv(D/'cost_parts.csv',index=False)
print(parts.query("ds=='r30' and method=='VP'").round(3).to_string(index=False))
M=read(R/'wrists_metrics.csv');T=read(R/'tests.csv')
caps=[]
for ds in prev:
    for k,a in [('VP','P'),('VA8','A8'),('VP','G'),('V','G')]:
        z=M[(M.ds==ds)&(M.side=='both')].set_index('method')
        difference=z.at[a,'cost']-z.at[k,'cost']
        q=T[(T.ds==ds)&(T.side=='both')&(T.lhs==k)&(T.rhs==a)&(T.measure=='C')]
        lo,hi=(-q.iloc[0].high,-q.iloc[0].low) if len(q) else (np.nan,np.nan)
        if len(q):assert np.isclose(difference,-q.iloc[0]['diff'])
        caps.append([ds,k,a,difference,lo,hi,difference/100,*[difference-100*p for p in [.05,.10,.15]]])
caps=pd.DataFrame(caps,columns='ds visual base saving low high cutoff net05 net10 net15'.split())
caps.to_csv(D/'overhead.csv',index=False)
print(caps.round(4).to_string(index=False))
call=read(B/'batch3_attempts.csv').latency_ms
assert len(call)==24
timing=read(D/'timing.csv')
print(timing[timing.pipeline.str.contains('Full_W6_80sup_FP32')])
print('Worker n, mean, median, P95',len(call),call.mean(),call.median(),call.quantile(.95))


# Alternative comparator. This is not a fixed-state comparison.
pooled=g.groupby(['ds','rule','bw','w'])[['F1','cost']].mean().reset_index()
tab=[]
for ds,a in pooled[(pooled.w>0)&(pooled.w<1)].groupby('ds'):
    v=M[(M.ds==ds)&(M.side=='both')&(M.method=='G')].iloc[0]
    assert len(a)==45
    tab.append([ds,sum(a.F1>v.F1+1e-9),sum(a.cost<v.cost-1e-9),sum((a.F1>v.F1+1e-9)&(a.cost<v.cost-1e-9))])
pd.DataFrame(tab,columns=['ds','gain_vs_G','save_vs_G','both_vs_G']).to_csv(D/'opening_contrast.csv',index=False)
print(tab)

# Additional bank-level consistency check across all 45 x 30 = 1,350 pairs per platform
bank_rows = []
for ds_k, exp_t in [('d30', (914, 60, 376, 43)), ('r30', (1073, 92, 185, 45)), ('u', (561, 385, 404, 12))]:
    sub = d[d.ds == ds_k]
    assert len(sub) == 1350
    up = int((sub.delta_F1 > 1e-9).sum())
    tie = int((sub.delta_F1.abs() <= 1e-9).sum())
    dn = int((sub.delta_F1 < -1e-9).sum())
    med_pos = int((sub.groupby(['rule', 'bw', 'w'])['delta_F1'].median() > 1e-9).sum())
    assert (up, tie, dn, med_pos) == exp_t, (ds_k, up, tie, dn, med_pos)
    bank_rows.append([ds_k, len(sub), up, tie, dn, round(100.0 * up / len(sub), 2), med_pos])
pd.DataFrame(bank_rows, columns=['ds', 'pairs', 'f1_up', 'f1_tie', 'f1_down', 'f1_up_pct', 'cfg_median_pos']).to_csv(D / 'bank_consistency.csv', index=False)
print('Bank-level 1350-pair F1 checks verified:', bank_rows)
