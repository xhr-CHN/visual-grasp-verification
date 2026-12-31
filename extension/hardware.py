"""Reconstruct frozen W6 from support Gram block. No connection to hardware."""
from pathlib import Path
import pandas as pd,numpy as np,json,itertools
from scipy.stats import binomtest
from mechanics import fit_rbf_krr,fit_logreg
D=Path(__file__).resolve().parent
T=D.parent/'motor_telemetry'
a=pd.read_csv(T/'mecharm_synced16_trials_scored.csv')
z=np.load(D/'sync_kernel.npz')
y0=z['y'];n=len(y0);assert n==21
c=z['cos'];K=.65*c+.35*np.exp(1.5*(c.clip(-1,1)-1))
H=K[:n]+np.diag(.24*np.bincount(y0)[y0]/n)
w=np.linalg.solve(H,np.stack([2*y0-1,np.ones(n)],axis=1))
bias=w[:,0].sum()/w[:,1].sum()
f=K[n:]@(w[:,0]-bias*w[:,1])+bias
assert np.array_equal(z['trial'][5:],a.trial_id)
assert np.max(abs(f[5:]-a.w6_score))<1e-4
tau=f[:5].mean()+.17092190811506738*.2918013394547729/z['r'][n:n+5].mean()
cal=json.loads((T/'mecharm_synced16_summary.json').read_text())['cal']
assert abs(tau-cal['tau_rad'])<1e-4
y=a.truth.values;g=a.g_end.values;v=a.w6_score.values
jam=a.condition.eq('empty_jam').values
assert max(v[y==0])<min(v[y==1])
def metrics(y,p):
 p=p.astype(bool)
 tp=sum(p&(y==1));tn=sum(~p&(y==0));fp=sum(p&(y==0));fn=sum(~p&(y==1))
 return [tp+tn,fp,fn,100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)),100*(5*fp+fn)/len(y)]
def interval(x,t,q):
 # Hull of training positives. Extend to midpoint of nearest exterior negative on either side.
 if not t.any():return np.zeros(len(q),bool)
 l,r=x[t==1].min(),x[t==1].max()
 left=x[(t==0)&(x<l)];right=x[(t==0)&(x>r)]
 lo=(left.max()+l)/2 if len(left) else -np.inf
 hi=(right.min()+r)/2 if len(right) else np.inf
 return (q>=lo)&(q<=hi)
def oracle(x,t):
 return max((metrics(t,((x>=lo)&(x<=hi)))[3],lo,hi) for lo in np.unique(x) for hi in np.unique(x) if lo<=hi)
sup=pd.read_json(D.parent/'support/support_manifest.json')
assert np.array_equal(y0,sup.label)
stationary=pd.read_csv(next(T.glob('motor_probe_*.csv')))
stationary=stationary[~((stationary.condition=='hold_soft_light')&(stationary.g_end>=75))]
assert len(stationary)==24
rows=[];pred={}
def add(name,p):
 pred[name]=p.astype(int)
 rows.append([name,*metrics(y,p),sum(p&jam)])
add('transfer_mid',g>=7)
add('transfer_hull',interval(sup.gripper.values,sup.label.values,g))
add('transfer_GripRBF',a.b1_griprbf_score.values>=0)
add('transfer_raw',v>=0)
add('anchors_shift',v>=cal['tau_shift'])
add('anchors_rad',v>=cal['tau_rad'])
assert np.array_equal(f[5:]>=tau,pred['anchors_rad'])
best,l,r=oracle(g,y)
add('oracle_hull',(g>=l)&(g<=r))
print('oracle thresholds',oracle(g,y),oracle(stationary.g_end.values,stationary.truth.values))
print('monotone max F1',max(metrics(y,g*d>=s)[3] for d in (-1,1) for s in np.unique(g*d)))
elect=['g_end','pos7_end','load7_peak_abs_pct','volt7_min_v','volt7_sag_v']
for proto,folds in [('LOO',np.arange(16)),('LOR',a.rep.values),('LOC',a.condition.values)]:
 for key,cols in [('hull',['g_end']),('G',['g_end']),('V',['w6_score']),('E',elect),('VE',['w6_score']+elect),('Vg',['w6_score','g_end']),('Load',['load7_end_pct','load7_peak_abs_pct']),('Voltage',['volt7_end_v','volt7_min_v','volt7_sag_v']),('GV',['g_end','volt7_end_v','volt7_min_v','volt7_sag_v']),('arm',['arm_pick_dload_l2']),('all',elect+['arm_pick_dload_l2'])]:
    X=a[cols].to_numpy(float)
    for alg,fn in [('K',fit_rbf_krr),('L',fit_logreg)]:
        if key=='hull' and alg=='L':continue
        hit=np.zeros(len(a),bool)
        for fold in np.unique(folds):
            test=folds==fold;tr=~test
            if key=='hull':hit[test]=interval(g[tr],y[tr],g[test])
            else:hit[test]=fn(X[tr],y[tr],X[test])>=0
        add(proto+'_'+key+alg,hit)
# Stationary session to synced transfer, features available before lift.
for k,cols in [('G',['g_end']),('E',elect)]:
 for alg,fn in [('K',fit_rbf_krr),('L',fit_logreg)]:
    add('S1_'+k+alg,fn(stationary[cols].to_numpy(float),stationary.truth.values,a[cols].to_numpy(float))>=0)
out=pd.DataFrame(rows,columns='method right fp fn F1 cost jam_fp'.split())
out.to_csv(D/'hardware.csv',index=False)
pd.DataFrame(pred).assign(id=a.trial_id,y=y).to_csv(D/'hardware_predictions.csv',index=False)
pairs=[]
for A,B in [('anchors_rad','transfer_mid'),('anchors_rad','transfer_GripRBF'),('anchors_rad','anchors_shift')]+[(prefix+'_'+k+'K',prefix+'_'+j+'K') for prefix in ['LOO','LOR','LOC'] for k,j in [('V','G'),('VE','E'),('VE','G'),('V','hull')]]:
    u=pred[A]!=y;t=pred[B]!=y
    gain=sum(~u&t);loss=sum(u&~t);d=(u.astype(int)-t.astype(int))*(5-4*y)
    weights=d[d!=0];x=np.array([0])
    for k in weights:x=np.r_[x+k,x-k]
    pairs.append([A,B,gain,loss,binomtest(gain,gain+loss).pvalue if gain+loss else 1,np.mean(abs(x)>=abs(sum(d)))])
pd.DataFrame(pairs,columns='A B gain loss pAccuracy pCost'.split()).to_csv(D/'hardware_pairs.csv',index=False)
print(out[out.method.str.contains('transfer|anchors|_GK|_VK|_VEK|_EK|_hull')].round(3).to_string(index=False))
print(pairs[:3])

# Probe A granularity
from mechanics import eval_loo
def check_A(df25_act):
    gran_rows = []
    for name, cols in [
        ("ScalarOpening_1D", ["g_end"]),
        ("Voltage_Only_3D", ["volt7_end_v", "volt7_min_v", "volt7_sag_v"]),
        ("Load_Only_2D", ["load7_end_pct", "load7_peak_abs_pct"]),
        ("Opening+Voltage_4D", ["g_end", "volt7_end_v", "volt7_min_v", "volt7_sag_v"]),
        ("GripperElec_5D", ["g_end", "pos7_end", "load7_peak_abs_pct", "volt7_min_v", "volt7_sag_v"]),
        ("ArmJointDelta_8D", [f"dload{i}_pct" for i in range(1, 7)] + ["arm_dload_l2", "arm_dcur_sum_ma"]),
        ("FullArm+GripElec_13D", ["g_end", "pos7_end", "load7_peak_abs_pct", "volt7_min_v", "arm_volt_sag_v"] + [f"dload{i}_pct" for i in range(1, 7)] + ["arm_dload_l2", "arm_dcur_sum_ma"]),
    ]:
        for rname, s25 in [
            ("Stationary24_incl_Jam", df25_act),
            ("Stationary9_MatchedWidth_Jam_vs_Soft", df25_act[df25_act["condition"].isin(["empty_jam", "hold_soft_light"])]),
        ]:
            rk = eval_loo(s25, cols, fit_rbf_krr)
            rl = eval_loo(s25, cols, fit_logreg)
            gran_rows.append(dict(regime=rname, feature_set=name, krr_f1=rk["macro_f1"], krr_acc=rk["acc"], lr_f1=rl["macro_f1"], lr_acc=rl["acc"], krr_fp=rk["fp"], krr_fn=rk["fn"]))


    c=pd.DataFrame(gran_rows)
    ref=pd.read_csv(T/'mecharm_stationary24_granular_mech.csv')
    pd.testing.assert_frame_equal(c[ref.columns],ref,check_dtype=False)
check_A(stationary)
