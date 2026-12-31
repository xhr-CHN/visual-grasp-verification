"""Replay in a disposable copy. Only Audit outputs are written here."""
from pathlib import Path
import sys, shutil, tempfile, subprocess, json
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D.parent
with tempfile.TemporaryDirectory() as tmp:
    dest=Path(tmp)/'reviewer'
    for v in ('physical','support','reference','camera','online','comparison'):
        shutil.copytree(R/v,dest/v)
    subprocess.run([sys.executable,'-B',str(dest/'comparison/replay.py')],check=True,cwd=dest)
    for name in ('batch3_anchor_subsets.csv','three_batch_unified.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(dest/'comparison'/name),pd.read_csv(R/'comparison'/name),check_exact=False,atol=1e-8)
    assert json.loads((dest/'comparison/comparison_audit.json').read_text())==json.loads((R/'comparison/comparison_audit.json').read_text())
a=pd.read_csv(R/'physical/attempts.csv')
b=pd.read_csv(R/'physical/batch2_joined.csv')
c=pd.read_csv(R/'online/batch3_attempts.csv').rename(columns={'gripper':'g','trial_id':'task'})
c['label']=np.where(c.y==1,'Holding','Empty')
m=pd.read_json(R/'support/support_manifest.json')
cut=(m[m.label==0].gripper.max()+m[m.label==1].gripper.min())/2
assert cut==7
cols=['batch','task','attempt','object','g','W6','label','image']
z=pd.concat([x[cols] for x in (a[a.batch==1],b,c)],ignore_index=True)
assert z.image.nunique()==len(z)==121 and z.label.isin(['Holding','Empty']).all()
z['midpoint']=np.where(z.g>=cut,'Holding','Empty')
z['raw']=np.where(z.W6>=0,'Holding','Empty')
g=z[z.g==6].copy()
assert len(g)==3 and g.task.nunique()==2 and g.label.tolist()==['Holding','Holding','Empty']
assert (g.raw=='Holding').all() and (g.midpoint=='Empty').all()
assert (z.midpoint==z.label).sum()==119
assert (z.raw==z.label).sum()==100
assert (z.query('attempt==1').midpoint==z.query('attempt==1').label).sum()==87
g.to_csv(D/'overlap.csv',index=False)
print('Audit verified: 121 checks, midpoint 119 correct, 87/88 first checks; 3 overlaps in 2 trials.')
