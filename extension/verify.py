"""Recalculate extension results in a disposable copy and compare to the released files."""
from pathlib import Path
import subprocess,sys,tempfile,shutil,os
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
base=D.parent
with tempfile.TemporaryDirectory() as td:
 work=Path(td)
 for name in ('extension','motor_telemetry','generality','support'):
    shutil.copytree(base/name,work/name)
 for script in ['generality/replay','motor_telemetry/replay','extension/paired','extension/hardware','extension/sim_pairs','extension/stationary']:
    subprocess.run([sys.executable,'-B',str(work/(script+'.py'))],cwd=work,check=True,stdout=subprocess.DEVNULL)
 for name in ['paired','tradeoff','hardware','hardware_pairs','hardware_predictions','sim_pairs']:
    pd.testing.assert_frame_equal(pd.read_csv(D/(name+'.csv')),pd.read_csv(work/'extension'/(name+'.csv')),check_exact=False,atol=1e-7)
 for name in ['mecharm_motor_conditions','mecharm_motor_loo_eval']:
    pd.testing.assert_frame_equal(pd.read_csv(base/'motor_telemetry'/(name+'.csv')),pd.read_csv(work/'extension'/'stationary_output'/(name+'.csv')),check_exact=False,atol=.001)
 for name,f in [('spatial_generality','spatial_rebuilt'),('shortcut_bm_generality','regenerated/shortcut_rebuilt')]:
    pd.testing.assert_frame_equal(pd.read_csv(base/'generality'/(name+'.csv')),pd.read_csv(D/(f+'.csv')),check_exact=False,atol=.001)
 for name in ['panda_motor_vs_vision_loso','panda_mass_torque_noise_sweep','panda_motor_telemetry_72']:
    a,b=[pd.read_csv(root/(name+'.csv')) for root in [base/'motor_telemetry',D/'simulation_output']]
    pd.testing.assert_frame_equal(a.drop(columns='folder',errors='ignore'),b.drop(columns='folder',errors='ignore'),check_exact=False,atol=1e-6)
 print('Verified cached predictions, hardware pairs, stationary ablations, shared-noise analysis and simulation table parity.')
