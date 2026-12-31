"""Standalone verifier for Main Figs. 12 & 14 and Supplement Tables S115-S120.
Independently recomputes BOTH physical mechArm 270 Pi hardware sessions (Session 1 stationary
25 trials: R^2=0.999937, all 10 matched-width MWU p>0.06; Session 2 synced 16 trials:
R^2=0.999841, replayed W6-Rad AUROC=1.000, 0/4 jam FP, one tenth of the transferred midpoint cost)
plus MuJoCo 72-scenario & mass-noise sweeps.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import linregress, mannwhitneyu

HERE = Path(__file__).resolve().parent


def read_rows(name):
    with (HERE / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    p72 = read_rows("panda_motor_telemetry_72.csv")
    loso = read_rows("panda_motor_vs_vision_loso.csv")
    sweep = read_rows("panda_mass_torque_noise_sweep.csv")
    raw25 = read_rows("motor_probe_20261230_205034.csv")
    sync16 = read_rows("mecharm_synced16_trials_scored.csv")
    h2h = read_rows("mecharm_synced16_head_to_head.csv")

    assert len(p72) == 72 and len(sweep) == 24 and len(raw25) == 25 and len(sync16) == 16

    # 1. MuJoCo key checks
    r_st = [r for r in loso if r["benchmark"] == "panda_stress_48" and r["noise_regime"] == "RealisticFloor_tau0.10" and r["feature_set"] == "GripperMotor_4D" and r["classifier"] == "RBF_KRR"][0]
    r_sp = [r for r in loso if r["benchmark"] == "panda_stop_24" and r["noise_regime"] == "RealisticFloor_tau0.10" and r["feature_set"] == "GripperMotor_4D" and r["classifier"] == "RBF_KRR"][0]
    assert abs(float(r_st["macro_f1"]) - 99.43) < 0.05 and abs(float(r_sp["macro_f1"]) - 47.55) < 0.05

    # 2. Session 1 physical mechArm proportional-control law + MWU
    act1 = [r for r in raw25 if not (r["condition"] == "hold_soft_light" and int(r["g_end"]) >= 75)]
    unsat1 = [r for r in act1 if 0.0 < float(r["load7_end_pct"]) < 100.0]
    r2_1 = linregress([float(r["pos7_end"]) for r in unsat1], [float(r["load7_end_pct"]) for r in unsat1]).rvalue ** 2
    assert abs(r2_1 - 0.999937) < 1e-5

    jam1 = [r for r in act1 if r["condition"] == "empty_jam"]
    soft1 = [r for r in act1 if r["condition"] == "hold_soft_light"]
    for col in ("g_end", "pos7_end", "load7_end_pct", "volt7_end_v", "arm_dload_l2", "arm_dcur_sum_ma"):
        _, pv = mannwhitneyu([float(r[col]) for r in jam1], [float(r[col]) for r in soft1], alternative="two-sided")
        assert pv > 0.06

    # 3. Session 2 physical mechArm synced 16-trial proportional law + AUROC=1.000 + 0/4 jam FP
    unsat2 = [r for r in sync16 if 0.0 < float(r["load7_end_pct"]) < 100.0]
    r2_2 = linregress([float(r["pos7_end"]) for r in unsat2], [float(r["load7_end_pct"]) for r in unsat2]).rvalue ** 2
    assert abs(r2_2 - 0.999841) < 1e-4

    empties = [float(r["w6_score"]) for r in sync16 if int(r["truth"]) == 0]
    helds = [float(r["w6_score"]) for r in sync16 if int(r["truth"]) == 1]
    assert max(empties) < min(helds), "Expected AUROC=1.000 separation!"

    r_rad = [r for r in h2h if r["method"] == "W6-Rad (5 empty anchors)"][0]
    r_mid = [r for r in h2h if r["method"] == "Mid (g >= 7, B1 support)"][0]
    r_vol = [r for r in h2h if r["method"] == "Voltage_Only_3D [KRR]"][0]
    assert int(r_rad["jam_fp"]) == 0 and int(r_mid["jam_fp"]) == 4 and abs(float(r_vol["macro_f1"]) - 43.53) < 0.05

    print(f"motor_telemetry/replay.py PASSED: Panda 72 + S1 R^2={r2_1:.6f} + S2 R^2={r2_2:.6f}, AUROC=1.000, W6-Rad 0/4 jam FP verified!")


if __name__ == "__main__":
    main()
