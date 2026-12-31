"""python replay.py; Python 3.10+, numpy, pandas.

Verifies all Camera retrospective controls AND all Online prospective Batch 3 results
(5 empty calibration anchors, 16 live W6-Rad trials / 24 blind-labeled attempts)
purely from compact archived CSV/JSON records without raw feature caches.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent

# 1. Verify full Camera replay passes untouched
subprocess.run([sys.executable, str(D.parent / "camera" / "replay.py")], check=True)

# 2. Load Online compact Batch 3 records & Batch 1 reference empties
mech = pd.read_csv(D.parent / "camera" / "mech.csv")
b1e = mech.query("batch == 1 and y == 0")
cal = pd.read_csv(D / "batch3_cal.csv")
att = pd.read_csv(D / "batch3_attempts.csv")
br = pd.read_csv(D / "batch3_branches.csv")
man = json.loads((D / "raw_records" / "cal_manifest.json").read_text(encoding="utf-8"))
lblA = json.loads((D / "raw_records" / "batch3_blind_labels_A.json").read_text(encoding="utf-8"))["labels"]
lblB = json.loads((D / "raw_records" / "batch3_blind_labels_B.json").read_text(encoding="utf-8"))["labels"]

assert len(b1e) == 19 and len(cal) == 5 and len(att) == 24
assert att["trial_id"].nunique() == 16 and att["sha256"].nunique() == 24
assert cal["sha256"].nunique() == 5 and (cal["gripper"] == 4).all()

# Dual-rater blind label agreement & Cohen's kappa
bids = list(att["blind_id"])
yA = np.array([1 if lblA[i] == "Holding" else 0 for i in bids])
yB = np.array([1 if lblB[i] == "Holding" else 0 for i in bids])
assert np.array_equal(yA, yB) and np.array_equal(yA, att["y"].to_numpy())
p_o = float((yA == yB).mean())
p_e = float(yA.mean() * yB.mean() + (1 - yA.mean()) * (1 - yB.mean()))
kappa = (p_o - p_e) / (1.0 - p_e)
assert abs(kappa - 1.0) < 1e-12

# Verify live prospective calibration math
ref_mu = float(man["ref_b1_empty_mean"])
ref_r = float(man["ref_b1_empty_radius"])
assert abs(ref_mu - float(b1e["W6"].mean())) < 1e-12
assert abs(ref_r - float(b1e["radius"].mean())) < 1e-7
s_bar = float(cal["W6"].mean())
r_bar = float(cal["radius"].mean())
rho_r = ref_r / r_bar
tau_rad = s_bar - rho_r * ref_mu
tau_shift = s_bar - ref_mu
assert abs(rho_r - man["rho_r"]) < 1e-12
assert abs(tau_rad - man["cutoff_w6_rad"]) < 1e-12
assert abs(tau_shift - man["cutoff_w6_shift"]) < 1e-12

# Verify logged live & shadow decisions match exact thresholds
assert ((att["W6"] >= tau_rad).astype(int) == att["pred_W6_rad"]).all()
assert ((att["W6"] >= tau_shift).astype(int) == att["pred_W6_shift"]).all()
assert ((att["W6"] >= 0.0).astype(int) == att["pred_W6_raw"]).all()
assert ((att["GripRBF"] >= 0.0).astype(int) == att["pred_GripRBF"]).all()
assert ((att["decision_live"] == "ACCEPT").astype(int) == att["pred_W6_rad"]).all()

# Verify physical closed-loop task counts
tasks = att.groupby("trial_id").tail(1)
assert len(tasks) == 16
assert int(tasks["retained_at_home"].sum()) == 16
assert int(tasks["forced_lift"].sum()) == 0
assert int(tasks["retries"].sum()) == 8
f16 = att[att["attempt"] == 1].copy()
assert len(f16) == 16 and (f16["y"] == (f16["placement"] == "center")).all()

def calc_metrics(y, d):
    tp = int(((y == 1) & (d == 1)).sum())
    tn = int(((y == 0) & (d == 0)).sum())
    fp = int(((y == 0) & (d == 1)).sum())
    fn = int(((y == 1) & (d == 0)).sum())
    acc = 100.0 * (tp + tn) / len(y)
    f1 = 100.0 * (tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn))
    etr = 100.0 * fp / (tn + fp)
    urr = 100.0 * fn / (tp + fn)
    c5 = 100.0 * (5 * fp + fn) / len(y)
    return dict(n=len(y), tp=tp, fn=fn, tn=tn, fp=fp, acc=acc, f1=f1, etr=etr, urr=urr, cost5=c5)

rows = []
for split_name, sdf in [("b3_first16", f16), ("b3_all24", att)]:
    y = sdf["y"].to_numpy()
    for name, c in [
        ("raw", None), ("mean_c0", 0.0), ("c0.50", 0.50), ("c0.55", 0.55),
        ("tau_rad_live", rho_r), ("c0.60", 0.60), ("c0.65", 0.65), ("c0.70", 0.70), ("shift_c1", 1.0),
    ]:
        cut = 0.0 if c is None else s_bar - c * ref_mu
        rows.append({"split": split_name, "rule": name, "c": c, "cutoff": cut, **calc_metrics(y, (sdf["W6"].to_numpy() >= cut).astype(int))})
    rows.append({"split": split_name, "rule": "GripRBF_dep", "c": None, "cutoff": 0.0, **calc_metrics(y, (sdf["GripRBF"].to_numpy() >= 0.0).astype(int))})
    rows.append({"split": split_name, "rule": "GripRBF_ref024", "c": None, "cutoff": 0.0, **calc_metrics(y, (sdf["GripRBF_ref024"].to_numpy() >= 0.0).astype(int))})
    b1_md_mu = float(b1e["W6MD"].mean())
    s_bar_md = float(cal["W6MD"].mean())
    for name, cut in [("W6MD_raw", 0.0), ("W6MD_shift", s_bar_md - b1_md_mu), ("W6MD_rad", s_bar_md - rho_r * b1_md_mu)]:
        rows.append({"split": split_name, "rule": name, "c": None, "cutoff": cut, **calc_metrics(y, (sdf["W6MD"].to_numpy() >= cut).astype(int))})

res = pd.DataFrame(rows)
res.to_csv(D / "batch3_results.csv", index=False)

# Feasible common multiplier interval using live 5-frame empty anchor
z16 = (f16["W6"].to_numpy() - s_bar) / (-ref_mu)
y16 = f16["y"].to_numpy()
z24 = (att["W6"].to_numpy() - s_bar) / (-ref_mu)
y24 = att["y"].to_numpy()
feas = pd.DataFrame([
    {"split": "b3_first16", "lower_open": z16[y16 == 0].max(), "upper_closed": z16[y16 == 1].min(), "rho_r_live": rho_r},
    {"split": "b3_all24", "lower_open": z24[y24 == 0].max(), "upper_closed": z24[y24 == 1].min(), "rho_r_live": rho_r},
])
feas.to_csv(D / "batch3_feasibility.csv", index=False)

print("\n=== Online Batch 3 Prospective Replay Summary ===")
print(f"Dual-rater blind agreement: 24/24 (kappa={kappa:.4f})")
print(f"Online calibration (k=5): s_bar={s_bar:.6f}, r_bar={r_bar:.6f}, rho_r={rho_r:.6f}, tau_rad={tau_rad:.6f}, tau_shift={tau_shift:.6f}")
print(f"Physical closed-loop: 16/16 retained, 16/16 approved, 8 retries, 0 forced lifts")
print(res[res["split"] == "b3_first16"][["rule", "n", "tp", "fn", "tn", "fp", "f1", "cost5"]].round(2).to_string(index=False))
print("\nFeasible multiplier interval:")
print(feas.round(4).to_string(index=False))
print("\nAll Camera + Online checks PASSED.")
