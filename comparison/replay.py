"""python replay.py; Python 3.10+, numpy, pandas.

Verifies all Camera retrospective controls, all Online prospective Batch 3 results,
AND all Comparison audits:
  1. Support-derived opening midpoint baseline (g >= 7) vs. GripRBF (deployed
     and reference penalties) and visual readouts across all three physical
     mechArm 270 Pi batches (88 tasks, 121 attempts).
  2. Exact cross-batch opening overlap at g = 6 and grid estimates of zero crossings
     of both 1D GripRBF fits.
  3. Exhaustive k = 1..5 subset sensitivity audit of the five Batch 3
     bare-workspace empty calibration anchors (all 31 nonempty subsets) and
     exact cutoff-to-boundary margins.
"""
import itertools
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
R = D.parent

# 1. Run full Online replay (which also invokes Camera replay)
subprocess.run([sys.executable, str(R / "online" / "replay.py")], check=True)

# 2. Load support manifest and verify midpoint rule g >= 7
sup = json.loads((R / "support" / "support_manifest.json").read_text(encoding="utf-8"))
assert len(sup) == 21
g_sup = np.array([float(x["gripper"]) for x in sup])
y_sup = np.array([int(x["label"]) for x in sup])
emp_sup = g_sup[y_sup == 0]
hld_sup = g_sup[y_sup == 1]
assert len(emp_sup) == 10 and (emp_sup == 4.0).all()
assert len(hld_sup) == 11 and hld_sup.min() == 10.0 and hld_sup.max() == 55.0
g_mid = 0.5 * (emp_sup.max() + hld_sup.min())
assert g_mid == 7.0


def score_grip_rbf(g_query: np.ndarray, factor: float) -> np.ndarray:
    """Reconstruct exact 1D GripRBF scores from the 21 support readings."""
    bw = g_sup.std()
    K_ss = np.exp(-0.5 * ((g_sup[:, None] - g_sup[None, :]) / bw) ** 2)
    K_qs = np.exp(-0.5 * ((g_query[:, None] - g_sup[None, :]) / bw) ** 2)
    diag = factor * np.bincount(y_sup)[y_sup] / len(g_sup)
    rhs = np.stack([2.0 * y_sup - 1.0, np.ones(len(g_sup))], axis=1)
    w = np.linalg.solve(K_ss + np.diag(diag), rhs)
    b = w[:, 0].sum() / w[:, 1].sum()
    return K_qs @ (w[:, 0] - b * w[:, 1]) + b


# Compute exact grid estimates of zero crossings of both GripRBF models on [4, 15]
grid = np.linspace(4.0, 15.0, 11001)
s_dep_grid = score_grip_rbf(grid, 2.0)
s_ref_grid = score_grip_rbf(grid, 0.24)
zc_dep = float(grid[np.argmax(s_dep_grid >= 0.0)])
zc_ref = float(grid[np.argmax(s_ref_grid >= 0.0)])

# 3. Assemble all 121 physical attempts across Batches 1, 2, 3
att12 = pd.read_csv(R / "physical" / "attempts.csv")
b2j = pd.read_csv(R / "physical" / "batch2_joined.csv")
pred86 = pd.read_csv(R / "camera" / "predictions.csv")
mech86 = pd.read_csv(R / "camera" / "mech.csv")
b3a = pd.read_csv(R / "online" / "batch3_attempts.csv")
b3c = pd.read_csv(R / "online" / "batch3_cal.csv")
cal_man = json.loads((R / "online" / "raw_records" / "cal_manifest.json").read_text(encoding="utf-8"))

b1 = att12[att12["batch"] == 1].copy().reset_index(drop=True)
b1["y"] = (b1["label"].astype(str).str.lower() == "holding").astype(int)
b1["GripRBF_ref"] = score_grip_rbf(b1["g"].to_numpy(float), 0.24)
np.testing.assert_allclose(score_grip_rbf(b1["g"].to_numpy(float), 2.0), b1["GripRBF"].to_numpy(float), atol=1e-8)
assert ((b1["GripRBF_ref"] >= 0.0) == (b1["GripRBF"] >= 0.0)).all()

b2 = b2j.copy().reset_index(drop=True)
b2["GripRBF_ref"] = score_grip_rbf(b2["g"].to_numpy(float), 0.24)
np.testing.assert_allclose(score_grip_rbf(b2["g"].to_numpy(float), 2.0), b2["GripRBF"].to_numpy(float), atol=1e-8)

# Align LOO Batch 2 W6-Shift and W6-Rad predictions from camera/predictions.csv
b2_idx = mech86.query("batch == 2").index.to_numpy()
assert len(b2_idx) == len(b2) == 43
for col, method in [("pred_W6_shift", "shift"), ("pred_W6_rad", "radius")]:
    sub = pred86[(pred86["domain"] == "all43") & (pred86["method"] == method)].set_index("index")
    b2[col] = sub.loc[b2_idx, "pred"].to_numpy(int)
    assert np.array_equal(sub.loc[b2_idx, "y"].to_numpy(int), b2["y"].to_numpy(int))

b3 = b3a.copy().reset_index(drop=True)
b3["g"] = b3["gripper"].astype(float)
b3["GripRBF_ref"] = b3["GripRBF_ref024"]
np.testing.assert_allclose(score_grip_rbf(b3["g"].to_numpy(float), 2.0), b3["GripRBF"].to_numpy(float), atol=1e-6)
np.testing.assert_allclose(score_grip_rbf(b3["g"].to_numpy(float), 0.24), b3["GripRBF_ref"].to_numpy(float), atol=1e-6)

# Verify exact g = 6 cross-batch overlap and Batch 2-3 minimum held opening = 7
b1_g6_hold = b1[(b1["g"] == 6) & (b1["y"] == 1)]
b2_g6_empty = b2[(b2["g"] == 6) & (b2["y"] == 0)]
assert len(b1_g6_hold) == 2 and (b1_g6_hold["object"] == "soft_2").all()
assert len(b2_g6_empty) == 1 and (b2_g6_empty["object"] == "soft_B").all()
assert b2[b2["y"] == 1]["g"].min() == 7
assert b3[b3["y"] == 1]["g"].min() == 7
assert b3[b3["y"] == 0]["g"].max() == 4


def calc_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, int)
    pred = np.asarray(pred, int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    n = len(y)
    acc = 100.0 * (tp + tn) / n
    f1_1 = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_0 = 2.0 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    mf1 = 50.0 * (f1_1 + f1_0)
    c5 = 100.0 * (5 * fp + fn) / n
    return dict(n=n, correct=tp + tn, tp=tp, fn=fn, tn=tn, fp=fp, acc=acc, mf1=mf1, cost5=c5)


unified_rows = []
splits = [
    ("B1_first40", b1[b1["attempt"] == 1], False),
    ("B1_all54", b1, False),
    ("B2_first32", b2[b2["attempt"] == 1], True),
    ("B2_all43", b2, True),
    ("B3_first16", b3[b3["attempt"] == 1], True),
    ("B3_all24", b3, True),
]
for split_name, sdf, has_cal in splits:
    y = sdf["y"].to_numpy(int)
    rules = [
        ("Opening_mid_g7", (sdf["g"].to_numpy(float) >= g_mid).astype(int)),
        ("GripRBF_dep", (sdf["GripRBF"].to_numpy(float) >= 0.0).astype(int)),
        ("GripRBF_ref024", (sdf["GripRBF_ref"].to_numpy(float) >= 0.0).astype(int)),
        ("W6_raw", (sdf["W6"].to_numpy(float) >= 0.0).astype(int)),
    ]
    if has_cal:
        rules.append(("W6_shift", sdf["pred_W6_shift"].to_numpy(int)))
        rules.append(("W6_rad", sdf["pred_W6_rad"].to_numpy(int)))
    for rule_name, pred in rules:
        unified_rows.append({"split": split_name, "rule": rule_name, **calc_metrics(y, pred)})

# Pooled 121 attempts (and pooled 88 first checks) for uncalibrated rules
all121_y = np.concatenate([b1["y"], b2["y"], b3["y"]])
all121_g = np.concatenate([b1["g"], b2["g"], b3["g"]])
all121_gd = np.concatenate([b1["GripRBF"], b2["GripRBF"], b3["GripRBF"]])
all121_gr = np.concatenate([b1["GripRBF_ref"], b2["GripRBF_ref"], b3["GripRBF_ref"]])
all121_w6 = np.concatenate([b1["W6"], b2["W6"], b3["W6"]])
for rule_name, pred in [
    ("Opening_mid_g7", (all121_g >= g_mid).astype(int)),
    ("GripRBF_dep", (all121_gd >= 0.0).astype(int)),
    ("GripRBF_ref024", (all121_gr >= 0.0).astype(int)),
    ("W6_raw", (all121_w6 >= 0.0).astype(int)),
]:
    unified_rows.append({"split": "All_121", "rule": rule_name, **calc_metrics(all121_y, pred)})

unified_df = pd.DataFrame(unified_rows)
unified_df.to_csv(D / "three_batch_unified.csv", index=False)

# Assert key g >= 7 counts
def get_ok(split_name: str, rule_name: str) -> int:
    return int(unified_df[(unified_df["split"] == split_name) & (unified_df["rule"] == rule_name)]["correct"].iloc[0])


assert get_ok("B1_first40", "Opening_mid_g7") == 39
assert get_ok("B1_all54", "Opening_mid_g7") == 52
assert get_ok("B2_first32", "Opening_mid_g7") == 32
assert get_ok("B2_all43", "Opening_mid_g7") == 43
assert get_ok("B3_first16", "Opening_mid_g7") == 16
assert get_ok("B3_all24", "Opening_mid_g7") == 24
assert get_ok("All_121", "Opening_mid_g7") == 119

# 4. Exact Batch 3 score margin & exhaustive k=1..5 5-anchor subset enumeration
mu0_ref = float(cal_man["ref_b1_empty_mean"])
r0_ref = float(cal_man["ref_b1_empty_radius"])
tau_live = float(cal_man["cutoff_w6_rad"])

y24 = b3["y"].to_numpy(int)
w24 = b3["W6"].to_numpy(float)
f16 = b3[b3["attempt"] == 1]
y16 = f16["y"].to_numpy(int)
w16 = f16["W6"].to_numpy(float)

max_empty = float(w24[y24 == 0].max())
min_hold = float(w24[y24 == 1].min())
class_gap = min_hold - max_empty
lower_margin = tau_live - max_empty
upper_margin = min_hold - tau_live
assert abs(class_gap - 0.016653) < 1e-5
assert abs(upper_margin - 0.003492) < 1e-5
assert abs(lower_margin - 0.013161) < 1e-5

s_cal = b3c["W6"].to_numpy(float)
r_cal = b3c["radius"].to_numpy(float)
subset_rows = []
for k in range(1, 6):
    combos = list(itertools.combinations(range(5), k))
    ok16 = ok24 = 0
    taus, rhos, f1_16s, f1_24s, fp24s, fn24s, c5_24s = [], [], [], [], [], [], []
    for idx in combos:
        sb = float(s_cal[list(idx)].mean())
        rb = float(r_cal[list(idx)].mean())
        rho = r0_ref / rb
        tau = sb - rho * mu0_ref
        taus.append(tau)
        rhos.append(rho)
        m16 = calc_metrics(y16, (w16 >= tau).astype(int))
        m24 = calc_metrics(y24, (w24 >= tau).astype(int))
        if m16["fp"] == 0 and m16["fn"] == 0:
            ok16 += 1
        if m24["fp"] == 0 and m24["fn"] == 0:
            ok24 += 1
        f1_16s.append(m16["mf1"])
        f1_24s.append(m24["mf1"])
        fp24s.append(m24["fp"])
        fn24s.append(m24["fn"])
        c5_24s.append(m24["cost5"])
    subset_rows.append(
        dict(
            k=k,
            subsets=len(combos),
            perfect16=ok16,
            perfect24=ok24,
            rho_min=min(rhos),
            rho_max=max(rhos),
            tau_min=min(taus),
            tau_max=max(taus),
            max_fp24=max(fp24s),
            max_fn24=max(fn24s),
            min_f1_16=min(f1_16s),
            mean_f1_16=float(np.mean(f1_16s)),
            min_f1_24=min(f1_24s),
            mean_f1_24=float(np.mean(f1_24s)),
            max_cost5_24=max(c5_24s),
            mean_cost5_24=float(np.mean(c5_24s)),
        )
    )

sub_df = pd.DataFrame(subset_rows)
sub_df.to_csv(D / "batch3_anchor_subsets.csv", index=False)

assert list(sub_df["perfect24"]) == [3, 7, 9, 5, 1]
assert list(sub_df["perfect16"]) == [3, 7, 9, 5, 1]
assert (sub_df["max_fp24"] == 0).all()
assert list(sub_df["max_fn24"]) == [1, 1, 1, 0, 0]

summary = {
    "support_empty_g": [int(x) for x in emp_sup],
    "support_holding_g_range": [int(hld_sup.min()), int(hld_sup.max())],
    "support_midpoint_g": g_mid,
    "griprbf_zero_crossing_dep_lambda2": round(zc_dep, 3),
    "griprbf_zero_crossing_ref_lambda024": round(zc_ref, 3),
    "cross_batch_g6_overlap": {
        "b1_holding_soft2_count": len(b1_g6_hold),
        "b2_empty_softB_count": len(b2_g6_empty),
        "b2_b3_min_holding_g": 7,
    },
    "batch3_margins": {
        "max_empty_score": round(max_empty, 6),
        "live_tau_rad": round(tau_live, 6),
        "min_holding_score": round(min_hold, 6),
        "inter_class_gap": round(class_gap, 6),
        "lower_margin_empty_to_tau": round(lower_margin, 6),
        "upper_margin_tau_to_hold": round(upper_margin, 6),
    },
}
(D / "comparison_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\n=== Comparison Unified Three-Batch Audit ===")
print(f"Support midpoint: g >= {g_mid:.1f} | GripRBF zero-crossings: dep(2.0)={zc_dep:.2f}, ref(0.24)={zc_ref:.2f}")
print(f"Cross-batch g=6 overlap: B1 soft_2 Holding (n=2) vs B2 soft_B Empty (n=1); B2/B3 min Holding g=7")
print(unified_df[["split", "rule", "correct", "n", "fp", "fn", "mf1", "cost5"]].round(2).to_string(index=False))
print("\n=== Comparison Batch 3 Five-Anchor Subset Sensitivity (31 nonempty subsets) ===")
print(sub_df[["k", "subsets", "perfect16", "perfect24", "tau_min", "tau_max", "max_fp24", "max_fn24", "mean_f1_24", "mean_cost5_24"]].round(4).to_string(index=False))
print(f"\nBatch 3 margins: gap={class_gap:.6f}, empty->tau={lower_margin:.6f}, tau->hold={upper_margin:.6f}")
print("\nAll Camera + Online + Comparison checks PASSED.")
