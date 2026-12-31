"""Publication-grade figure for Track B: Multi-Dimensional Motor Telemetry vs. Vision
on MuJoCo Franka Panda (panda_stress 48, panda_stop 24, and Mass x Arm-Torque Noise sweep).
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "motor_telemetry"
FIG_DIR = Path(__file__).resolve().parent / "figure_output"
FIG_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

loso = pd.read_csv(OUT / "panda_motor_vs_vision_loso.csv")
sweep = pd.read_csv(OUT / "panda_mass_torque_noise_sweep.csv")

fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65), gridspec_kw={"width_ratios": [1.18, 1.05, 1.02]})

# --- Panel (a): Grouped Bar Chart (panda_stress_48 vs panda_stop_24, Realistic Floor tau=0.10 Nm) ---
ax = axes[0]
sub_r = loso[(loso["noise_regime"] == "RealisticFloor_tau0.10") & (loso["classifier"].isin(["RBF_KRR", "FrozenKRR"]))]
methods = [
    ("ScalarOpening", "Scalar\nopening"),
    ("GripperMotor_4D", "Gripper\nmotor 4D"),
    ("ArmTorque_7D", "Arm torque\n7D"),
    ("FullArm+GripMotor_11D", "Full motor\n11D"),
    ("Visual_W6", "Vision\nW6"),
    ("Vision+GripMotor_5D", "Vision +\nGrip 5D"),
]
x = np.arange(len(methods))
w = 0.36
vals_stress, errs_stress = [], []
vals_stop, errs_stop = [], []
for key, _ in methods:
    rs = sub_r[(sub_r["benchmark"] == "panda_stress_48") & (sub_r["feature_set"] == key)].iloc[0]
    rp = sub_r[(sub_r["benchmark"] == "panda_stop_24") & (sub_r["feature_set"] == key)].iloc[0]
    vals_stress.append(rs["macro_f1"])
    errs_stress.append(rs["macro_f1_std"])
    vals_stop.append(rp["macro_f1"])
    errs_stop.append(rp["macro_f1_std"])

b1 = ax.bar(x - w / 2, vals_stress, w, yerr=errs_stress, capsize=2.5, color="#3B7EA1", edgecolor="#1E4A63", linewidth=0.7, label="Stress (48; incl. cmd stall)", error_kw={"lw": 0.9})
b2 = ax.bar(x + w / 2, vals_stop, w, yerr=errs_stop, capsize=2.5, color="#E07A5F", edgecolor="#9B432C", linewidth=0.7, label="Mech. Stop (24; matched cmd)", error_kw={"lw": 0.9})

for rect, val, err in zip(b1, vals_stress, errs_stress):
    ax.text(rect.get_x() + rect.get_width() / 2, val + err + 1.4, f"{val:.1f}" if val < 99.95 else "100", ha="center", va="bottom", fontsize=6.6, color="#1E4A63", fontweight="bold")
for rect, val, err in zip(b2, vals_stop, errs_stop):
    ax.text(rect.get_x() + rect.get_width() / 2, val + err + 1.4, f"{val:.1f}" if val < 99.95 else "100", ha="center", va="bottom", fontsize=6.6, color="#9B432C", fontweight="bold")

ax.axhline(50, color="#888888", linestyle="--", linewidth=0.8, alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in methods], fontsize=7.3)
ax.set_ylim(30, 114)
ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
ax.set_ylabel("Macro-F1 (%)")
ax.set_title("(a) Motor Telemetry vs. Vision\n(assumed noise, $\\sigma_\\tau = 0.10$ N$\\cdot$m)", pad=6)
ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
ax.grid(axis="y", linestyle=":", alpha=0.45)

# --- Panel (b): Mass x Arm-Torque Noise Phase Curves on panda_stop_24 ---
ax = axes[1]
colors = {5.0: "#D55E00", 15.0: "#E69F00", 30.0: "#0072B2", 55.0: "#009E73"}
markers = {5.0: "o", 15.0: "s", 30.0: "^", 55.0: "D"}
sigs = sorted(sweep["sigma_tau_Nm"].unique())
for m_g in [5.0, 15.0, 30.0, 55.0]:
    sub = sweep[sweep["mass_g"] == m_g].sort_values("sigma_tau_Nm")
    tau_mag = sub["mean_arm_tau_held_Nm"].iloc[0]
    ax.plot(
        sub["sigma_tau_Nm"], sub["FullMotor11D_KRR_F1"],
        marker=markers[m_g], markersize=4.8, linewidth=1.7, color=colors[m_g],
        label=f"Full 11D: {int(m_g)} g ($\\|\\Delta\\tau\\|$={tau_mag:.2f})",
    )
ax.axhline(100.0, color="#111111", linestyle="-", linewidth=1.6, label="Visual W6 (100%, invariant)")
ax.axhline(49.1, color="#777777", linestyle="--", linewidth=1.1, label="Gripper 4D only (~49%)")
ax.axvspan(0.05, 0.20, color="#F2E9E4", alpha=0.65, zorder=0)
ax.text(0.125, 39.8, "Typical real\ntorque residual", ha="center", va="bottom", fontsize=6.9, color="#6B4F4B", style="italic")
ax.set_xlim(-0.015, 0.42)
ax.set_ylim(38, 106)
ax.set_xticks([0.0, 0.05, 0.10, 0.20, 0.30, 0.40])
ax.set_xlabel("Arm joint torque noise $\\sigma_\\tau$ (N$\\cdot$m)")
ax.set_ylabel("Macro-F1 on Mechanical Stop (%)")
ax.set_title("(b) Gravity-Weighing Breakdown\n(MuJoCo mass $\\times$ torque noise)", pad=6)
ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.94), frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.6)
ax.grid(True, linestyle=":", alpha=0.45)

# --- Panel (c): Heatmap of FullMotor11D Macro-F1 across Mass x sigma_tau ---
ax = axes[2]
masses = [5.0, 15.0, 30.0, 55.0]
mat = np.zeros((len(masses), len(sigs)))
for i, m_g in enumerate(masses):
    for j, s_t in enumerate(sigs):
        mat[i, j] = sweep[(sweep["mass_g"] == m_g) & (sweep["sigma_tau_Nm"] == s_t)]["FullMotor11D_KRR_F1"].iloc[0]

im = ax.imshow(mat, cmap="RdYlGn", vmin=48, vmax=100, aspect="auto", origin="lower")
for i in range(len(masses)):
    for j in range(len(sigs)):
        v = mat[i, j]
        txt_col = "white" if (v < 60 or v > 94) else "#111111"
        ax.text(j, i, f"{v:.0f}" if v >= 99.95 else f"{v:.1f}", ha="center", va="center", fontsize=7.2, color=txt_col, fontweight="bold")

ax.set_xticks(range(len(sigs)))
ax.set_xticklabels([f"{s:.2f}" for s in sigs], fontsize=7.4)
ax.set_yticks(range(len(masses)))
ax.set_yticklabels([f"{int(m)} g" for m in masses], fontsize=7.8)
ax.set_xlabel("Arm joint torque noise $\\sigma_\\tau$ (N$\\cdot$m)")
ax.set_ylabel("Held object mass")
ax.set_title("(c) 11D Motor Sensitivity\n(Macro-F1 % fixed W6 reference)", pad=6)
cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
cbar.ax.tick_params(labelsize=7.2)
cbar.set_label("Macro-F1 (%)", fontsize=7.5)

plt.tight_layout(w_pad=1.6)
fig.savefig(FIG_DIR / "fig_motor_telemetry_boundary.pdf", bbox_inches="tight")
print("Saved fig_motor_telemetry_boundary.pdf cleanly!")