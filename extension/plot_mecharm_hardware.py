"""Publication-grade 3-panel figure for Physical mechArm 270 Pi 7-Servo Motor Telemetry
& Synchronized 16-Trial Head-to-Head PK (Pure-Mechanical vs. Prospective W6-Rad Vision).
"""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT = Path(__file__).resolve().parents[1] / "motor_telemetry"
FIG_DIR = Path(__file__).resolve().parent / "figure_output"
FIG_DIR.mkdir(exist_ok=True)
LOG25 = next(OUT.glob("motor_probe_*.csv"))
SYNC_CSV = OUT / "mecharm_synced16_trials_scored.csv"
H2H_CSV = OUT / "mecharm_synced16_head_to_head.csv"
SUM25 = json.loads((OUT / "mecharm_motor_summary.json").read_text("utf-8"))
SUM16 = json.loads((OUT / "mecharm_synced16_summary.json").read_text("utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df25 = pd.read_csv(LOG25)
df25["actuated"] = ~((df25["condition"] == "hold_soft_light") & (df25["g_end"] >= 75))
df16 = pd.read_csv(SYNC_CSV)
h2h = pd.read_csv(H2H_CSV)
x=pd.read_csv(OUT.parent/"extension/hardware.csv").query("method=='LOO_VK'").iloc[0]
h2h=pd.concat([h2h,pd.DataFrame([dict(method="W6 only [KRR]",macro_f1=x.F1,jam_fp=x.jam_fp)])])

fig = plt.figure(figsize=(13.6, 3.95))
gs = GridSpec(1, 3, width_ratios=[1.02, 1.02, 1.15], wspace=0.28)

# --- Panel (a): Hardware Proportional-Control Law across BOTH Physical Sessions (n=40 actuated) ---
ax = fig.add_subplot(gs[0, 0])
law = SUM25["proportional_law"]
xs = np.linspace(1345, 1465, 100)
ys = np.clip(law["slope_pct_per_count"] * xs + law["intercept"], 0, 100)
ax.plot(xs, ys, "--", color="#555555", lw=1.2, zorder=1, label="Linear fit, Probe A ($R^2>0.9998$)")
ax.hlines(100.0, 1450, 1650, colors="#555555", linestyles=":", lw=1.0, zorder=1)

# Plot Session 1 (stationary, n=24) as open/filled markers & Session 2 (synced, n=16)
s1_empty = df25[df25["actuated"] & (df25["condition"] == "empty_free")]
s1_jam = df25[df25["actuated"] & (df25["condition"] == "empty_jam")]
s1_hold = df25[df25["actuated"] & (df25["truth"] == 1)]

s2_empty = df16[df16["condition"] == "empty_free"]
s2_jam = df16[df16["condition"] == "empty_jam"]
s2_hold = df16[df16["truth"] == 1]

ax.scatter(s1_empty["pos7_end"], s1_empty["load7_end_pct"], s=38, color="#457B9D", marker="o", edgecolor="white", lw=0.5, label="Empty free (A+B)", zorder=3)
ax.scatter(s2_empty["pos7_end"], s2_empty["load7_end_pct"], s=38, color="#457B9D", marker="o", edgecolor="white", lw=0.5, zorder=3)
ax.scatter(s1_hold["pos7_end"], s1_hold["load7_peak_abs_pct"], s=42, color="#2A9D8F", marker="s", edgecolor="white", lw=0.5, label="Held rigid/soft (A+B)", zorder=3)
ax.scatter(s2_hold["pos7_end"], s2_hold["load7_end_pct"], s=42, color="#2A9D8F", marker="s", edgecolor="white", lw=0.5, zorder=3)
ax.scatter(s1_jam["pos7_end"], s1_jam["load7_peak_abs_pct"], s=65, color="#D62828", marker="^", edgecolor="white", lw=0.6, label="Empty mech. jam (A+B)", zorder=4)
ax.scatter(s2_jam["pos7_end"], s2_jam["load7_end_pct"], s=65, color="#D62828", marker="^", edgecolor="white", lw=0.6, zorder=4)

ax.annotate(
    "Probe A matched-width overlap\n(g=13, all 10 MWU p>0.06)",
    xy=(1421, 77.5), xytext=(1450, 48),
    fontsize=6.6, color="#8A1C1C",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor="#D62828", lw=0.7),
    arrowprops=dict(arrowstyle="->", color="#D62828", lw=0.95),
)
ax.annotate(
    "Probe B side-jam\n(g=42, 100% load)",
    xy=(1632, 99.0), xytext=(1525, 81),
    fontsize=6.6, color="#8A1C1C",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#D62828", lw=0.7),
    arrowprops=dict(arrowstyle="->", color="#D62828", lw=0.95),
)
ax.set_xlim(1340, 1655)
ax.set_ylim(18, 109)
ax.set_xlabel("Gripper 12-bit encoder pos7 (STS3215 ID 7)")
ax.set_ylabel("Gripper PWM torque load (%)")
ax.set_title("(a) Gripper Load Tracks Encoder\nPosition Across Both Probes (n=40)", pad=6)
ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")
ax.grid(True, linestyle=":", alpha=0.45)

# --- Panel (b): Synchronized 16-Trial W6-Rad Score Separation (AUROC = 1.000, 0/4 Jam FP) ---
ax = fig.add_subplot(gs[0, 1])
cal = SUM16["cal"]
tau_rad = cal["tau_rad"]
cond_order = ["empty_free", "empty_jam", "hold_rigid", "hold_soft_light"]
cond_lbls = ["Empty\nfree\n(g=4)", "Empty\nmech. jam\n(g=42)", "Held\nrigid\n(g=7–21)", "Held\nsoft/light\n(g=13–15)"]
cond_cols = ["#457B9D", "#D62828", "#E69F00", "#2A9D8F"]
rng = np.random.default_rng(11)

for idx, (c, col) in enumerate(zip(cond_order, cond_cols)):
    sub_c = df16[df16["condition"] == c]
    jx = rng.uniform(-0.14, 0.14, size=len(sub_c))
    ax.scatter(np.full(len(sub_c), idx) + jx, sub_c["w6_score"], s=58, color=col, edgecolor="#111111", lw=0.65, zorder=4)

ax.axhline(0.0, color="#888888", ls=":", lw=1.0, label="Raw cutoff ($\\tau=0$)")
ax.axhline(tau_rad, color="#1D3557", ls="--", lw=1.5, label=f"Replay, 5 anchors $\\tau_{{\\mathrm{{rad}}}}$={tau_rad:+.3f}")
ax.axhspan(0.1255, 0.1604, color="#E8F5E9", alpha=0.85, zorder=1)
ax.text(1.5, 0.143, "Score ordering (AUROC = 1.000)", ha="center", va="center", fontsize=6.6, color="#1B5E20", fontweight="bold")
ax.text(1.0, 0.030, "4/4 jams\nrejected\n(0 FP)", ha="center", va="center", fontsize=6.5, color="#8A1C1C",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF5F5", edgecolor="#D62828", lw=0.65))
ax.set_xticks(range(4))
ax.set_xticklabels(cond_lbls, fontsize=7.1)
ax.set_ylim(-0.02, 0.50)
ax.set_ylabel("Frozen W6 visual score")
ax.set_title("(b) Synced 16-Trial Vision Scores\n(no target positives used for calibration)", pad=6)
ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")
ax.grid(axis="y", linestyle=":", alpha=0.45)

# --- Panel (c): Head-to-Head Classification on Exact Same 16 Synchronized Trials ---
ax = fig.add_subplot(gs[0, 2])
pick_methods = [
    ("Voltage_Only_3D [KRR]", "Voltage\nonly\n(LOO)", "#B56576", "#6D3B47", False),
    ("ScalarOpening_1D [KRR]", "Opening\nKRR\n(LOO)", "#9E2A2B", "#540B0E", False),
    ("GripRBF (B1 support)", "GripRBF\n(B1)", "#E07A5F", "#9B432C", True),
    ("Mid (g >= 7, B1 support)", "Mid g≥7\n(B1)", "#F2A541", "#A66313", True),
    ("W6 only [KRR]", "W6 score\nKRR\n(LOO)", "#6D597A", "#352840", False),
    ("W6-Rad (5 empty anchors)", "W6-Rad\n(frozen,\n0 pos.)", "#2A9D8F", "#155E56", True),
    ("W6Rad_Margin + GripperElec_6D [KRR]", "W6+Grip\nElec 6D\n(LOO)", "#1D3557", "#0B192C", False),
]
vals_f1, jam_fps, x_lbls, fcs, ecs, hatches = [], [], [], [], [], []
for key, lbl, fc, ec, is_zero in pick_methods:
    row = h2h[h2h["method"] == key].iloc[0]
    vals_f1.append(row["macro_f1"])
    jam_fps.append(int(row["jam_fp"]))
    x_lbls.append(lbl)
    fcs.append(fc)
    ecs.append(ec)
    hatches.append("" if is_zero else "//")

xp = np.arange(len(pick_methods))
rects = ax.bar(xp, vals_f1, width=0.66, color=fcs, edgecolor=ecs, linewidth=0.8)
for r, h_pat, v, jfp, ec in zip(rects, hatches, vals_f1, jam_fps, ecs):
    if h_pat:
        r.set_hatch(h_pat)
        r.set_alpha(0.84)
    ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}" if v < 99.9 else "100", ha="center", va="bottom", fontsize=6.6, color=ec, fontweight="bold")
    if jfp > 0:
        ax.text(r.get_x() + r.get_width() / 2, v * 0.5, f"JamFP\n{jfp}/4", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")

ax.axhline(50, color="#888888", ls="--", lw=0.8, alpha=0.7)
ax.set_xticks(xp)
ax.set_xticklabels(x_lbls, fontsize=6.7)
ax.set_ylim(0, 114)
ax.set_yticks([0, 20, 40, 50, 60, 80, 100])
ax.set_ylabel("Macro-F1 on synced 16 trials (%)")
ax.set_title("(c) Probe B: Same 16 Closures\n(solid = 0-target-pos transfer; hatched = LOO)", pad=6)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# GridSpec fixes panel spacing.
fig.savefig(FIG_DIR / "fig_mecharm_motor_hardware.pdf", bbox_inches="tight")
print("Saved upgraded 3-panel fig_mecharm_motor_hardware.pdf cleanly!")