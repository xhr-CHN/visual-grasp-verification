"""Publication-grade figure for Track A: Cross-Architecture Open-Source Vision Generality
(V-JEPA 2.1, DINOv2 ViT-B/14, ResNet-50, ConvNeXt-Tiny) + Drop-in _bm in KRR & Learnable Neural Attention.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "generality"
FIG_DIR = Path(__file__).resolve().parent / "figure_output"
FIG_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.1,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

sp = pd.read_csv(OUT / "spatial_generality.csv")
sc = pd.read_csv(OUT / "shortcut_bm_generality.csv")
la = pd.read_csv(OUT / "learnable_attn_bm.csv")

bbs = ["vjepa21", "dinov2_vitb14", "resnet50_l3", "convnext_tiny", "yolo11n"]
bb_labels = ["V-JEPA 2.1\n(Video ViT)", "DINOv2-B\n(Img ViT)", "ResNet-50\n(CNN)", "ConvNeXt-T\n(Mod. Conv)", "YOLO11n\n(Detector)"]
x = np.arange(len(bbs))

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.95), gridspec_kw={"width_ratios": [1.12, 1.00, 1.10]})

# --- Panel (a): Spatial Correspondence Generality (80-label Macro-F1 across 4 architectures) ---
ax = axes[0]
sp80 = sp[sp["budget"] == 80].set_index("backbone").loc[bbs]
w = 0.205
bars = [
    ("W6_indep_shuf", "W6 Indep. Shuf", "#C85A53", "#7F2B26"),
    ("J1", "Global J1 (d-dim)", "#8D99AE", "#4A5568"),
    ("J6_sketch", "J6 Sketch (d-dim)", "#5FA8D3", "#1D5B79"),
    ("W6", "Aligned W6", "#2A9D8F", "#155E56"),
]
offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
for (col, lbl, fc, ec), off in zip(bars, offsets):
    vals = sp80[col].values
    rects = ax.bar(x + off, vals, w * 0.92, color=fc, edgecolor=ec, linewidth=0.65, label=lbl)
    for r, v in zip(rects, vals):
        if col == "J6_sketch":
            ax.text(r.get_x() + r.get_width() / 2, v - 1.8, f"{v:.1f}", ha="center", va="top", fontsize=6.0, color="white", fontweight="bold", rotation=90)
        else:
            ax.text(r.get_x() + r.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, color=ec, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(bb_labels, fontsize=7.0)
ax.set_ylim(40, 114)
ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
ax.set_ylabel("Macro-F1 at 80 labels (%)")
ax.set_title("(a) Aligned Spatial Pooling Across\n5 Open-Source Vision Families", pad=6)
ax.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", ncol=2, fontsize=6.9)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# --- Panel (b): KRR Amplitude Shortcut & Drop-in _bm (16-label Fixed-Image Full Flip Rate %) ---
ax = axes[1]
sc16 = sc[sc["budget"] == 16]
w2 = 0.205
krr_series = [
    ("TopStripRev", "TopStripRev (Global)", "#D55E00", "#8A3B00"),
    ("Top_bm", "Top + Drop-in _bm", "#009E73", "#005F45"),
    ("H", "Gap H (Global)", "#E69F00", "#9A6800"),
    ("H_bm", "Gap H + Drop-in _bm", "#0072B2", "#00446B"),
]
for (mname, lbl, fc, ec), off in zip(krr_series, offsets):
    vals = [sc16[(sc16["backbone"] == b) & (sc16["method"] == mname)]["flip_full_pct"].iloc[0] for b in bbs]
    rects = ax.bar(x + off, vals, w2 * 0.92, color=fc, edgecolor=ec, linewidth=0.65, label=lbl)
    for r, v in zip(rects, vals):
        txt = "0" if v == 0 else (f"{v:.1f}" if v >= 1.0 else f"{v:.2f}")
        ax.text(r.get_x() + r.get_width() / 2, v + 0.8, txt, ha="center", va="bottom", fontsize=6.1, color=ec, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(bb_labels, fontsize=7.0)
ax.set_ylim(0, 62)
ax.set_ylabel("Fixed-image decision flip rate (%)")
ax.set_title("(b) KRR State Sensitivity\nvia Drop-in _bm (16 labels)", pad=6)
ax.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", ncol=2, fontsize=6.7)
ax.grid(axis="y", linestyle=":", alpha=0.45)

# --- Panel (c): Learnable Neural Attention Heads (MLP-Cell & Token Cross-Attn, b=80 Full Flip Rate %) ---
ax = axes[2]
la80 = la[la["budget"] == 80]
nn_series = [
    ("mlp_cell", "additive", "MLP-Cell (Global)", "#C0392B", "#7B241C"),
    ("mlp_cell", "bm", "MLP-Cell + Drop-in _bm", "#27AE60", "#196F3D"),
    ("cross_attn", "additive", "Cross-Attn (Global)", "#8E44AD", "#5B2C6F"),
    ("cross_attn", "bm", "Cross-Attn + Drop-in _bm", "#2980B9", "#1B4F72"),
]
for (arch, mode, lbl, fc, ec), off in zip(nn_series, offsets):
    vals = [la80[(la80["backbone"] == b) & (la80["arch"] == arch) & (la80["mode"] == mode)]["flip_full_pct"].iloc[0] for b in bbs]
    rects = ax.bar(x + off, vals, w2 * 0.92, color=fc, edgecolor=ec, linewidth=0.65, label=lbl)
    for r, v in zip(rects, vals):
        txt = f"{v:.1f}" if v >= 1.0 else f"{v:.2f}"
        ax.text(r.get_x() + r.get_width() / 2, v + 0.9, txt, ha="center", va="bottom", fontsize=6.0, color=ec, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(bb_labels, fontsize=7.0)
ax.set_ylim(0, 80)
ax.set_ylabel("Fixed-image decision flip rate (%)")
ax.set_title("(c) Drop-in _bm in Learnable Neural\nState-Attention Heads (80 labels)", pad=6)
ax.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", ncol=2, fontsize=6.6)
ax.grid(axis="y", linestyle=":", alpha=0.45)

plt.tight_layout(w_pad=1.5)
fig.savefig(FIG_DIR / "fig_vision_generality_bm.pdf", bbox_inches="tight")
print("Saved fig_vision_generality_bm.pdf cleanly!")