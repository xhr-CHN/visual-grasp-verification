import os
from pathlib import Path
import csv
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from PIL import Image

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

OUT=Path(__file__).resolve().parent
CACHE_DIR=Path(os.environ.get("CACHE",OUT/"token_cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return 50.0 * (f1s[0] + f1s[1])


def load_2000_metadata():
    d = np.load(Path(os.environ.get("META",OUT/"dev2000_prep.npz")), allow_pickle=False)
    ids = [str(x) for x in d["ids"]]
    y = d["y"].astype(np.int64)
    ep = np.array([str(x) for x in d["ep"]])
    q = d["q"].astype(np.float32)
    img_paths = [Path(str(x)) for x in d["img_paths"]]


    sp_sample = d["sp_sample"].astype(np.int64)
    sp_budget = d["sp_budget"].astype(np.int64)
    sp_seed = d["sp_seed"].astype(np.int64)
    sp_fold = d["sp_fold"].astype(np.int64)
    sp_role = np.array([str(x) for x in d["sp_role"]])

    jobs = []
    for off in (0, 1000):
        for b in (20, 100):
            for seed in (7, 17, 27):
                for fold in range(5):
                    mask_j = (
                        (sp_budget == b)
                        & (sp_seed == seed)
                        & (sp_fold == fold)
                        & ((sp_sample // 1000) == (off // 1000))
                    )
                    tr = sp_sample[mask_j & (sp_role == "train")]
                    te = sp_sample[mask_j & (sp_role == "test")]
                    assert len(tr) == (b * 4 // 5) and len(te) == 200
                    assert not (set(ep[tr]) & set(ep[te]))
                    jobs.append((tr, te, b * 4 // 5, seed, fold, off // 1000))

    return dict(
        ids=ids, y=y, ep=ep, q=q, jobs=jobs, img_paths=img_paths,
        base_w=d["base_w"].astype(np.float32),
        meta=d["meta"].astype(np.float32),
        h_maps_q=d["h_maps_q"].astype(np.float32),
        grid_x=d["grid_x"].astype(np.float32),
        grid_y=d["grid_y"].astype(np.float32),
    )


def cells_np(a: np.ndarray) -> np.ndarray:
    """(N, 24, 24, ...) -> (N, 36, 16, ...)."""
    rem = a.shape[3:]
    return a.reshape(a.shape[0], 6, 4, 6, 4, *rem).transpose(0, 1, 3, 2, 4, *range(5, 5 + len(rem))).reshape(a.shape[0], 36, 16, *rem)


def cells_t(a: torch.Tensor) -> torch.Tensor:
    rem = a.shape[3:]
    return a.reshape(a.shape[0], 6, 4, 6, 4, *rem).transpose(2, 3).reshape(a.shape[0], 36, 16, *rem)


def load_or_extract_tokens(backbone,img_paths):
    return np.load(CACHE_DIR/f"{backbone}_2000_24x24.npy")

def unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def krr_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    u = a @ b.T
    return 0.65 * u + 0.35 * torch.exp(-1.5 * (1.0 - u.clamp(-1.0, 1.0)))


def fit_krr(x_tr: torch.Tensor, y_tr: np.ndarray):
    mu = x_tr.mean(0)
    z = unit(x_tr - mu)
    K = krr_kernel(z, z)
    n = len(y_tr)
    counts = np.bincount(y_tr, minlength=2)
    lam = torch.as_tensor(counts[y_tr] * (0.24 / n), device=DEVICE, dtype=torch.float64)
    A = K.double() + torch.diag(lam)
    y_t = torch.as_tensor(2 * y_tr - 1, device=DEVICE, dtype=torch.float64)
    rhs = torch.stack([y_t, torch.ones_like(y_t)], dim=1)
    ab = torch.linalg.solve(A, rhs)
    beta = ab[:, 0].sum() / ab[:, 1].sum()
    alpha = (ab[:, 0] - beta * ab[:, 1]).float()
    return mu, z, alpha, beta.float()


def pred_krr(x_te: torch.Tensor, model):
    mu, z, alpha, beta = model
    v = unit(x_te - mu)
    return krr_kernel(v, z) @ alpha + beta


def fit_pred_jkg(x_tr: torch.Tensor, x_te: torch.Tensor, q_tr: np.ndarray, q_te: np.ndarray, y_tr: np.ndarray):
    mu = x_tr.mean(0)
    z_tr = unit(x_tr - mu)
    z_te = unit(x_te - mu)
    Kv_tr = krr_kernel(z_tr, z_tr)
    Kv_te = krr_kernel(z_te, z_tr)

    q_mu = float(q_tr.mean())
    q_sd = max(float(q_tr.std()), 1e-3)
    gt_tr = torch.as_tensor((q_tr - q_mu) / q_sd, device=DEVICE, dtype=torch.float32)
    gt_te = torch.as_tensor((q_te - q_mu) / q_sd, device=DEVICE, dtype=torch.float32)
    Kg_tr = torch.exp(-0.5 * (gt_tr[:, None] - gt_tr[None, :]) ** 2)
    Kg_te = torch.exp(-0.5 * (gt_te[:, None] - gt_tr[None, :]) ** 2)

    K_tr = 0.8 * Kv_tr + 0.2 * Kg_tr
    K_te = 0.8 * Kv_te + 0.2 * Kg_te
    n = len(y_tr)
    counts = np.bincount(y_tr, minlength=2)
    lam = torch.as_tensor(counts[y_tr] * (0.24 / n), device=DEVICE, dtype=torch.float64)
    A = K_tr.double() + torch.diag(lam)
    y_t = torch.as_tensor(2 * y_tr - 1, device=DEVICE, dtype=torch.float64)
    ab = torch.linalg.solve(A, torch.stack([y_t, torch.ones_like(y_t)], dim=1))
    beta = ab[:, 0].sum() / ab[:, 1].sum()
    alpha = (ab[:, 0] - beta * ab[:, 1]).float()
    return K_te @ alpha + beta.float()


def eval_oof_macro_f1(scores_by_seed: np.ndarray, y: np.ndarray) -> float:
    """scores_by_seed: (3, 2000). Pooled macro-F1 per seed, averaged over 3 seeds."""
    return float(np.mean([macro_f1(y, (scores_by_seed[s] >= 0).astype(int)) for s in range(3)]))


def ridge_r2_post_l2(cell_norms: np.ndarray, q: np.ndarray, jobs_b: list) -> float:
    """Out-of-fold R^2 predicting opening q from globally L2-normalized 36-cell norms."""
    # cell_norms: (2000, 36)
    N_norm = cell_norms / np.maximum(np.linalg.norm(cell_norms, axis=1, keepdims=True), 1e-8)
    preds = np.zeros((3, 2000), dtype=np.float64)
    seed_map = {7: 0, 17: 1, 27: 2}
    for tr, te, _, seed, _, _ in jobs_b:
        Xtr, Xte = N_norm[tr], N_norm[te]
        mu = Xtr.mean(0)
        sd = np.maximum(Xtr.std(0), 1e-6)
        Ztr = (Xtr - mu) / sd
        Zte = (Xte - mu) / sd
        ytr = q[tr]
        ym = ytr.mean()
        w = np.linalg.solve(Ztr.T @ Ztr + np.eye(36), Ztr.T @ (ytr - ym))
        preds[seed_map[seed], te] = np.clip(Zte @ w + ym, 0.0, 1.0)
    r2s = []
    for s in range(3):
        ss_res = float(((q - preds[s]) ** 2).sum())
        ss_tot = float(((q - q.mean()) ** 2).sum())
        r2s.append(1.0 - ss_res / ss_tot)
    return float(np.mean(r2s))


class LearnableStateAttnHead(nn.Module):
    """Learnable state-conditioned spatial attention classifier with optional drop-in _bm pooling.

    Supports two neural attention architectures:
      arch='mlp_cell'   : MLP maps opening q -> 36 additive spatial cell weights gamma(q) >= 0.
      arch='cross_attn' : Token-level state-query cross-attention (FocusPool-style), where a
                          learned state query u(q) attends to every patch key K(x_{j,t}) across
                          the 24x24 spatial map via scaled dot-product + softplus gating.
    Both support:
      mode='additive' : image-wide global-mean weight norm (allows direct amplitude shortcut)
      mode='bm'       : drop-in Base-Mass-Decoupled pooling preserving static foreground mass mu_j^(0)
    """
    def __init__(self, dim: int, mode: str = "additive", arch: str = "mlp_cell"):
        super().__init__()
        self.mode = mode
        self.arch = arch
        if arch == "mlp_cell":
            self.state_mlp = nn.Sequential(
                nn.Linear(1, 32),
                nn.Tanh(),
                nn.Linear(32, 36),
            )
        elif arch == "cross_attn":
            self.q_proj = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32))
            self.k_proj = nn.Linear(dim, 32, bias=False)
            self.cell_bias = nn.Parameter(torch.zeros(1, 36, 1))
        else:
            raise ValueError(arch)
        self.proj = nn.Linear(dim, 32, bias=False)
        self.head = nn.Linear(36 * 32, 1)

    def pool_cells(self, tok_cells: torch.Tensor, base_w_cells: torch.Tensor, q_in: torch.Tensor) -> torch.Tensor:
        # tok_cells: (B, 36, 16, D), base_w_cells: (B, 36, 16), q_in: (B, 1)
        if self.arch == "mlp_cell":
            delta = F.softplus(self.state_mlp(q_in)).unsqueeze(-1)  # (B, 36, 1)
        else:
            u = self.q_proj(q_in)  # (B, 32)
            k = self.k_proj(tok_cells)  # (B, 36, 16, 32)
            logits = (k * u[:, None, None, :]).sum(dim=-1) / (32.0 ** 0.5) + self.cell_bias
            delta = F.softplus(logits)  # (B, 36, 16) token-level cross-attention weights
        w = base_w_cells + delta  # (B, 36, 16)
        if self.mode == "additive":
            w_norm = w / w.mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            h = (w_norm.unsqueeze(-1) * tok_cells).mean(dim=2)  # (B, 36, D)
        elif self.mode == "bm":
            # Drop-in Base-Mass-Decoupled Pooling (Proposition 3):
            # mu_j^(0) = mean_cell(w_base) / mean_global(w_base), strictly q-independent!
            mu0 = base_w_cells.mean(dim=2) / base_w_cells.mean(dim=(1, 2), keepdim=True).squeeze(-1).clamp_min(1e-6)  # (B, 36)
            h_pc = (w.unsqueeze(-1) * tok_cells).sum(dim=2) / w.sum(dim=2, keepdim=True).clamp_min(1e-6)  # (B, 36, D)
            h = mu0.unsqueeze(-1) * h_pc
        else:
            raise ValueError(self.mode)
        return F.normalize(h.reshape(h.shape[0], -1), dim=-1)

    def forward(self, tok_cells: torch.Tensor, base_w_cells: torch.Tensor, q_in: torch.Tensor) -> torch.Tensor:
        h_flat = self.pool_cells(tok_cells, base_w_cells, q_in)  # (B, 36*D)
        h_cells = h_flat.reshape(h_flat.shape[0], 36, -1)
        z = self.proj(h_cells).reshape(h_flat.shape[0], -1)
        return self.head(z).squeeze(-1)


def run_learnable_attn_benchmark(backbone: str, tok_cells_cpu: torch.Tensor, base_w_cells: torch.Tensor, y: np.ndarray, q: np.ndarray, jobs_80: list, jobs_16: list):
    """Train & audit learnable MLP-cell & Token Cross-Attention heads (additive vs. drop-in _bm).
    Keeps tok_cells on CPU in float16 and streams only the tiny split batches (16/80/200) to GPU (< 0.5 GB VRAM!)."""
    results = []
    q_t = torch.as_tensor(q, device=DEVICE, dtype=torch.float32).unsqueeze(-1)
    levels = torch.linspace(0.0, 1.0, 21, device=DEVICE)
    seed_map = {7: 0, 17: 1, 27: 2}
    dim = tok_cells_cpu.shape[-1]

    for arch in ("mlp_cell", "cross_attn"):
        for budget_lbl, job_list in [(16, jobs_16), (80, jobs_80)]:
            for mode in ("additive", "bm", "paired"):
                t0 = time.time()
                oof_scores = np.zeros((3, 2000), dtype=np.float32)
                flip_full = np.zeros((3, 2000), dtype=bool)
                flip_local = np.zeros((3, 2000), dtype=bool)
                for tr, te, _, seed, fold, ds_idx in job_list:
                    torch.manual_seed(10000 + seed * 100 + fold * 10 + ds_idx + (0 if mode != "bm" else 1) + (0 if arch == "mlp_cell" else 50))
                    model = LearnableStateAttnHead(dim=dim, mode=("bm" if mode=="paired" else mode), arch=arch).to(DEVICE)
                    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
                    x_tr = tok_cells_cpu[tr].to(DEVICE, dtype=torch.float32)
                    w_tr = base_w_cells[tr]
                    q_tr = q_t[tr]
                    y_tr = torch.as_tensor(y[tr], device=DEVICE, dtype=torch.float32)
                    pos = float((y[tr] == 1).sum())
                    neg = float((y[tr] == 0).sum())
                    pw = torch.tensor([neg / max(pos, 1.0)], device=DEVICE)
                    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

                    model.train()
                    for _ in range(45):
                        opt.zero_grad()
                        logits = model(x_tr, w_tr, q_tr)
                        loss = loss_fn(logits, y_tr)
                        loss.backward()
                        opt.step()

                    model.eval()
                    with torch.no_grad():
                        x_te = tok_cells_cpu[te].to(DEVICE, dtype=torch.float32)
                        w_te = base_w_cells[te]
                        q_te = q_t[te]
                        base_log = model(x_te, w_te, q_te)
                        base_pred = (base_log >= 0).cpu().numpy()
                        s_idx = seed_map[seed]
                        oof_scores[s_idx, te] = base_log.cpu().numpy()

                        sweep_preds = np.empty((21, len(te)), dtype=bool)
                        for li, lv in enumerate(levels):
                            ql = torch.full_like(q_te, float(lv))
                            sweep_preds[li] = (model(x_te, w_te, ql) >= 0).cpu().numpy()
                        diff = sweep_preds != base_pred[None, :]
                        flip_full[s_idx, te] = diff.any(axis=0)
                        local_mask = np.abs(levels.cpu().numpy()[:, None] - q[te][None, :]) <= 0.10001
                        flip_local[s_idx, te] = (diff & local_mask).any(axis=0)
                    del x_tr, x_te, model, opt

                np.savez_compressed(OUT/f"{backbone}_{arch}_{budget_lbl}_{mode}.npz",score=oof_scores,flip=flip_full,local=flip_local)
                f1_val = eval_oof_macro_f1(oof_scores, y)
                results.append(dict(
                    backbone=backbone,
                    arch=arch,
                    budget=budget_lbl,
                    mode=mode,
                    macro_f1=round(f1_val, 2),
                    flip_full_pct=round(100.0 * float(flip_full.mean()), 2),
                    flip_local_pct=round(100.0 * float(flip_local.mean()), 2),
                ))
                print(f"  [Learnable {arch:10s} {backbone:13s} b={budget_lbl:2d} {mode:8s}] F1={f1_val:.2f}% | full_flip={100*flip_full.mean():.2f}% | loc_flip={100*flip_local.mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)
    return results


def main():
    meta = load_2000_metadata()
    y, q, jobs = meta["y"], meta["q"], meta["jobs"]
    jobs_16 = [j for j in jobs if j[2] == 16]
    jobs_80 = [j for j in jobs if j[2] == 80]
    seed_map = {7: 0, 17: 1, 27: 2}

    # Precompute exact cell-level base weights, H gap maps, and TopStrip mask on GPU
    base_cells = cells_t(torch.as_tensor(meta["base_w"], device=DEVICE, dtype=torch.float32))  # (2000, 36, 16)
    mu0 = base_cells.mean(dim=2, keepdim=True) / base_cells.mean(dim=(1, 2), keepdim=True)  # (2000, 36, 1)

    grid = np.arange(36).reshape(6, 6)
    top_mask = torch.as_tensor(np.isin(np.arange(36), grid[0]), device=DEVICE, dtype=torch.float32)[None, :, None]

    # Reconstruct exact gap(q) from packed grids for H / H_bm
    m_meta = torch.as_tensor(meta["meta"], device=DEVICE, dtype=torch.float32)
    xx = torch.as_tensor(meta["grid_x"], device=DEVICE, dtype=torch.float32)[None]
    yy = torch.as_tensor(meta["grid_y"], device=DEVICE, dtype=torch.float32)[None]
    v = torch.where(m_meta[:, 2, None, None].bool(), 24.0 - yy, yy)
    gapx = (xx - m_meta[:, 4, None, None]).abs()
    gapy = ((v - m_meta[:, 5, None, None]) / 2.2) ** 2
    scale = torch.as_tensor(np.where(np.arange(2000) >= 1000, 5.55, 4.6), device=DEVICE, dtype=torch.float32)[:, None, None]
    coef = 0.85 * m_meta[:, 3, None, None]
    Q_t = torch.as_tensor(q, device=DEVICE, dtype=torch.float32)

    def gap_cells(a_t: torch.Tensor) -> torch.Tensor:
        gmap = torch.exp(-0.5 * ((((gapx - 0.65 - scale * a_t[:, None, None]).relu() / 1.25) ** 2) + gapy))
        return cells_t(gmap)

    fixed_h = cells_t(torch.as_tensor(meta["h_maps_q"], device=DEVICE, dtype=torch.float32)) - coef * gap_cells(Q_t)
    levels = torch.linspace(0.0, 1.0, 21, device=DEVICE)

    backbones = ["vjepa21", "dinov2_vitb14", "resnet50_l3", "convnext_tiny","yolo11n"]
    spatial_rows = []
    shortcut_rows = []
    learnable_rows = []

    for bb in backbones:
        print(f"\n================ BACKBONE: {bb} ================", flush=True)
        arr = load_or_extract_tokens(bb, meta["img_paths"])
        D = arr.shape[-1]
        tok_c_cpu = cells_t(torch.from_numpy(arr))  # CPU float16: (2000, 36, 16, D)

        def pool_desc(name: str, a_t: torch.Tensor):
            # Chunked pooling on GPU so peak VRAM stays < 1.2 GB even for ResNet50 (D=1024)!
            if name == "J1":
                out_h = torch.empty((2000, D), device=DEVICE, dtype=torch.float32)
                for s in range(0, 2000, 250):
                    tc = tok_c_cpu[s:s + 250].to(DEVICE, dtype=torch.float32)
                    out_h[s:s + 250] = tc.mean(dim=(1, 2))
                return unit(out_h), None
            elif name == "J6":
                out_h = torch.empty((2000, 36, D), device=DEVICE, dtype=torch.float32)
                for s in range(0, 2000, 250):
                    tc = tok_c_cpu[s:s + 250].to(DEVICE, dtype=torch.float32)
                    out_h[s:s + 250] = tc.mean(dim=2)
                norms = out_h.norm(dim=-1).cpu().numpy()
                return unit(out_h.reshape(2000, -1)), norms
            elif name == "W6":
                w = base_cells
                w_n = w / w.mean(dim=(1, 2), keepdim=True)
            elif name == "TopStripRev":
                w = base_cells + 0.85 * (1.0 - a_t[:, None, None]) * top_mask
                w_n = w / w.mean(dim=(1, 2), keepdim=True)
            elif name == "TopRev_pc":
                w = base_cells + 0.85 * (1.0 - a_t[:, None, None]) * top_mask
                w_n = w / w.mean(dim=2, keepdim=True)
            elif name == "Top_bm":
                w = base_cells + 0.85 * (1.0 - a_t[:, None, None]) * top_mask
                w_n = mu0 * (w / w.mean(dim=2, keepdim=True))
            elif name == "H":
                w = fixed_h + coef * gap_cells(a_t)
                w_n = w / w.mean(dim=(1, 2), keepdim=True)
            elif name == "H_bm":
                w = fixed_h + coef * gap_cells(a_t)
                w_n = mu0 * (w / w.mean(dim=2, keepdim=True))
            elif name == "W6_bm":
                w = base_cells
                w_n = mu0 * (w / w.mean(dim=2, keepdim=True))
            else:
                raise ValueError(name)
            out_h = torch.empty((2000, 36, D), device=DEVICE, dtype=torch.float32)
            for s in range(0, 2000, 250):
                tc = tok_c_cpu[s:s + 250].to(DEVICE, dtype=torch.float32)
                out_h[s:s + 250] = (w_n[s:s + 250].unsqueeze(-1) * tc).mean(dim=2)
            norms = out_h.norm(dim=-1).cpu().numpy()
            return unit(out_h.reshape(2000, -1)), norms

        # --- Experiment A1: Spatial Correspondence Generality (16 & 80 labels) ---
        X_j1, _ = pool_desc("J1", Q_t)
        X_j6, _ = pool_desc("J6", Q_t)
        X_w6, _ = pool_desc("W6", Q_t)

        # Width-matched D-dim block signed-permutation sketch of J6 (3 draws)
        j6_cells = X_j6.reshape(2000, 36, D)
        w6_cells = X_w6.reshape(2000, 36, D)

        for b_lbl, jlist in [(16, jobs_16), (80, jobs_80)]:
            stack=[]
            def run_static(X_mat):
                sc = np.zeros((3, 2000), dtype=np.float32)
                for tr, te, _, seed, _, _ in jlist:
                    sc[seed_map[seed], te] = pred_krr(X_mat[te], fit_krr(X_mat[tr], y[tr])).cpu().numpy()
                stack.append(sc>=0)
                return eval_oof_macro_f1(sc, y)

            f1_j1 = run_static(X_j1)
            f1_j6 = run_static(X_j6)
            f1_w6 = run_static(X_w6)

            sk_f1s = []
            sh_f1s = []
            for rep in range(3):
                rng = np.random.default_rng(17601 + rep)
                proj = torch.zeros((2000, D), device=DEVICE, dtype=torch.float32)
                for j_idx in range(36):
                    perm = torch.as_tensor(rng.permutation(D), device=DEVICE)
                    sgn = torch.as_tensor(rng.choice([-1.0, 1.0], D).astype(np.float32), device=DEVICE)
                    proj += j6_cells[:, j_idx, perm] * sgn
                X_sk = unit(proj / 6.0)
                sk_f1s.append(run_static(X_sk))

                rng_sh = np.random.default_rng(29901 + rep)
                sh_mat = torch.empty_like(w6_cells)
                for img_i in range(2000):
                    p36 = rng_sh.permutation(36)
                    sh_mat[img_i] = w6_cells[img_i, p36]
                sh_f1s.append(run_static(unit(sh_mat.reshape(2000, -1))))

            row_a1 = dict(
                backbone=bb, dim=D, budget=b_lbl,
                J1=round(f1_j1, 2),
                J6_sketch=round(float(np.mean(sk_f1s)), 2),
                sketch_gain_over_J1=round(float(np.mean(sk_f1s)) - f1_j1, 2),
                J6=round(f1_j6, 2),
                W6=round(f1_w6, 2),
                W6_indep_shuf=round(float(np.mean(sh_f1s)), 2),
                shuf_drop=round(f1_w6 - float(np.mean(sh_f1s)), 2),
            )
            spatial_rows.append(row_a1)
            np.savez_compressed(OUT/f"{bb}_space_{b_lbl}.npz",pred=np.stack(stack))
            print(f"  [Spatial b={b_lbl}] J1={f1_j1:.2f} | J6_sketch={np.mean(sk_f1s):.2f} (+{np.mean(sk_f1s)-f1_j1:.2f}) | J6={f1_j6:.2f} | W6={f1_w6:.2f} | Shuf={np.mean(sh_f1s):.2f} (-{f1_w6-np.mean(sh_f1s):.2f})", flush=True)
        write_csv(OUT/"spatial_rebuilt.csv",spatial_rows)
        del X_j1,X_j6,X_w6,j6_cells,w6_cells
        results=run_learnable_attn_benchmark(bb,tok_c_cpu,base_cells,y,q,jobs_80,jobs_16)
        learnable_rows.extend(results)
        write_csv(OUT/"neural_rebuilt.csv",learnable_rows)
        del arr,tok_c_cpu
if __name__=="__main__": main()
