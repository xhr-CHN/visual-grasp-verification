from pathlib import Path
import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

import sys
import os
import run_backbone_generality as rbg

OUT = rbg.OUT
DEVICE = rbg.DEVICE


def extract_yolo11n(img_paths: list[Path]) -> np.ndarray:
    cache_file = rbg.CACHE_DIR / "yolo11n_2000_24x24.npy"
    if cache_file.exists():
        arr = np.load(cache_file)
        print(f"Loaded cached yolo11n: shape={arr.shape}", flush=True)
        return arr

    t0 = time.time()
    ym = YOLO(os.environ["YOLO_WEIGHTS"]).model.to(DEVICE).eval()
    backbone_layers = ym.model[:11]  # layers 0..10 (ends at C2PSA: 12x12x256)
    dim, img_size, bs = 256, 384, 32
    out_arr = np.empty((len(img_paths), 24, 24, dim), dtype=np.float16)

    with torch.no_grad():
        for s in range(0, len(img_paths), bs):
            batch_imgs = []
            for p in img_paths[s:s + bs]:
                im = Image.open(p).convert("RGB").resize((img_size, img_size), Image.Resampling.BICUBIC)
                # Ultralytics YOLO expects [0, 1] RGB (no ImageNet mean/std subtraction!)
                batch_imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
            x = torch.from_numpy(np.stack(batch_imgs)).to(DEVICE).permute(0, 3, 1, 2)
            y = x
            for layer in backbone_layers:
                y = layer(y)  # (B, 256, 12, 12)
            y = F.interpolate(y, size=(24, 24), mode="bilinear", align_corners=False)
            out_arr[s:s + bs] = y.permute(0, 2, 3, 1).contiguous().float().cpu().numpy().astype(np.float16)

    np.save(cache_file, out_arr)
    del ym
    torch.cuda.empty_cache()
    print(f"Extracted yolo11n: shape={out_arr.shape} in {time.time()-t0:.1f}s", flush=True)
    return out_arr


def main():
    meta = rbg.load_2000_metadata()
    y, q, jobs = meta["y"], meta["q"], meta["jobs"]
    jobs_16 = [j for j in jobs if j[2] == 16]
    jobs_80 = [j for j in jobs if j[2] == 80]
    seed_map = {7: 0, 17: 1, 27: 2}

    base_cells = rbg.cells_t(torch.as_tensor(meta["base_w"], device=DEVICE, dtype=torch.float32))
    mu0 = base_cells.mean(dim=2, keepdim=True) / base_cells.mean(dim=(1, 2), keepdim=True)
    grid = np.arange(36).reshape(6, 6)
    top_mask = torch.as_tensor(np.isin(np.arange(36), grid[0]), device=DEVICE, dtype=torch.float32)[None, :, None]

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
        return rbg.cells_t(gmap)

    fixed_h = rbg.cells_t(torch.as_tensor(meta["h_maps_q"], device=DEVICE, dtype=torch.float32)) - coef * gap_cells(Q_t)
    levels = torch.linspace(0.0, 1.0, 21, device=DEVICE)

    bb = "yolo11n"
    print(f"\n================ BACKBONE: {bb} ================", flush=True)
    arr = extract_yolo11n(meta["img_paths"])
    D = arr.shape[-1]
    tok_c_cpu = rbg.cells_t(torch.from_numpy(arr))

    def pool_desc(name: str, a_t: torch.Tensor):
        if name == "J1":
            out_h = torch.empty((2000, D), device=DEVICE, dtype=torch.float32)
            for s in range(0, 2000, 250):
                out_h[s:s + 250] = tok_c_cpu[s:s + 250].to(DEVICE, dtype=torch.float32).mean(dim=(1, 2))
            return rbg.unit(out_h), None
        elif name == "J6":
            out_h = torch.empty((2000, 36, D), device=DEVICE, dtype=torch.float32)
            for s in range(0, 2000, 250):
                out_h[s:s + 250] = tok_c_cpu[s:s + 250].to(DEVICE, dtype=torch.float32).mean(dim=2)
            return rbg.unit(out_h.reshape(2000, -1)), out_h.norm(dim=-1).cpu().numpy()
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
        return rbg.unit(out_h.reshape(2000, -1)), out_h.norm(dim=-1).cpu().numpy()

    spatial_rows, shortcut_rows = [], []
    X_j1, _ = pool_desc("J1", Q_t)
    X_j6, _ = pool_desc("J6", Q_t)
    X_w6, _ = pool_desc("W6", Q_t)
    j6_cells = X_j6.reshape(2000, 36, D)
    w6_cells = X_w6.reshape(2000, 36, D)

    for b_lbl, jlist in [(16, jobs_16), (80, jobs_80)]:
        def run_static(X_mat):
            sc = np.zeros((3, 2000), dtype=np.float32)
            for tr, te, _, seed, _, _ in jlist:
                sc[seed_map[seed], te] = rbg.pred_krr(X_mat[te], rbg.fit_krr(X_mat[tr], y[tr])).cpu().numpy()
            return rbg.eval_oof_macro_f1(sc, y)

        f1_j1 = run_static(X_j1)
        f1_j6 = run_static(X_j6)
        f1_w6 = run_static(X_w6)
        sk_f1s, sh_f1s = [], []
        for rep in range(3):
            rng = np.random.default_rng(17601 + rep)
            proj = torch.zeros((2000, D), device=DEVICE, dtype=torch.float32)
            for j_idx in range(36):
                perm = torch.as_tensor(rng.permutation(D), device=DEVICE)
                sgn = torch.as_tensor(rng.choice([-1.0, 1.0], D).astype(np.float32), device=DEVICE)
                proj += j6_cells[:, j_idx, perm] * sgn
            sk_f1s.append(run_static(rbg.unit(proj / 6.0)))

            rng_sh = np.random.default_rng(29901 + rep)
            sh_mat = torch.empty_like(w6_cells)
            for img_i in range(2000):
                sh_mat[img_i] = w6_cells[img_i, rng_sh.permutation(36)]
            sh_f1s.append(run_static(rbg.unit(sh_mat.reshape(2000, -1))))

        spatial_rows.append(dict(
            backbone=bb, dim=D, budget=b_lbl,
            J1=round(f1_j1, 2), J6_sketch=round(float(np.mean(sk_f1s)), 2),
            sketch_gain_over_J1=round(float(np.mean(sk_f1s)) - f1_j1, 2),
            J6=round(f1_j6, 2), W6=round(f1_w6, 2),
            W6_indep_shuf=round(float(np.mean(sh_f1s)), 2),
            shuf_drop=round(f1_w6 - float(np.mean(sh_f1s)), 2),
        ))
        print(f"  [Spatial b={b_lbl}] J1={f1_j1:.2f} | J6_sketch={np.mean(sk_f1s):.2f} (+{np.mean(sk_f1s)-f1_j1:.2f}) | J6={f1_j6:.2f} | W6={f1_w6:.2f} | Shuf={np.mean(sh_f1s):.2f} (-{f1_w6-np.mean(sh_f1s):.2f})", flush=True)

    for name in ["W6", "W6_bm", "TopStripRev", "TopRev_pc", "Top_bm", "H", "H_bm", "W6_JKG"]:
        if name == "W6_JKG":
            for b_lbl, jlist in [(16, jobs_16), (80, jobs_80)]:
                sc = np.zeros((3, 2000), dtype=np.float32)
                for tr, te, _, seed, _, _ in jlist:
                    sc[seed_map[seed], te] = rbg.fit_pred_jkg(X_w6[tr], X_w6[te], q[tr], q[te], y[tr]).cpu().numpy()
                shortcut_rows.append(dict(backbone=bb, method=name, budget=b_lbl, macro_f1=round(rbg.eval_oof_macro_f1(sc, y), 2), r2_post_l2=None, flip_full_pct=None, flip_local_pct=None))
            continue

        X_nat, norms = pool_desc(name, Q_t)
        sweep_descs_cpu = None if name in ("W6", "W6_bm") else [pool_desc(name, torch.full_like(Q_t, float(lv)))[0].cpu().half() for lv in levels]
        for b_lbl, jlist in [(16, jobs_16), (80, jobs_80)]:
            oof = np.zeros((3, 2000), dtype=np.float32)
            models = []
            for tr, te, _, seed, _, _ in jlist:
                mdl = rbg.fit_krr(X_nat[tr], y[tr])
                models.append(mdl)
                oof[seed_map[seed], te] = rbg.pred_krr(X_nat[te], mdl).cpu().numpy()
            f1_val = rbg.eval_oof_macro_f1(oof, y)
            r2_val = rbg.ridge_r2_post_l2(norms, q, jlist)
            if sweep_descs_cpu is None:
                ff_pct, fl_pct = 0.0, 0.0
            else:
                fl_full = np.zeros((3, 2000), dtype=bool)
                fl_loc = np.zeros((3, 2000), dtype=bool)
                for idx_j, (tr, te, _, seed, _, _) in enumerate(jlist):
                    s_i = seed_map[seed]
                    base_p = oof[s_i, te] >= 0
                    sw_p = np.empty((21, len(te)), dtype=bool)
                    for li in range(21):
                        sw_p[li] = (rbg.pred_krr(sweep_descs_cpu[li][te].to(DEVICE, dtype=torch.float32), models[idx_j]).cpu().numpy() >= 0)
                    diff = sw_p != base_p[None, :]
                    fl_full[s_i, te] = diff.any(axis=0)
                    loc_m = np.abs(levels.cpu().numpy()[:, None] - q[te][None, :]) <= 0.10001
                    fl_loc[s_i, te] = (diff & loc_m).any(axis=0)
                ff_pct, fl_pct = 100.0 * float(fl_full.mean()), 100.0 * float(fl_loc.mean())
            shortcut_rows.append(dict(backbone=bb, method=name, budget=b_lbl, macro_f1=round(f1_val, 2), r2_post_l2=round(r2_val, 4), flip_full_pct=round(ff_pct, 2), flip_local_pct=round(fl_pct, 2)))
            if b_lbl == 16:
                print(f"  [Shortcut b=16 {name:11s}] F1={f1_val:.2f}% | postL2_R2={r2_val:.4f} | full_flip={ff_pct:.2f}% | loc_flip={fl_pct:.2f}%", flush=True)
        del X_nat, sweep_descs_cpu
        torch.cuda.empty_cache()

    del X_j1, X_j6, X_w6, j6_cells, w6_cells
    torch.cuda.empty_cache()
    learnable_rows = rbg.run_learnable_attn_benchmark(bb, tok_c_cpu, base_cells, y, q, jobs_80, jobs_16)

    # Save standalone yolo11n json AND merge cleanly into the 5-backbone CSVs (idempotent!)
    def merge_csv(fname, new_rows):
        p = OUT / fname
        old = []
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                old = [r for r in csv.DictReader(f) if r["backbone"] != bb]
        rbg.write_csv(p, old + new_rows)

    merge_csv("spatial_generality.csv", spatial_rows)
    merge_csv("shortcut_bm_generality.csv", shortcut_rows)
    merge_csv("learnable_attn_bm.csv", learnable_rows)
    (OUT / "yolo11n_summary.json").write_text(json.dumps(dict(spatial=spatial_rows, shortcut=shortcut_rows, learnable_attn=learnable_rows), indent=2), encoding="utf-8")
    print("\nYOLO11N 5TH-BACKBONE BENCHMARK COMPLETE & MERGED!", flush=True)


if __name__ == "__main__":
    main()
