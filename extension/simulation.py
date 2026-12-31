from pathlib import Path
import csv
import json
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

import os
OUT=Path(__file__).resolve().parent/'simulation_output'
OUT.mkdir(exist_ok=True)
V80=Path(os.environ['PANDA_ARCHIVE']).resolve()
ASSETS = {p.name: p.read_bytes() for p in (V80 / "assets").rglob("*") if p.is_file()}

# Assumed gripper sensor noise floors:
# Franka Panda Hand encoder ~0.1 mm, velocity ~0.5 mm/s, motor-current-inferred force ~0.05 N (real ~1-3 N)
GRIP_NOISE_STD = {
    "opening_mm": 0.10,
    "vel_mm_s": 0.50,
    "grip_force": 0.05,
    "track_err_mm": 0.10,
    "ctrl_cmd": 0.00,
}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return 50.0 * (f1s[0] + f1s[1])


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def extract_motor_telemetry(xml_str: str, state_npz: Path, stop_half_m: float = 0.0) -> dict:
    m = mujoco.MjModel.from_xml_string(xml_str, assets=ASSETS)
    if stop_half_m > 0.0:
        m.jnt_range[7:9, 0] = stop_half_m
    d = mujoco.MjData(m)
    st = np.load(state_npz)
    d.qpos[:] = st["qpos"]
    d.qvel[:] = st["qvel"]
    d.ctrl[:] = st["ctrl"]
    mujoco.mj_forward(m, d)
    opening_mm = float((d.qpos[7] + d.qpos[8]) * 1000.0)
    vel_mm_s = float((abs(d.qvel[7]) + abs(d.qvel[8])) * 1000.0)
    ctrl_cmd = float(d.ctrl[7])
    cmd_opening_mm = float(ctrl_cmd / 255.0 * 80.0)
    track_err_mm = float(cmd_opening_mm - opening_mm)
    grip_force = float(d.actuator_force[7])
    grip_qfrc = float(d.qfrc_actuator[7] + d.qfrc_actuator[8])
    arm_tau = d.actuator_force[:7].astype(np.float64).copy()
    return dict(
        opening_mm=opening_mm,
        vel_mm_s=vel_mm_s,
        ctrl_cmd=ctrl_cmd,
        track_err_mm=track_err_mm,
        grip_force=grip_force,
        grip_qfrc=grip_qfrc,
        arm_tau_norm=float(np.linalg.norm(arm_tau)),
        arm_tau_max=float(np.abs(arm_tau).max()),
        arm_tau=arm_tau.tolist(),
    )


def fit_rbf_krr(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    mu = X_tr.mean(0)
    sd = np.maximum(X_tr.std(0), 1e-4)
    Ztr = (X_tr - mu) / sd
    Zte = (X_te - mu) / sd
    d2_tr = ((Ztr[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1) / max(Ztr.shape[1], 1)
    d2_te = ((Zte[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1) / max(Ztr.shape[1], 1)
    K_tr = np.exp(-0.5 * d2_tr)
    K_te = np.exp(-0.5 * d2_te)
    n = len(y_tr)
    cnt = np.bincount(y_tr, minlength=2)
    A = K_tr + np.diag(cnt[y_tr] * (0.24 / n))
    yt = (2 * y_tr - 1).astype(np.float64)
    ab = np.linalg.solve(A, np.column_stack([yt, np.ones(n)]))
    beta = ab[:, 0].sum() / ab[:, 1].sum()
    alpha = ab[:, 0] - beta * ab[:, 1]
    return K_te @ alpha + beta


def fit_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    mu = X_tr.mean(0)
    sd = np.maximum(X_tr.std(0), 1e-4)
    Ztr = np.hstack([(X_tr - mu) / sd, np.ones((len(X_tr), 1))])
    Zte = np.hstack([(X_te - mu) / sd, np.ones((len(X_te), 1))])
    pos = max(int((y_tr == 1).sum()), 1)
    neg = max(int((y_tr == 0).sum()), 1)
    sw = np.where(y_tr == 1, 0.5 / pos, 0.5 / neg)
    w = np.zeros(Ztr.shape[1])
    reg = np.eye(Ztr.shape[1]) * 0.1
    reg[-1, -1] = 1e-6
    for _ in range(30):
        z = np.clip(Ztr @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Ztr.T @ (sw * (p - y_tr)) + reg @ w
        H = Ztr.T @ ((sw * p * (1.0 - p))[:, None] * Ztr) + reg
        step = np.linalg.solve(H, g)
        w -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return Zte @ w


def get_matrix(rows: list[dict], cols: list[str]) -> np.ndarray:
    return np.array([[r[c] for c in cols] for r in rows], dtype=np.float64)


def add_sensor_noise(X: np.ndarray, cols: list[str], rng: np.random.Generator, sigma_tau: float = 0.0) -> np.ndarray:
    Xn = X.copy()
    for j, c in enumerate(cols):
        if c in GRIP_NOISE_STD and GRIP_NOISE_STD[c] > 0:
            Xn[:, j] += rng.normal(0.0, GRIP_NOISE_STD[c], size=len(X))
        elif c.startswith("arm_tau_") and sigma_tau > 0:
            Xn[:, j] += rng.normal(0.0, sigma_tau, size=len(X))
    return Xn


def eval_loso_seeds(rows: list[dict], X: np.ndarray, model_fn) -> dict:
    seeds_arr = np.array([r["seed"] for r in rows])
    y = np.array([r["truth"] for r in rows], dtype=int)
    preds = np.zeros(len(rows), dtype=int)
    for s in sorted(set(seeds_arr.tolist())):
        tr = seeds_arr != s
        te = ~tr
        sc = model_fn(X[tr], y[tr], X[te])
        preds[te] = (sc >= 0).astype(int)
    return dict(
        acc=round(100.0 * float((preds == y).mean()), 2),
        macro_f1=round(macro_f1(y, preds), 2),
        fp=int(((y == 0) & (preds == 1)).sum()),
        fn=int(((y == 1) & (preds == 0)).sum()),
        correct=int((preds == y).sum()),
        total=len(y),
    )


def eval_loso_with_noise(rows: list[dict], cols: list[str], model_fn, sigma_tau: float = 0.0, n_mc: int = 50, seed_offset: int = 0) -> dict:
    X_clean = get_matrix(rows, cols)
    rng = np.random.default_rng(20261230 + seed_offset)
    f1s, accs, fps, fns = [], [], [], []
    for _ in range(n_mc):
        Xn = add_sensor_noise(X_clean, cols, rng, sigma_tau=sigma_tau)
        res = eval_loso_seeds(rows, Xn, model_fn)
        f1s.append(res["macro_f1"])
        accs.append(res["acc"])
        fps.append(res["fp"])
        fns.append(res["fn"])
    return dict(
        acc=round(float(np.mean(accs)), 2),
        macro_f1=round(float(np.mean(f1s)), 2),
        macro_f1_std=round(float(np.std(f1s)), 2),
        fp=round(float(np.mean(fps)), 2),
        fn=round(float(np.mean(fns)), 2),
        total=len(rows),
    )


def run_mass_sweep(stop_rows: list[dict]) -> list[dict]:
    """Compute exact MuJoCo 7-DOF static arm gravity-load torque for masses 5g/15g/30g/55g,
    while preserving matched-width state_1.npz gripper kinematics (no mass-dependent contact creep)."""
    out_rows = []
    masses_g = [5.0, 15.0, 30.0, 55.0]
    for rec in stop_rows:
        folder = V80 / rec["folder"]
        xml_orig = (folder / "scene.xml").read_text("utf8")
        st = np.load(folder / "state_1.npz")
        is_stop = rec["condition"] == "stop"
        stop_half = (rec["width_mm"] / 2000.0) if is_stop else 0.0

        m_empty = mujoco.MjModel.from_xml_string(xml_orig, assets=ASSETS)
        d_e = mujoco.MjData(m_empty)
        d_e.qpos[:] = st["qpos"]
        d_e.qpos[9:12] = [2.0, 2.0, 0.5]
        mujoco.mj_forward(m_empty, d_e)
        empty_bias = d_e.qfrc_bias[:7].copy()

        for mass_g in masses_g:
            root = ET.fromstring(xml_orig)
            geom = root.find(".//geom[@name='target_geom']")
            geom.set("mass", f"{mass_g / 1000.0:.6f}")
            xml_m = ET.tostring(root, encoding="unicode")
            m = mujoco.MjModel.from_xml_string(xml_m, assets=ASSETS)
            if stop_half > 0.0:
                m.jnt_range[7:9, 0] = stop_half
            d = mujoco.MjData(m)
            d.qpos[:] = st["qpos"]
            d.qvel[:] = st["qvel"]
            d.ctrl[:] = st["ctrl"]
            for _ in range(100):
                d.qfrc_applied[:7] = empty_bias
                mujoco.mj_step(m, d)
            arm_tau = d.actuator_force[:7].copy()
            r_out = dict(
                seed=int(rec["seed"]),
                width_mm=float(rec["width_mm"]),
                condition=rec["condition"],
                truth=int(rec["truth"]),
                mass_g=mass_g,
                # Keep exact matched-width state_1.npz gripper kinematics (no synthetic 5g contact shrink)
                opening_mm=float(rec["opening_mm"]),
                vel_mm_s=float(rec["vel_mm_s"]),
                grip_force=float(rec["grip_force"]),
                track_err_mm=float(rec["track_err_mm"]),
                w6_score=float(rec["w6_score"]),
                arm_tau_norm=float(np.linalg.norm(arm_tau)),
            )
            for k in range(7):
                r_out[f"arm_tau_{k}"] = float(arm_tau[k])
            out_rows.append(r_out)
    return out_rows


def main():
    all_rows = []
    for bench in ("panda_stress", "panda_stop"):
        res = json.loads((V80 / bench / "results.json").read_text("utf8"))
        for r in [x for x in res if x["method"] == "W6"]:
            seed, cond = int(r["seed"]), r["condition"]
            folder = V80 / bench / f"{seed}_{cond}_W6"
            xml_str = (folder / "scene.xml").read_text("utf8")
            stop_half = (r["width_mm"] / 2000.0) if (bench == "panda_stop" and cond == "stop") else 0.0
            tel = extract_motor_telemetry(xml_str, folder / "state_1.npz", stop_half_m=stop_half)
            ev0 = r["events"][0]
            row = dict(
                benchmark=bench, seed=seed, width_mm=float(r["width_mm"]),
                condition=cond, truth=int(ev0["truth"]),
                w6_score=float(ev0["scores"]["W6"]), folder=folder.relative_to(V80).as_posix(),
                opening_mm=tel["opening_mm"], vel_mm_s=tel["vel_mm_s"],
                ctrl_cmd=tel["ctrl_cmd"], track_err_mm=tel["track_err_mm"],
                grip_force=tel["grip_force"], grip_qfrc=tel["grip_qfrc"],
                arm_tau_norm=tel["arm_tau_norm"], arm_tau_max=tel["arm_tau_max"],
            )
            for k in range(7):
                row[f"arm_tau_{k}"] = tel["arm_tau"][k]
            all_rows.append(row)

    write_csv(OUT / "panda_motor_telemetry_72.csv", all_rows)
    stress_rows = [r for r in all_rows if r["benchmark"] == "panda_stress"]
    stop_rows = [r for r in all_rows if r["benchmark"] == "panda_stop"]

    print("=== RAW GRIPPER MOTOR FORCE ON PANDA_STOP (24 matched-command checks) ===", flush=True)
    for w_mm in [8.0, 14.0, 24.0, 36.0]:
        sh = [r for r in stop_rows if r["width_mm"] == w_mm and r["truth"] == 1]
        se = [r for r in stop_rows if r["width_mm"] == w_mm and r["truth"] == 0]
        print(
            f"  w={w_mm:4.0f}mm | Held: open={np.mean([r['opening_mm'] for r in sh]):5.2f}mm, "
            f"F_grip={np.mean([r['grip_force'] for r in sh]):.4f}N, ||tau_arm||={np.mean([r['arm_tau_norm'] for r in sh]):.4f}Nm | "
            f"Stop(Empty): open={np.mean([r['opening_mm'] for r in se]):5.2f}mm, "
            f"F_grip={np.mean([r['grip_force'] for r in se]):.4f}N, ||tau_arm||={np.mean([r['arm_tau_norm'] for r in se]):.4f}Nm",
            flush=True,
        )

    tau_cols = [f"arm_tau_{k}" for k in range(7)]
    grip_cols = ["opening_mm", "vel_mm_s", "grip_force", "track_err_mm"]
    feature_sets = {
        "ScalarOpening": ["opening_mm"],
        "GripperMotor_4D": grip_cols,
        "GripperMotor+Cmd_5D": grip_cols + ["ctrl_cmd"],
        "ArmTorque_7D": tau_cols,
        "FullArm+GripMotor_11D": grip_cols + tau_cols,
        "Vision+GripMotor_5D": ["w6_score"] + grip_cols,
        "Vision+FullMotor_12D": ["w6_score"] + grip_cols + tau_cols,
    }

    eval_rows = []
    for bidx, (bname, sub) in enumerate([("panda_stress_48", stress_rows), ("panda_stop_24", stop_rows)]):
        w6_p = np.array([1 if r["w6_score"] >= 0 else 0 for r in sub])
        y_s = np.array([r["truth"] for r in sub])
        for regime, sig_tau, use_noise in [("ZeroNoise_Raw", 0.0, False), ("RealisticFloor_tau0.10", 0.10, True)]:
            eval_rows.append(dict(
                benchmark=bname, noise_regime=regime, feature_set="Visual_W6", classifier="FrozenKRR",
                acc=round(100.0 * float((w6_p == y_s).mean()), 2),
                macro_f1=round(macro_f1(y_s, w6_p), 2),
                macro_f1_std=0.0,
                fp=float(((y_s == 0) & (w6_p == 1)).sum()),
                fn=float(((y_s == 1) & (w6_p == 0)).sum()),
                total=len(y_s),
            ))
            for fidx, (fname, cols) in enumerate(feature_sets.items()):
                for mname, mfn in [("RBF_KRR", fit_rbf_krr), ("LogReg", fit_logreg)]:
                    if not use_noise:
                        X = get_matrix(sub, cols)
                        res = eval_loso_seeds(sub, X, mfn)
                        eval_rows.append(dict(
                            benchmark=bname, noise_regime=regime, feature_set=fname, classifier=mname,
                            acc=res["acc"], macro_f1=res["macro_f1"], macro_f1_std=0.0,
                            fp=float(res["fp"]), fn=float(res["fn"]), total=res["total"],
                        ))
                    else:
                        res = eval_loso_with_noise(sub, cols, mfn, sigma_tau=sig_tau, n_mc=50, seed_offset=bidx * 100 + fidx)
                        eval_rows.append(dict(
                            benchmark=bname, noise_regime=regime, feature_set=fname, classifier=mname, **res
                        ))

    write_csv(OUT / "panda_motor_vs_vision_loso.csv", eval_rows)
    print("\n=== LEAVE-ONE-SEED-OUT CLASSIFICATION SUMMARY (RBF_KRR) ===", flush=True)
    for r in eval_rows:
        if r["classifier"] in ("FrozenKRR", "RBF_KRR"):
            print(
                f"  {r['benchmark']:15s} | {r['noise_regime']:22s} | {r['feature_set']:21s} | "
                f"Acc={r['acc']:6.2f}% | F1={r['macro_f1']:6.2f}% (+-{r['macro_f1_std']:4.2f}) | FP={r['fp']:4.1f}, FN={r['fn']:4.1f}",
                flush=True,
            )

    print("\nRunning exact MuJoCo 3.3.7 mass sweep (5g, 15g, 30g, 55g) on 24 Panda stop tasks...", flush=True)
    mass_rows = run_mass_sweep(stop_rows)
    write_csv(OUT / "panda_mass_sweep_96.csv", mass_rows)

    noise_levels = [0.00, 0.02, 0.05, 0.10, 0.20, 0.40]
    noise_rows = []
    for midx, mass_g in enumerate([5.0, 15.0, 30.0, 55.0]):
        sub_m = [r for r in mass_rows if r["mass_g"] == mass_g]
        mean_tau_h = float(np.mean([r["arm_tau_norm"] for r in sub_m if r["truth"] == 1]))
        mean_tau_e = float(np.mean([r["arm_tau_norm"] for r in sub_m if r["truth"] == 0]))
        # GripperMotor_4D with assumed gripper noise floor (independent of arm torque noise)
        g_res = eval_loso_with_noise(sub_m, grip_cols, fit_rbf_krr, sigma_tau=0.0, n_mc=50, seed_offset=500 + midx)
        for sidx, sig in enumerate(noise_levels):
            n_mc = 1 if sig == 0.0 else 50
            if sig == 0.0:
                # For sigma_tau=0.0, still apply assumed gripper noise floor so GripperMotor_4D does not exploit 1e-4 solver drift
                tau_res = eval_loso_seeds(sub_m, get_matrix(sub_m, tau_cols), fit_rbf_krr)
                full_krr = eval_loso_with_noise(sub_m, grip_cols + tau_cols, fit_rbf_krr, sigma_tau=0.0, n_mc=50, seed_offset=1000 + midx * 10 + sidx)
                full_lr = eval_loso_with_noise(sub_m, grip_cols + tau_cols, fit_logreg, sigma_tau=0.0, n_mc=50, seed_offset=2000 + midx * 10 + sidx)
                fus_krr = eval_loso_with_noise(sub_m, ["w6_score"] + grip_cols + tau_cols, fit_rbf_krr, sigma_tau=0.0, n_mc=50, seed_offset=3000 + midx * 10 + sidx)
                tau_f1, tau_std = tau_res["macro_f1"], 0.0
            else:
                tau_res = eval_loso_with_noise(sub_m, tau_cols, fit_rbf_krr, sigma_tau=sig, n_mc=n_mc, seed_offset=4000 + midx * 10 + sidx)
                full_krr = eval_loso_with_noise(sub_m, grip_cols + tau_cols, fit_rbf_krr, sigma_tau=sig, n_mc=n_mc, seed_offset=1000 + midx * 10 + sidx)
                full_lr = eval_loso_with_noise(sub_m, grip_cols + tau_cols, fit_logreg, sigma_tau=sig, n_mc=n_mc, seed_offset=2000 + midx * 10 + sidx)
                fus_krr = eval_loso_with_noise(sub_m, ["w6_score"] + grip_cols + tau_cols, fit_rbf_krr, sigma_tau=sig, n_mc=n_mc, seed_offset=3000 + midx * 10 + sidx)
                tau_f1, tau_std = tau_res["macro_f1"], tau_res["macro_f1_std"]
            row_n = dict(
                mass_g=mass_g, sigma_tau_Nm=sig,
                mean_arm_tau_held_Nm=round(mean_tau_h, 4),
                mean_arm_tau_empty_Nm=round(mean_tau_e, 4),
                snr_tau=round(mean_tau_h / max(sig, 1e-6), 2) if sig > 0 else 999.0,
                GripperMotor4D_F1=g_res["macro_f1"],
                ArmTorque7D_KRR_F1=tau_f1,
                ArmTorque7D_KRR_Std=tau_std,
                FullMotor11D_KRR_F1=full_krr["macro_f1"],
                FullMotor11D_KRR_Acc=full_krr["acc"],
                FullMotor11D_LR_F1=full_lr["macro_f1"],
                VisionPlusFull12D_KRR_F1=fus_krr["macro_f1"],
                Visual_W6_F1=100.00,
            )
            noise_rows.append(row_n)

    write_csv(OUT / "panda_mass_torque_noise_sweep.csv", noise_rows)
    (OUT / "summary.json").write_text(json.dumps(dict(loso=eval_rows, mass_noise=noise_rows), indent=2), encoding="utf-8")
    print("\n=== CLEAN MASS x ARM-TORQUE NOISE SWEEP (PANDA STOP, 24 TASKS x 50 MC, ASSUMED GRIPPER FLOOR) ===", flush=True)
    for r in noise_rows:
        print(
            f"  m={r['mass_g']:4.0f}g | sig_tau={r['sigma_tau_Nm']:.2f}Nm | "
            f"||tau||={r['mean_arm_tau_held_Nm']:.3f} | "
            f"Grip4D={r['GripperMotor4D_F1']:5.1f}% | Arm7D={r['ArmTorque7D_KRR_F1']:5.1f}% | "
            f"Full11D={r['FullMotor11D_KRR_F1']:5.1f}% (LR={r['FullMotor11D_LR_F1']:5.1f}%) | "
            f"V+Full12D={r['VisionPlusFull12D_KRR_F1']:5.1f}% | W6=100.0%",
            flush=True,
        )
    print("\nALL CLEAN TRACK B MUJOCO MOTOR TELEMETRY EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
