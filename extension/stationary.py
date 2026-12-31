from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, linregress

OUT=Path(__file__).resolve().parent/'stationary_output'
OUT.mkdir(exist_ok=True)
LOG_CSV=next((OUT.parent.parent/'motor_telemetry').glob('motor_probe_*.csv'))
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        d = 2 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0 else 0.0)
    return 50.0 * (f1s[0] + f1s[1])


def fit_rbf_krr(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    mu = X_tr.mean(0)
    raw_sd = X_tr.std(0)
    # Guard constant features (e.g. matched-width g=13 for all trials): predict majority class (no LOO count leakage!)
    if np.all(raw_sd < 1e-8):
        maj = 1.0 if (y_tr == 1).sum() > (y_tr == 0).sum() else -1.0
        return np.full(len(X_te), maj, dtype=np.float64)
    sd = np.maximum(raw_sd, 1e-4)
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
    raw_sd = X_tr.std(0)
    if np.all(raw_sd < 1e-8):
        maj = 1.0 if (y_tr == 1).sum() > (y_tr == 0).sum() else -1.0
        return np.full(len(X_te), maj, dtype=np.float64)
    sd = np.maximum(raw_sd, 1e-4)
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


def eval_loo(df_sub: pd.DataFrame, cols: list[str], model_fn) -> dict:
    X = df_sub[cols].astype(float).values
    y = df_sub["truth"].astype(int).values
    preds = np.zeros(len(y), dtype=int)
    for i in range(len(y)):
        m = np.ones(len(y), dtype=bool)
        m[i] = False
        sc = model_fn(X[m], y[m], X[i:i + 1])
        preds[i] = int(sc[0] >= 0)
    return dict(
        n=len(y),
        correct=int((preds == y).sum()),
        acc=round(100.0 * float((preds == y).mean()), 2),
        macro_f1=round(macro_f1(y, preds), 2),
        fp=int(((y == 0) & (preds == 1)).sum()),
        fn=int(((y == 1) & (preds == 0)).sum()),
    )


def main():
    df = pd.read_csv(LOG_CSV)
    # Mark actuated trials (exclude hold_soft_light rep 5 where 70C thermal protection prevented gripper closure: g=86, load=0)
    df["actuated"] = ~((df["condition"] == "hold_soft_light") & (df["g_end"] >= 75))

    print("=== 1. CONDITION SUMMARY (ACTUATED TRIALS, n=24; +1 thermal-cutout note) ===")
    cond_rows = []
    for cond in ["empty_free", "empty_jam", "hold_rigid_heavy", "hold_rigid_light", "hold_soft_light"]:
        sub = df[(df["condition"] == cond) & df["actuated"]]
        r = dict(
            condition=cond,
            truth=int(sub["truth"].iloc[0]),
            n_actuated=len(sub),
            g_mean=round(sub["g_end"].mean(), 2),
            g_range=f"{int(sub['g_end'].min())}-{int(sub['g_end'].max())}",
            pos7_mean=round(sub["pos7_end"].mean(), 1),
            load7_peak_mean=round(sub["load7_peak_abs_pct"].mean(), 2),
            load7_peak_std=round(sub["load7_peak_abs_pct"].std(ddof=1), 2),
            volt7_min_mean=round(sub["volt7_min_v"].mean(), 2),
            volt7_sag_mean=round(sub["volt7_sag_v"].mean(), 2),
            arm_dload_l2_mean=round(sub["arm_dload_l2"].mean(), 2),
            arm_dcur_mean=round(sub["arm_dcur_sum_ma"].mean(), 2),
            temp7_range=f"{int(sub['temp7_c'].min())}-{int(sub['temp7_c'].max())}C",
        )
        cond_rows.append(r)
        print(
            f"  {cond:17s} (n={r['n_actuated']}) | g={r['g_range']:5s} (pos7={r['pos7_mean']:6.1f}) | "
            f"load7_pk={r['load7_peak_mean']:5.1f}+-{r['load7_peak_std']:4.1f}% | "
            f"V7_min={r['volt7_min_mean']:.2f}V (sag {r['volt7_sag_mean']:+.2f}V) | "
            f"Arm_dLoad={r['arm_dload_l2_mean']:4.2f}% | Arm_dCur={r['arm_dcur_mean']:4.1f}mA | T7={r['temp7_range']}"
        )

    # 2. Check proportional-control law: unsaturated load7_end_pct vs pos7_end
    unsat = df[df["actuated"] & (df["load7_end_pct"] > 0) & (df["load7_end_pct"] < 100.0)]
    lr_law = linregress(unsat["pos7_end"].values, unsat["load7_end_pct"].values)
    print(f"\n=== 2. HARDWARE SERVO PROPORTIONAL-CONTROL IDENTITY (unsaturated n={len(unsat)}) ===")
    print(f"  load7_pct = {lr_law.slope:.4f} * pos7 + ({lr_law.intercept:.2f}) | r = {lr_law.rvalue:.6f} | R^2 = {lr_law.rvalue**2:.6f} | p = {lr_law.pvalue:.2e}")

    # 3. Matched-width empty_jam (n=5) vs hold_soft_light (n=4 actuated) channel tests
    jam = df[(df["condition"] == "empty_jam") & df["actuated"]]
    soft = df[(df["condition"] == "hold_soft_light") & df["actuated"]]
    print("\n=== 3. MATCHED-WIDTH PHYSICAL STOP (empty_jam, n=5) vs. HELD SOFT/LIGHT (hold_soft_light, n=4) ===")
    mwu_rows = []
    for col in ["g_end", "pos7_end", "load7_end_pct", "load7_peak_abs_pct", "volt7_end_v", "volt7_min_v", "volt7_sag_v", "arm_dload_l2", "arm_dcur_sum_ma", "arm_volt_mean_v"]:
        a, b = jam[col].values, soft[col].values
        stat, pval = mannwhitneyu(a, b, alternative="two-sided")
        mwu_rows.append(dict(channel=col, jam_mean=round(float(a.mean()), 3), soft_mean=round(float(b.mean()), 3), mwu_p=round(float(pval), 4)))
        print(f"  {col:20s} | empty_jam={a.mean():7.3f} +- {a.std():.3f} | hold_soft={b.mean():7.3f} +- {b.std():.3f} | MWU p={pval:.4f}")

    # 4. Leave-One-Out classification across feature sets & evaluation regimes
    fsets = {
        "ScalarOpening_1D": ["g_end"],
        "GripperElec_4D": ["g_end", "pos7_end", "load7_peak_abs_pct", "volt7_min_v"],
        "ArmJointDelta_8D": [f"dload{i}_pct" for i in range(1, 7)] + ["arm_dload_l2", "arm_dcur_sum_ma"],
        "FullArm+GripElec_13D": ["g_end", "pos7_end", "load7_peak_abs_pct", "volt7_min_v", "arm_volt_sag_v"] + [f"dload{i}_pct" for i in range(1, 7)] + ["arm_dload_l2", "arm_dcur_sum_ma"],
    }
    regimes = [
        ("FreeEmpty_vs_Held_n19", df[df["actuated"] & (df["condition"] != "empty_jam")]),
        ("AllActuated_incl_Jam_n24", df[df["actuated"]]),
        ("All25_incl_ThermalCutout_n25", df),
        ("MatchedWidth_Jam_vs_Soft_n9", df[df["actuated"] & df["condition"].isin(["empty_jam", "hold_soft_light"])]),
    ]
    eval_rows = []
    print("\n=== 4. LEAVE-ONE-OUT CLASSIFICATION ON REAL MECHARM 270 PI TELEMETRY ===")
    for rname, sub in regimes:
        for fname, cols in fsets.items():
            for mname, mfn in [("RBF_KRR", fit_rbf_krr), ("LogReg", fit_logreg)]:
                res = eval_loo(sub, cols, mfn)
                row = dict(regime=rname, feature_set=fname, classifier=mname, **res)
                eval_rows.append(row)
                if mname == "RBF_KRR":
                    print(f"  {rname:30s} | {fname:22s} | Acc={res['acc']:6.2f}% | F1={res['macro_f1']:6.2f}% | {res['correct']:2d}/{res['n']:2d} (FP={res['fp']}, FN={res['fn']})")

    pd.DataFrame(cond_rows).to_csv(OUT / "mecharm_motor_conditions.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(OUT / "mecharm_motor_loo_eval.csv", index=False)
    (OUT / "mecharm_motor_summary.json").write_text(json.dumps(dict(
        proportional_law=dict(n_unsat=len(unsat), slope_pct_per_count=round(float(lr_law.slope), 5), intercept=round(float(lr_law.intercept), 3), r2=round(float(lr_law.rvalue**2), 6)),
        conditions=cond_rows,
        matched_width_mwu=mwu_rows,
        loo_eval=eval_rows,
    ), indent=2), encoding="utf-8")
    print("\nSaved real mechArm analysis CSV/JSON cleanly!")


if __name__ == "__main__":
    main()
