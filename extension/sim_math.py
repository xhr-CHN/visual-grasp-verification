import numpy as np
GRIP_NOISE_STD = {
    "opening_mm": 0.10,
    "vel_mm_s": 0.50,
    "grip_force": 0.05,
    "track_err_mm": 0.10,
    "ctrl_cmd": 0.00,
}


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


