import numpy as np
def macro_f1(y_true, y_pred):
    f1s = []
    for c in (0, 1):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        d = 2 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0 else 0.0)
    return 50.0 * (f1s[0] + f1s[1])


def fit_rbf_krr(X_tr, y_tr, X_te):
    mu = X_tr.mean(0)
    raw_sd = X_tr.std(0)
    if np.all(raw_sd < 1e-8):
        maj = 1.0 if (y_tr == 1).sum() > (y_tr == 0).sum() else -1.0
        return np.full(len(X_te), maj, dtype=np.float64)
    sd = np.maximum(raw_sd, 1e-4)
    Ztr, Zte = (X_tr - mu) / sd, (X_te - mu) / sd
    K_tr = np.exp(-0.5 * ((Ztr[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1) / max(Ztr.shape[1], 1))
    K_te = np.exp(-0.5 * ((Zte[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1) / max(Ztr.shape[1], 1))
    n = len(y_tr)
    cnt = np.bincount(y_tr, minlength=2)
    A = K_tr + np.diag(cnt[y_tr] * (0.24 / n))
    yt = (2 * y_tr - 1).astype(np.float64)
    ab = np.linalg.solve(A, np.column_stack([yt, np.ones(n)]))
    beta = ab[:, 0].sum() / ab[:, 1].sum()
    return K_te @ (ab[:, 0] - beta * ab[:, 1]) + beta


def fit_logreg(X_tr, y_tr, X_te):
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


def eval_loo(df_sub, cols, model_fn):
    X = df_sub[cols].astype(float).values
    y = df_sub["truth"].astype(int).values
    preds = np.zeros(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        preds[i] = int(model_fn(X[m], y[m], X[i:i + 1])[0] >= 0)
    return dict(
        n=len(y),
        correct=int((preds == y).sum()),
        acc=round(100.0 * float((preds == y).mean()), 2),
        macro_f1=round(macro_f1(y, preds), 2),
        fp=int(((y == 0) & (preds == 1)).sum()),
        fn=int(((y == 1) & (preds == 0)).sum()),
        jam_fp=int(((df_sub["condition"].values == "empty_jam") & (preds == 1)).sum()),
    )


