"""
fuzzy_core.py
Modul inti: preprocessing, Fuzzy C-Means, Fuzzy Takagi-Sugeno-Kang (TSK),
Least Squares Estimation (LSE), dan Particle Swarm Optimization (PSO).

Semua algoritma ditulis dari nol dengan numpy agar setiap langkah matematis
bisa dijelaskan di laporan (tidak bergantung pada "black box" library).
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. DATA & PREPROCESSING
# ----------------------------------------------------------------------------
ALL_FEATURES = [
    "Discharge Time (s)",
    "Decrement 3.6-3.4V (s)",
    "Max. Voltage Dischar. (V)",
    "Min. Voltage Charg. (V)",
    "Time at 4.15V (s)",
    "Time constant current (s)",
    "Charging time (s)",
]
TARGET = "RUL"

# Fitur terpilih (satu wakil per kelompok fitur yang saling redundan, |r| > 0.97)
FEATURES = [
    "Time at 4.15V (s)",          # sisi charging (fase CV)
    "Decrement 3.6-3.4V (s)",     # sisi discharging (plateau tegangan)
    "Max. Voltage Dischar. (V)",  # tegangan awal discharge
    "Discharge Time (s)",         # lama discharge total
]
SHORT = {
    "Time at 4.15V (s)": "T4.15V",
    "Decrement 3.6-3.4V (s)": "Dec3.6-3.4V",
    "Max. Voltage Dischar. (V)": "Vmax_dis",
    "Discharge Time (s)": "T_dis",
    "Min. Voltage Charg. (V)": "Vmin_chg",
    "Time constant current (s)": "T_CC",
    "Charging time (s)": "T_chg",
}


def load_raw(path):
    df = pd.read_csv(path)
    # Cycle_Index kembali ke 1 setiap baterai baru -> bentuk ID baterai
    df["battery_id"] = (df["Cycle_Index"].diff() < 0).cumsum().astype(int)
    return df


def hampel_series(s, window=25, k=3.0, mad_floor=0.0):
    """Filter Hampel: titik yang menyimpang > k*MAD dari median bergerak
    diganti dengan median bergerak tersebut."""
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median() * 1.4826
    mad = mad.clip(lower=mad_floor)
    out = (s - med).abs() > k * mad
    return s.where(~out, med), out


def clean(df, features=ALL_FEATURES, window=25, k=3.0):
    """Bersihkan outlier per baterai (bukan global) agar tren degradasi
    tiap sel tetap terjaga. Mengembalikan (df_bersih, ringkasan_outlier)."""
    df = df.copy()
    report = {}
    for f in features:
        q1, q3 = df[f].quantile([0.25, 0.75])
        floor = 0.02 * (q3 - q1)  # cegah MAD=0 pada sinyal tegangan terkuantisasi
        cleaned, flags = [], []
        for _, g in df.groupby("battery_id"):
            c, o = hampel_series(g[f], window, k, floor)
            cleaned.append(c)
            flags.append(o)
        df[f] = pd.concat(cleaned).loc[df.index]
        report[f] = int(pd.concat(flags).sum())
    return df, report


class MinMax:
    """Normalisasi min-max ke [0,1]; dihitung HANYA dari data latih."""

    def fit(self, a):
        self.lo = a.min(axis=0)
        self.hi = a.max(axis=0)
        return self

    def transform(self, a):
        return (a - self.lo) / (self.hi - self.lo)

    def inverse(self, a):
        return a * (self.hi - self.lo) + self.lo


# ----------------------------------------------------------------------------
# 2. FUZZY C-MEANS (Bezdek, 1981)
# ----------------------------------------------------------------------------
def fcm(X, c, m=2.0, eps=1e-6, max_iter=300, seed=0):
    """
    Meminimumkan  J_m = sum_i sum_j u_ij^m ||x_i - v_j||^2
    dengan syarat sum_j u_ij = 1.

    Update:
      v_j  = sum_i u_ij^m x_i / sum_i u_ij^m
      u_ij = 1 / sum_k ( ||x_i - v_j|| / ||x_i - v_k|| )^(2/(m-1))
    Berhenti bila max|U(t) - U(t-1)| < eps.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    U = rng.random((n, c))
    U /= U.sum(axis=1, keepdims=True)
    history = []
    for it in range(max_iter):
        Um = U ** m
        V = (Um.T @ X) / Um.sum(axis=0)[:, None]
        D = np.linalg.norm(X[:, None, :] - V[None, :, :], axis=2)
        D = np.fmax(D, 1e-12)
        J = float((Um * D ** 2).sum())
        history.append(J)
        inv = D ** (-2.0 / (m - 1.0))
        U_new = inv / inv.sum(axis=1, keepdims=True)
        delta = np.abs(U_new - U).max()
        U = U_new
        if delta < eps:
            break
    Um = U ** m
    V = (Um.T @ X) / Um.sum(axis=0)[:, None]
    return {"V": V, "U": U, "J": history, "n_iter": it + 1, "m": m}


def fcm_predict_membership(X, V, m=2.0):
    D = np.fmax(np.linalg.norm(X[:, None, :] - V[None, :, :], axis=2), 1e-12)
    inv = D ** (-2.0 / (m - 1.0))
    return inv / inv.sum(axis=1, keepdims=True)


def validity_indices(X, U, V, m=2.0):
    """Partition Coefficient (PC, makin besar makin baik),
    Partition Entropy (PE, makin kecil makin baik),
    Xie-Beni (XB, makin kecil makin baik)."""
    n, c = U.shape
    pc = float((U ** 2).sum() / n)
    pe = float(-(U * np.log(np.fmax(U, 1e-12))).sum() / n)
    D2 = ((X[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
    vd = ((V[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
    vd[np.eye(c, dtype=bool)] = np.inf
    xb = float(((U ** m) * D2).sum() / (n * vd.min()))
    return {"PC": pc, "PE": pe, "XB": xb}


def fuzzy_sigma(X, U, V, m=2.0, floor=0.03):
    """Lebar Gaussian awal tiap cluster & tiap dimensi = simpangan baku
    terbobot keanggotaan:  s_jk = sqrt( sum u_ij^m (x_ik-v_jk)^2 / sum u_ij^m )"""
    Um = U ** m
    S = np.sqrt((Um.T @ (X ** 2)) / Um.sum(axis=0)[:, None] - V ** 2 + 1e-12)
    return np.fmax(S, floor)


# ----------------------------------------------------------------------------
# 3. FUZZY TAKAGI-SUGENO-KANG
# ----------------------------------------------------------------------------
def gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def firing(X, C, S):
    """mu_jk(x_k) = exp(-(x_k-c_jk)^2 / (2 s_jk^2));
    w_j = prod_k mu_jk  (operator AND = product);  w_bar_j = w_j / sum w."""
    mu = gauss(X[:, None, :], C[None, :, :], S[None, :, :])  # (n, R, d)
    w = mu.prod(axis=2)
    w_sum = w.sum(axis=1, keepdims=True)
    w_bar = w / np.fmax(w_sum, 1e-300)
    # bila semua rule ~0 (titik jauh di luar data), pakai rule terdekat
    dead = (w_sum[:, 0] < 1e-300)
    if dead.any():
        d = (((X[dead, None, :] - C[None]) / S[None]) ** 2).sum(axis=2)
        w_bar[dead] = 0.0
        w_bar[dead, d.argmin(axis=1)] = 1.0
    return mu, w, w_bar


def design_matrix(X, w_bar, order=1):
    n, R = w_bar.shape
    if order == 0:
        return w_bar
    Xa = np.hstack([np.ones((n, 1)), X])  # [1, x1..xd]
    return (w_bar[:, :, None] * Xa[:, None, :]).reshape(n, -1)


def lse(A, y, ridge=1e-6):
    """Least Squares:  theta = (A^T A + lambda I)^-1 A^T y
    (ridge kecil hanya untuk kestabilan numerik)."""
    k = A.shape[1]
    return np.linalg.solve(A.T @ A + ridge * np.eye(k), A.T @ y)


class TSK:
    """Model TSK dengan R rule. Rule j:
       IF x1 is A_j1 AND ... AND xd is A_jd
       THEN y_j = p_j0 + p_j1 x1 + ... + p_jd xd   (orde-1)
       atau y_j = p_j0                              (orde-0)
       Output: y = sum_j w_bar_j * y_j  (rata-rata terbobot)."""

    def __init__(self, C, S, order=1, P=None):
        self.C = np.array(C, float)
        self.S = np.array(S, float)
        self.order = order
        self.P = P

    @property
    def R(self):
        return self.C.shape[0]

    def fit_consequent(self, X, y, ridge=1e-6):
        _, _, wb = firing(X, self.C, self.S)
        theta = lse(design_matrix(X, wb, self.order), y, ridge)
        self.P = theta.reshape(self.R, -1) if self.order == 1 else theta.reshape(self.R, 1)
        return self

    def rule_outputs(self, X):
        if self.order == 0:
            return np.repeat(self.P[:, 0][None, :], X.shape[0], axis=0)
        Xa = np.hstack([np.ones((X.shape[0], 1)), X])
        return Xa @ self.P.T  # (n, R)

    def predict(self, X, details=False):
        mu, w, wb = firing(X, self.C, self.S)
        yj = self.rule_outputs(X)
        y = (wb * yj).sum(axis=1)
        if details:
            return y, {"mu": mu, "w": w, "w_bar": wb, "y_rule": yj}
        return y


# ----------------------------------------------------------------------------
# 4. PARTICLE SWARM OPTIMIZATION (Kennedy & Eberhart, 1995)
# ----------------------------------------------------------------------------
def pso(fitness, lb, ub, n_particles=30, n_iter=60, w_max=0.9, w_min=0.4,
        c1=1.5, c2=1.5, seed=0, init=None, verbose=False):
    """
    v_i(t+1) = w v_i(t) + c1 r1 (pbest_i - x_i) + c2 r2 (gbest - x_i)
    x_i(t+1) = x_i(t) + v_i(t+1)
    Inersia w menurun linear dari w_max ke w_min.
    `init`: vektor awal (hasil FCM) disisipkan sebagai partikel pertama,
    partikel lain = init + gangguan kecil -> PSO mencari di sekitar solusi FCM.
    """
    rng = np.random.default_rng(seed)
    dim = len(lb)
    span = ub - lb
    if init is None:
        X = lb + rng.random((n_particles, dim)) * span
    else:
        X = init[None, :] + rng.normal(0, 0.08, (n_particles, dim)) * span
        X[0] = init
        X = np.clip(X, lb, ub)
    Vel = np.zeros_like(X)
    vmax = 0.2 * span
    f = np.array([fitness(x) for x in X])
    pbest, pbest_f = X.copy(), f.copy()
    g = pbest_f.argmin()
    gbest, gbest_f = pbest[g].copy(), pbest_f[g]
    curve = [gbest_f]
    for t in range(n_iter):
        w = w_max - (w_max - w_min) * t / max(n_iter - 1, 1)
        r1, r2 = rng.random((2, n_particles, dim))
        Vel = w * Vel + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        Vel = np.clip(Vel, -vmax, vmax)
        X = np.clip(X + Vel, lb, ub)
        f = np.array([fitness(x) for x in X])
        imp = f < pbest_f
        pbest[imp], pbest_f[imp] = X[imp], f[imp]
        g = pbest_f.argmin()
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), pbest_f[g]
        curve.append(gbest_f)
        if verbose and t % 10 == 0:
            print(f"  PSO iter {t:3d}  best={gbest_f:.5f}")
    return gbest, gbest_f, curve


# ----------------------------------------------------------------------------
# 5. METRIK
# ----------------------------------------------------------------------------
def metrics(y, yhat):
    e = y - yhat
    rmse = float(np.sqrt((e ** 2).mean()))
    mae = float(np.abs(e).mean())
    r2 = float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"RMSE": rmse, "MAE": mae, "R2": r2}
