"""
experiment.py
Pipeline lengkap: preprocessing -> FCM -> TSK -> estimasi parameter (LSE, PSO)
-> evaluasi (7-fold cross-validation per baterai) -> simpan model & gambar.

Jalankan:  python experiment.py
Output  :  figures/*.png, results/*.csv, results/results.json, model/model.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzzy_core import (ALL_FEATURES, FEATURES, SHORT, TARGET, TSK, MinMax, clean,
                        fcm, fcm_predict_membership, fuzzy_sigma, load_raw, metrics,
                        pso, validity_indices)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "Battery_RUL.csv")
FIG, RES, MOD = (os.path.join(BASE, d) for d in ("figures", "results", "model"))
for d in (FIG, RES, MOD):
    os.makedirs(d, exist_ok=True)

SEED = 42
M = 2.0           # pembobot fuzziness FCM
C_CANDIDATES = range(2, 8)
RIDGE = 1e-4
PSO_CFG = dict(n_particles=25, n_iter=40)
PHASE_NAMES = ["Sehat", "Menurun", "Kritis"]  # diurutkan dari RUL pusat tertinggi

# ---- gaya grafik (palet tervalidasi, garis tipis, grid samar) --------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False,
})


def savefig(name):
    plt.savefig(os.path.join(FIG, name))
    plt.close()


# ============================================================================
# Helper model
# ============================================================================
def build_fcm_model(Xtr, ytr, c, seed=1):
    """FCM pada ruang gabungan input-output [X, y] (pendekatan Sugeno-Yasukawa /
    genfis3), lalu pusat & lebar diproyeksikan ke tiap dimensi input."""
    Z = np.hstack([Xtr, ytr[:, None]])
    r = fcm(Z, c, m=M, seed=seed)
    order = np.argsort(-r["V"][:, -1])  # urutkan cluster dari RUL tinggi -> rendah
    r["V"], r["U"] = r["V"][order], r["U"][:, order]
    C = r["V"][:, :-1]
    S = fuzzy_sigma(Xtr, r["U"], C, m=M)
    return r, C, S


def manual_model(d):
    """Baseline heuristik tanpa data: 3 rule (Sehat/Menurun/Kritis), MF Gaussian
    dibagi rata (pusat 0.85/0.50/0.15, sigma 0.20) untuk semua input,
    konsekuen konstanta dari 'pengalaman' (85%, 50%, 15% umur maksimum)."""
    C = np.repeat(np.array([[0.85], [0.50], [0.15]]), d, axis=1)
    S = np.full_like(C, 0.20)
    return TSK(C, S, order=0, P=np.array([[0.85], [0.50], [0.15]]))


def pso_tune(Xtr, ytr, gtr, C0, S0, order=1, seed=0):
    """Estimasi parameter premis (pusat c_jk dan lebar s_jk) dengan PSO.
    Fitness = RMSE validasi silang-dalam (4 fold per baterai) dengan konsekuen
    yang selalu diestimasi ulang oleh LSE  ->  skema hybrid PSO-LSE.
    Ruang cari dibatasi di sekitar solusi FCM (pusat +-0.3, lebar x1/3..x3)
    sehingga makna linguistik tiap rule tetap terjaga."""
    d = C0.size
    inner = np.array_split(np.random.default_rng(seed).permutation(np.unique(gtr)), 4)

    def unpack(p):
        return p[:d].reshape(C0.shape), np.exp(p[d:]).reshape(C0.shape)

    def fitness(p):
        C, S = unpack(p)
        err = []
        for vb in inner:
            vm = np.isin(gtr, vb)
            m = TSK(C, S, order).fit_consequent(Xtr[~vm], ytr[~vm], RIDGE)
            err.append(np.mean((m.predict(Xtr[vm]) - ytr[vm]) ** 2))
        return float(np.sqrt(np.mean(err)))

    c0, s0 = C0.ravel(), S0.ravel()
    init = np.r_[c0, np.log(s0)]
    lb = np.r_[np.clip(c0 - 0.3, -0.1, 1.1), np.log(np.fmax(s0 / 3, 0.02))]
    ub = np.r_[np.clip(c0 + 0.3, -0.1, 1.1), np.log(s0 * 3)]
    best, best_f, curve = pso(fitness, lb, ub, init=init, seed=seed, **PSO_CFG)
    C, S = unpack(best)
    return C, S, curve


SCEN = ["S0 Manual (heuristik)", "S1 FCM + LSE (orde-0)", "S2 FCM + LSE + PSO (orde-0)",
        "S3 FCM + LSE (orde-1)", "S4 FCM + LSE + PSO (orde-1)", "Regresi Linear (pembanding)"]


def run_scenarios(Xtr, ytr, gtr, Xte, c, seed=0):
    """Desain 2x2: orde konsekuen (0/1) x estimasi premis (tanpa/dengan PSO),
    ditambah baseline manual dan regresi linear."""
    out, models, curves = {}, {}, {}
    models[SCEN[0]] = manual_model(Xtr.shape[1])
    r, C, S = build_fcm_model(Xtr, ytr, c)
    for order, s_plain, s_pso in [(0, SCEN[1], SCEN[2]), (1, SCEN[3], SCEN[4])]:
        models[s_plain] = TSK(C, S, order).fit_consequent(Xtr, ytr, RIDGE)
        Cp, Sp, curves[s_pso] = pso_tune(Xtr, ytr, gtr, C, S, order, seed)
        models[s_pso] = TSK(Cp, Sp, order).fit_consequent(Xtr, ytr, RIDGE)
    for k, m in models.items():
        out[k] = m.predict(Xte)
    lr = LinearRegression().fit(Xtr, ytr)
    out[SCEN[5]] = lr.predict(Xte)
    return out, {"fcm": r, "models": models, "curves": curves, "lr": lr}


# ============================================================================
def main():
    t0 = time.time()
    results = {}

    # ------------------------------------------------------------------ data
    raw = load_raw(DATA)
    df, outlier_report = clean(raw)
    df.to_csv(os.path.join(RES, "Battery_RUL_clean.csv"), index=False)
    n = len(df)
    results["dataset"] = {
        "n_rows": n, "n_batteries": int(df.battery_id.nunique()),
        "cycles_per_battery": df.groupby("battery_id").size().to_dict(),
        "outliers_replaced": outlier_report,
        "outliers_replaced_pct": {k: round(100 * v / n, 2) for k, v in outlier_report.items()},
        "features_used": FEATURES,
    }
    print(f"[data] {n} baris, {df.battery_id.nunique()} baterai")

    # Gambar 1: raw vs bersih (baterai 0)
    b0r, b0c = raw[raw.battery_id == 0], df[df.battery_id == 0]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5))
    for ax, f in zip(axes.ravel(), FEATURES):
        ax.plot(b0r.Cycle_Index, b0r[f], color=GRAY, lw=1, label="Mentah")
        ax.plot(b0c.Cycle_Index, b0c[f], color=SERIES[0], lw=1.5, label="Setelah Hampel")
        lo, hi = b0c[f].quantile([0.0, 1.0])
        pad = 0.15 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(SHORT[f], loc="left")
        ax.set_xlabel("Siklus")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Pembersihan outlier per baterai (contoh baterai #0)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    savefig("01_cleaning.png")

    # Gambar 2: korelasi
    corr = df[ALL_FEATURES + [TARGET]].corr()
    results["correlation_with_RUL"] = corr[TARGET].round(3).to_dict()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [SHORT.get(c, c) for c in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Korelasi Pearson antar fitur (data bersih)", loc="left")
    savefig("02_correlation.png")

    X = df[FEATURES].values
    y = df[TARGET].values.astype(float)
    g = df.battery_id.values

    # ------------------------------------------------- 7-fold CV per baterai
    folds = np.array_split(np.random.default_rng(SEED).permutation(14), 7)
    results["cv_folds_test_batteries"] = [sorted(map(int, f)) for f in folds]

    # (a) pemilihan jumlah cluster: indeks validitas + RMSE CV skenario S2
    sel_rows = []
    for c in C_CANDIDATES:
        rm, vi_all = [], []
        for tb in folds:
            tr = ~np.isin(g, tb)
            sx, sy = MinMax().fit(X[tr]), MinMax().fit(y[tr, None])
            Xa, ya = sx.transform(X), sy.transform(y[:, None])[:, 0]
            r, C, S = build_fcm_model(Xa[tr], ya[tr], c)
            Z = np.hstack([Xa[tr], ya[tr, None]])
            vi_all.append(validity_indices(Z, r["U"], r["V"], M))
            m = TSK(C, S, 1).fit_consequent(Xa[tr], ya[tr], RIDGE)
            yh = sy.inverse(m.predict(Xa[~tr])[:, None])[:, 0]
            rm.append(metrics(y[~tr], yh)["RMSE"])
        row = {"c": c, **{k: float(np.mean([v[k] for v in vi_all])) for k in ("PC", "PE", "XB")},
               "CV_RMSE_S2": float(np.mean(rm))}
        sel_rows.append(row)
        print(f"[pilih c] c={c} PC={row['PC']:.3f} PE={row['PE']:.3f} XB={row['XB']:.3f} "
              f"RMSE={row['CV_RMSE_S2']:.1f}")
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(os.path.join(RES, "cluster_selection.csv"), index=False)
    results["cluster_selection"] = sel.round(4).to_dict(orient="records")
    C_STAR = 3
    results["c_chosen"] = C_STAR

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
    for ax, k, t in zip(axes, ["PC", "PE", "XB", "CV_RMSE_S2"],
                        ["Partition Coefficient ↑", "Partition Entropy ↓", "Xie-Beni ↓",
                         "RMSE CV S2 (siklus) ↓"]):
        ax.plot(sel.c, sel[k], color=SERIES[0], marker="o", ms=5)
        ax.axvline(C_STAR, color=SERIES[1], lw=1, ls="--")
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_xlabel("Jumlah cluster c")
        ax.set_xticks(list(C_CANDIDATES))
    fig.tight_layout()
    savefig("03_cluster_selection.png")

    # (b) evaluasi semua skenario
    rows, preds = [], []
    for k, tb in enumerate(folds):
        tr = ~np.isin(g, tb)
        sx, sy = MinMax().fit(X[tr]), MinMax().fit(y[tr, None])
        Xa, ya = sx.transform(X), sy.transform(y[:, None])[:, 0]
        out, _ = run_scenarios(Xa[tr], ya[tr], g[tr], Xa[~tr], C_STAR, seed=k)
        for name, yh_n in out.items():
            yh = sy.inverse(yh_n[:, None])[:, 0]
            rows.append({"fold": k, "scenario": name, **metrics(y[~tr], yh)})
            preds.append(pd.DataFrame({"fold": k, "scenario": name, "battery_id": g[~tr],
                                       "y": y[~tr], "yhat": yh}))
        print(f"[CV] fold {k + 1}/7 selesai ({time.time() - t0:.0f}s)")
    cv = pd.DataFrame(rows)
    cv.to_csv(os.path.join(RES, "cv_per_fold.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(RES, "cv_predictions.csv"), index=False)
    summ = cv.groupby("scenario", sort=False)[["RMSE", "MAE", "R2"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    base = summ.loc[summ.scenario.str.startswith("S0"), "RMSE_mean"].iloc[0]
    summ["Penurunan_RMSE_vs_S0_%"] = 100 * (1 - summ.RMSE_mean / base)
    summ.to_csv(os.path.join(RES, "cv_summary.csv"), index=False)
    results["cv_summary"] = summ.round(4).to_dict(orient="records")
    print(summ.round(3).to_string(index=False))

    # uji berpasangan per fold (berapa fold model A lebih baik dari B)
    piv = cv.pivot(index="fold", columns="scenario", values="RMSE")
    def wins(a, b):
        return int((piv[a] < piv[b]).sum())
    results["paired_fold_wins"] = {
        "PSO_orde0 (S2<S1)": wins(SCEN[2], SCEN[1]),
        "PSO_orde1 (S4<S3)": wins(SCEN[4], SCEN[3]),
        "S3<LR": wins(SCEN[3], SCEN[5]),
        "S4<LR": wins(SCEN[4], SCEN[5]),
        "n_folds": 7,
    }
    results["cv_rmse_per_fold"] = piv.round(2).to_dict()

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ss = summ.iloc[::-1].reset_index(drop=True)
    colors = [GRAY if "Linear" in s_ else (SERIES[1] if "PSO" in s_ else SERIES[0])
              for s_ in ss.scenario]
    ax.barh(ss.scenario, ss.RMSE_mean, xerr=ss.RMSE_std, color=colors, height=0.55,
            error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for i, v in enumerate(ss.RMSE_mean):
        ax.text(v + ss.RMSE_std.iloc[i] + 4, i, f"{v:.1f}", va="center", color=INK)
    ax.set_xlabel("RMSE (siklus), rata-rata ± simpangan baku 7 fold (baterai uji tak pernah dilihat)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Perbandingan skenario (biru = tanpa PSO, oranye = dengan PSO)", loc="left")
    savefig("04_scenario_comparison.png")

    # Gambar 4b: efek PSO per fold (orde-0 & orde-1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=False)
    for ax, (a_, b_, t_) in zip(axes, [(SCEN[1], SCEN[2], "Orde-0"), (SCEN[3], SCEN[4], "Orde-1")]):
        for f_ in piv.index:
            ax.plot([0, 1], [piv.loc[f_, a_], piv.loc[f_, b_]], color=GRAY, lw=1, marker="o", ms=4)
        ax.plot([0, 1], [piv[a_].mean(), piv[b_].mean()], color=SERIES[1], lw=2.5, marker="o",
                ms=7)
        ax.set_xticks([0, 1], ["Sebelum PSO", "Sesudah PSO"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylabel("RMSE fold (siklus)")
        ax.set_title(f"{t_}: PSO lebih baik di {wins(b_, a_)}/7 fold (oranye = rata-rata)",
                     loc="left", fontsize=10)
    fig.tight_layout()
    savefig("04b_pso_effect_per_fold.png")

    # ------------------------------------------- model final (untuk GUI)
    # Latih pada 10 baterai, sisihkan 4 baterai sebagai data uji demo GUI
    test_b = sorted(map(int, np.random.default_rng(SEED).choice(14, 4, replace=False)))
    tr = ~np.isin(g, test_b)
    sx, sy = MinMax().fit(X[tr]), MinMax().fit(y[tr, None])
    Xa, ya = sx.transform(X), sy.transform(y[:, None])[:, 0]
    out, ex = run_scenarios(Xa[tr], ya[tr], g[tr], Xa[~tr], C_STAR, seed=0)
    hold = {k: metrics(y[~tr], sy.inverse(v[:, None])[:, 0]) for k, v in out.items()}
    results["holdout_test_batteries"] = test_b
    results["holdout_metrics"] = hold
    r, models, curves = ex["fcm"], ex["models"], ex["curves"]
    yspan = float((sy.hi - sy.lo)[0])

    # pusat cluster dalam satuan asli
    V_orig = np.hstack([sx.inverse(r["V"][:, :-1]), sy.inverse(r["V"][:, -1:])])
    centers = pd.DataFrame(V_orig, columns=[SHORT[f] for f in FEATURES] + ["RUL"])
    centers.insert(0, "Cluster", PHASE_NAMES)
    centers.to_csv(os.path.join(RES, "cluster_centers.csv"), index=False)
    results["cluster_centers_original_units"] = centers.round(3).to_dict(orient="records")
    results["fcm_iterations"] = r["n_iter"]
    results["fcm_objective_first_last"] = [r["J"][0], r["J"][-1]]
    U = r["U"]
    hard = U.argmax(axis=1)
    results["cluster_sizes_hard"] = {PHASE_NAMES[j]: int((hard == j).sum()) for j in range(C_STAR)}
    results["ambiguous_points_pct"] = float(100 * (U.max(axis=1) < 0.6).mean())

    # contoh nilai membership (10 baris tersebar)
    idx = np.linspace(0, U.shape[0] - 1, 10).astype(int)
    tr_df = df[tr].reset_index(drop=True)
    ex_mem = tr_df.loc[idx, ["battery_id", "Cycle_Index", TARGET]].copy()
    for j, nm in enumerate(PHASE_NAMES):
        ex_mem[f"u_{nm}"] = U[idx, j].round(4)
    ex_mem.to_csv(os.path.join(RES, "membership_examples.csv"), index=False)

    # parameter MF sebelum & sesudah PSO + konsekuen
    mf_rows = []
    for j, nm in enumerate(PHASE_NAMES):
        for k, f in enumerate(FEATURES):
            mf_rows.append({"rule": nm, "input": SHORT[f],
                            "c_FCM": models[SCEN[3]].C[j, k], "sigma_FCM": models[SCEN[3]].S[j, k],
                            "c_PSO_orde0": models[SCEN[2]].C[j, k], "sigma_PSO_orde0": models[SCEN[2]].S[j, k],
                            "c_PSO_orde1": models[SCEN[4]].C[j, k], "sigma_PSO_orde1": models[SCEN[4]].S[j, k]})
    pd.DataFrame(mf_rows).round(4).to_csv(os.path.join(RES, "mf_parameters.csv"), index=False)
    cols1 = ["p0"] + [f"p_{SHORT[f]}" for f in FEATURES]
    for sname, tag in [(SCEN[1], "S1"), (SCEN[2], "S2"), (SCEN[3], "S3"), (SCEN[4], "S4")]:
        P = models[sname].P
        cdf = pd.DataFrame(P, columns=cols1[:P.shape[1]])
        cdf.insert(0, "rule", PHASE_NAMES)
        if P.shape[1] == 1:
            cdf["RUL_konstanta_siklus"] = sy.inverse(P)[:, 0]
        cdf.round(4).to_csv(os.path.join(RES, f"consequent_parameters_{tag}.csv"), index=False)
    results["pso_inner_cv_rmse_cycles"] = {
        k: {"awal": curves[k][0] * yspan, "akhir": curves[k][-1] * yspan} for k in curves}

    # Gambar 5: konvergensi FCM & PSO
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(range(1, len(r["J"]) + 1), r["J"], color=SERIES[0])
    axes[0].set_title("Konvergensi FCM (fungsi objektif J)", loc="left")
    axes[0].set_xlabel("Iterasi")
    for k, col in [(SCEN[2], SERIES[1]), (SCEN[4], SERIES[0])]:
        axes[1].plot(np.array(curves[k]) * yspan, color=col, label=k.split(" ", 1)[1])
    axes[1].set_title("Konvergensi PSO (RMSE validasi-dalam, siklus)", loc="left")
    axes[1].set_xlabel("Iterasi")
    axes[1].legend()
    fig.tight_layout()
    savefig("05_convergence.png")

    # Gambar 6: scatter cluster (2 fitur terkuat) + pusat
    Xo = X[tr]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    for j, nm in enumerate(PHASE_NAMES):
        mk = hard == j
        ax.scatter(Xo[mk, 0], Xo[mk, 1], s=6, color=SERIES[j], alpha=0.35, lw=0,
                   label=f"{nm} (n={mk.sum()})")
    amb = U.max(axis=1) < 0.6
    ax.scatter(Xo[amb, 0], Xo[amb, 1], s=6, facecolor="none", edgecolor=INK, lw=0.4,
               alpha=0.5, label="Ambigu (u maks < 0,6)")
    Vx = sx.inverse(r["V"][:, :-1])
    ax.scatter(Vx[:, 0], Vx[:, 1], s=140, marker="X", color=[SERIES[j] for j in range(3)],
               edgecolor="white", lw=1.5, zorder=5)
    ax.set_xlabel(FEATURES[0])
    ax.set_ylabel(FEATURES[1])
    ax.legend(markerscale=2.5, loc="upper left")
    ax.set_title("Hasil FCM: 3 fase degradasi (X = pusat cluster)", loc="left")
    savefig("06_fcm_clusters.png")

    # Gambar 7: membership sepanjang umur satu baterai -> transisi fase halus
    b = df[df.battery_id == test_b[0]]
    Ub = fcm_predict_membership(np.hstack([sx.transform(b[FEATURES].values),
                                           sy.transform(b[[TARGET]].values)]), r["V"], M)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for j, nm in enumerate(PHASE_NAMES):
        ax.plot(b.Cycle_Index, Ub[:, j], color=SERIES[j], lw=1.6, label=nm)
    ax.set_xlabel("Siklus")
    ax.set_ylabel("Derajat keanggotaan u")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title(f"Transisi fase degradasi baterai #{test_b[0]} (bukan batas tegas)", loc="left")
    savefig("07_membership_lifetime.png")

    # Gambar 8: MF sebelum vs sesudah PSO (orde-0, perubahan paling jelas)
    xs = np.linspace(0, 1, 300)
    mA, mB = models[SCEN[1]], models[SCEN[2]]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6))
    for ax, k in zip(axes.ravel(), range(len(FEATURES))):
        xo = sx.inverse(np.tile(xs[:, None], (1, len(FEATURES))))[:, k]
        for j, nm in enumerate(PHASE_NAMES):
            ax.plot(xo, np.exp(-0.5 * ((xs - mA.C[j, k]) / mA.S[j, k]) ** 2), color=SERIES[j],
                    lw=1.2, ls="--")
            ax.plot(xo, np.exp(-0.5 * ((xs - mB.C[j, k]) / mB.S[j, k]) ** 2), color=SERIES[j],
                    lw=2, label=nm)
        ax.set_title(SHORT[FEATURES[k]], loc="left")
        ax.set_ylim(0, 1.05)
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=GRAY, ls="--", lw=1.2), plt.Line2D([], [], color=GRAY, lw=2)]
    l += ["Inisialisasi FCM", "Setelah PSO"]
    fig.legend(h, l, ncol=5, loc="upper left", bbox_to_anchor=(0.01, 0.955))
    fig.suptitle("Fungsi keanggotaan Gaussian (model orde-0): FCM vs hasil estimasi PSO",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig("08_mf_before_after.png")

    # Gambar 9: prediksi vs aktual (holdout) & lintasan RUL per baterai
    best_name = SCEN[3] if hold[SCEN[3]]["RMSE"] <= hold[SCEN[4]]["RMSE"] else SCEN[4]
    yh_b = sy.inverse(out[best_name][:, None])[:, 0]
    yh_0 = sy.inverse(out[SCEN[2]][:, None])[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].scatter(y[~tr], yh_b, s=5, color=SERIES[0], alpha=0.4, lw=0)
    axes[0].plot([0, 1150], [0, 1150], color=INK2, lw=1, ls="--")
    axes[0].set_xlabel("RUL aktual (siklus)")
    axes[0].set_ylabel("RUL prediksi (siklus)")
    axes[0].set_title(f"{best_name.split(' ')[0]}: prediksi vs aktual (R² = {hold[best_name]['R2']:.3f})",
                      loc="left")
    gte = g[~tr]
    cyc = df.Cycle_Index.values[~tr]
    bid = test_b[0]
    mk = gte == bid
    axes[1].plot(cyc[mk], y[~tr][mk], color=INK, lw=1.4, label="Aktual")
    axes[1].plot(cyc[mk], yh_0[mk], color=SERIES[1], lw=1, alpha=0.85, label="S2 (orde-0 + PSO)")
    axes[1].plot(cyc[mk], yh_b[mk], color=SERIES[0], lw=1, alpha=0.85,
                 label=f"{best_name.split(' ')[0]} (orde-1)")
    axes[1].set_xlabel("Siklus")
    axes[1].set_ylabel("RUL (siklus)")
    axes[1].legend()
    axes[1].set_title(f"Lintasan RUL baterai uji #{bid} (tidak dilihat saat training)", loc="left")
    fig.tight_layout()
    savefig("09_prediction.png")
    results["final_model_for_gui"] = best_name

    # Gambar 10: error per rentang umur (gabungan CV)
    allp = pd.concat(preds)
    bands = [0, 100, 300, 600, 900, 1200]
    lab = ["0–100", "100–300", "300–600", "600–900", ">900"]
    allp["band"] = pd.cut(allp.y, bands, labels=lab, right=False)
    band = (allp.assign(se=(allp.y - allp.yhat) ** 2)
            .groupby(["band", "scenario"], observed=True).se.mean() ** 0.5).unstack()
    band.to_csv(os.path.join(RES, "rmse_per_rul_band.csv"))
    results["rmse_per_rul_band"] = band.round(2).to_dict()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.27
    xi = np.arange(len(lab))
    for o, (nm, col) in enumerate([(SCEN[2], SERIES[1]), (SCEN[3], SERIES[0]), (SCEN[5], GRAY)]):
        ax.bar(xi + (o - 1) * (w + 0.02), band[nm], w, color=col, label=nm)
    ax.set_xticks(xi, lab)
    ax.set_xlabel("Rentang RUL aktual (siklus)")
    ax.set_ylabel("RMSE (siklus)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    ax.set_title("RMSE per rentang umur (gabungan 7 fold CV)", loc="left")
    savefig("10_error_per_band.png")

    # bias per baterai -> sumber error utama
    allp["e"] = allp.yhat - allp.y
    bb = allp[allp.scenario == SCEN[3]].groupby("battery_id").e.agg(["mean", "std"])
    bb.columns = ["bias", "std_dalam_baterai"]
    bb.to_csv(os.path.join(RES, "bias_per_battery_S3.csv"))
    results["bias_per_battery_S3"] = bb.round(2).to_dict()
    total_mse = float((allp[allp.scenario == SCEN[3]].e ** 2).mean())
    results["share_of_mse_from_battery_bias_S3_pct"] = float(
        100 * (allp[allp.scenario == SCEN[3]].groupby("battery_id").e.transform("mean") ** 2).mean() / total_mse)

    # ------------------------------------------------ simpan model untuk GUI
    def pack(m):
        return {"C": m.C.tolist(), "S": m.S.tolist(), "P": m.P.tolist(), "order": m.order}
    test_rows = df[~tr][["battery_id", "Cycle_Index"] + FEATURES + [TARGET]]
    model = {
        "features": FEATURES, "short": [SHORT[f] for f in FEATURES], "phase_names": PHASE_NAMES,
        "m": M, "x_lo": sx.lo.tolist(), "x_hi": sx.hi.tolist(),
        "y_lo": float(sy.lo[0]), "y_hi": float(sy.hi[0]),
        "fcm_V": r["V"].tolist(),
        "models": {k: pack(v) for k, v in models.items()},
        "default_model": best_name,
        "lr": {"coef": ex["lr"].coef_.tolist(), "intercept": float(ex["lr"].intercept_)},
        "feature_ranges": {f: [float(df[f].quantile(0.005)), float(df[f].quantile(0.995))]
                           for f in FEATURES},
        "test_batteries": test_b,
        "cv_summary": results["cv_summary"],
        "holdout_metrics": hold,
    }
    with open(os.path.join(MOD, "model.json"), "w") as fh:
        json.dump(model, fh, indent=1)
    test_rows.to_csv(os.path.join(MOD, "test_samples.csv"), index=False)
    samp = np.random.default_rng(0).choice(len(Xo), 1500, replace=False)
    pd.DataFrame({**{SHORT[f]: Xo[samp, k] for k, f in enumerate(FEATURES)},
                  "RUL": y[tr][samp], "cluster": [PHASE_NAMES[h] for h in hard[samp]],
                  "u_max": U[samp].max(axis=1)}).to_csv(os.path.join(MOD, "train_scatter.csv"),
                                                        index=False)

    results["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(RES, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    print(f"Selesai dalam {results['runtime_s']} s")


if __name__ == "__main__":
    main()
