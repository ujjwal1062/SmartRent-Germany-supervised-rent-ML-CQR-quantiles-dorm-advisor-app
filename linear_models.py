# linear_models.py
# WHY: Stage 4 implements the locked-spec maths showcase 12a-12d + 12f:
# 12a hand-written Z-score (train only),
# 12b normal equation via solve vs lstsq vs sklearn + condition number,
# 12c gradient descent for MSE + loss curve + learning-rate sweep,
# 12d closed-form Ridge + GroupKFold lambda selection,
# 12f bootstrap 95% CI for test MAE.
# Note: a single linear layer with MSE loss + GD is the mathematical precursor
# to the PyTorch MLP in Stage 8.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import config
from baselines import (
    _city_bucket_from_counts,
    fit_city_median_rent_per_m2,
    mae_eur,
    predict_city_median_rent_per_m2,
    studio_mask,
)
from features import (
    FeatureEncoder,
    add_log_target_and_size,
    assert_no_leakage,
    group_kfold_indices,
    load_cleaned,
    split_by_city,
    split_by_postcode,
    split_forward_time,
)


# ---------------------------------------------------------------------------
# Metrics + bootstrap CI (12f)
# ---------------------------------------------------------------------------

def mae_eur_from_log(y_true_eur: np.ndarray, pred_log: np.ndarray) -> float:
    """MAE in euros after back-transforming log predictions."""
    pred_eur = np.exp(pred_log)
    return float(np.mean(np.abs(pred_eur - y_true_eur)))


def mape_pct_from_log(y_true_eur: np.ndarray, pred_log: np.ndarray) -> float:
    """MAPE in percent after back-transforming log predictions."""
    pred_eur = np.exp(pred_log)
    denom = np.where(y_true_eur != 0, y_true_eur, 1.0)
    return float(np.mean(np.abs(pred_eur - y_true_eur) / denom) * 100.0)


def bootstrap_mae_ci(
    y_true_eur: np.ndarray,
    pred_log: np.ndarray,
    n_boot: int = config.BOOTSTRAP_N,
    seed: int = config.BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return (mae, ci_low, ci_high) by resampling test absolute errors.

    WHY: locked spec 12f asks for bootstrap CI for each model's MAE.
    """
    abs_err = np.abs(np.exp(pred_log) - y_true_eur)
    mae = float(np.mean(abs_err))
    rng = np.random.default_rng(seed)
    n = len(abs_err)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = np.mean(abs_err[idx])
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return mae, lo, hi


# ---------------------------------------------------------------------------
# 12a: hand-written Z-score normalization (train statistics only)
# ---------------------------------------------------------------------------

def fit_zscore_stats(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute column means and stds from train only.

    WHY: locked spec 12a: Z-score written by hand, train stats only.
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std = np.where(std > 0, std, 1.0)
    return mean, std


def apply_zscore(
    X: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Apply train-fitted Z-score: (X - mean) / std."""
    return (X - mean) / std


# ---------------------------------------------------------------------------
# Full-rank design matrix (so normal equation solve works and three solvers agree)
# ---------------------------------------------------------------------------

def build_full_rank_design(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Standardize on train, drop reference/collinear dummies, add intercept.

    WHY: one-hot city + state dummies include city-states (Berlin, Hamburg,
    Bremen) where city dummy duplicates state dummy. Dropping one state
    reference + city_other_city + city-state duplicates, then checking rank
    via QR on TRAIN, guarantees X^T X is invertible so solve/lstsq/sklearn
    agree.
    """
    X_tr_raw = X_train_df.astype(float).to_numpy()
    X_te_raw = X_test_df.astype(float).to_numpy()

    tr_mean, tr_std = fit_zscore_stats(X_tr_raw)
    X_tr = apply_zscore(X_tr_raw, tr_mean, tr_std)
    X_te = apply_zscore(X_te_raw, tr_mean, tr_std)

    cols = list(X_train_df.columns)

    # Explicitly drop reference dummies:
    # 1) last state dummy (reference state)
    # 2) city_other_city (reference for unseen/non-top cities)
    # 3) city_X where state_X exists (city-states like Berlin, Hamburg)
    drop_names: set[str] = set()
    state_cols = [c for c in cols if c.startswith("state_")]
    if len(state_cols) > 1:
        drop_names.add(state_cols[-1])
    if "city_other_city" in cols:
        drop_names.add("city_other_city")

    state_names = {c.replace("state_", "") for c in state_cols}
    for c in cols:
        if c.startswith("city_"):
            city_name = c.replace("city_", "")
            if city_name in state_names:
                drop_names.add(c)

    keep_mask = np.array([c not in drop_names for c in cols], dtype=bool)
    X_tr = X_tr[:, keep_mask]
    X_te = X_te[:, keep_mask]
    cols = [c for c, k in zip(cols, keep_mask) if k]

    # Add intercept column of ones (first column, never standardized).
    X_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_te = np.column_stack([np.ones(len(X_te)), X_te])
    cols = ["intercept"] + cols

    # QR rank check on TRAIN only.
    qr_res = np.linalg.qr(X_tr, mode="r")
    R = qr_res[0] if isinstance(qr_res, tuple) else qr_res
    diag_abs = np.abs(np.diag(R))
    tol = 1e-8 * float(diag_abs.max())
    keep_idx = np.where(diag_abs > tol)[0]
    dropped_by_qr = [cols[i] for i in range(len(cols)) if diag_abs[i] <= tol]
    if dropped_by_qr:
        print(f"[design] QR dropped {len(dropped_by_qr)} collinear columns")
        print(f"[design] examples: {dropped_by_qr[:10]}")

    X_tr = X_tr[:, keep_idx]
    X_te = X_te[:, keep_idx]
    cols = [cols[i] for i in keep_idx]

    print(f"[design] full-rank design: train={X_tr.shape} test={X_te.shape}")
    return X_tr, X_te, cols, tr_mean, tr_std


# ---------------------------------------------------------------------------
# 12b: normal equation via solve / lstsq / sklearn
# ---------------------------------------------------------------------------

def solve_normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (X^T X) w = X^T y using np.linalg.solve."""
    gram = X.T @ X
    rhs = X.T @ y
    return np.linalg.solve(gram, rhs)


def fit_linear_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test_eur: np.ndarray,
) -> dict:
    """Fit solve vs lstsq vs sklearn, assert agreement, print condition number."""
    gram = X_train.T @ X_train
    cond = float(np.linalg.cond(gram))
    print(f"[12b] condition number of X^T X: {cond:.3e}")

    w_solve = solve_normal_equation(X_train, y_train)
    w_lstsq, *_ = np.linalg.lstsq(X_train, y_train, rcond=None)

    sklearn_model = LinearRegression(fit_intercept=False)
    sklearn_model.fit(X_train, y_train)
    w_sklearn = sklearn_model.coef_

    diff_lstsq = float(np.max(np.abs(w_solve - w_lstsq)))
    diff_sklearn = float(np.max(np.abs(w_solve - w_sklearn)))
    print(f"[12b] max |w_solve - w_lstsq|   = {diff_lstsq:.3e}")
    print(f"[12b] max |w_solve - w_sklearn| = {diff_sklearn:.3e}")

    # Tolerance 1e-2 on weights and 1e-3 on log predictions.
    assert diff_lstsq < 1e-2, f"solve vs lstsq disagree: {diff_lstsq}"
    assert diff_sklearn < 1e-2, f"solve vs sklearn disagree: {diff_sklearn}"

    pred_solve = X_test @ w_solve
    pred_lstsq = X_test @ w_lstsq
    pred_sklearn = X_test @ w_sklearn
    assert np.max(np.abs(pred_solve - pred_lstsq)) < 1e-3
    assert np.max(np.abs(pred_solve - pred_sklearn)) < 1e-3

    mae_solve = mae_eur_from_log(y_test_eur, pred_solve)
    print(f"[12b] solve test MAE={mae_solve:.2f} EUR")
    print("[12b] solve, lstsq and sklearn agree within tolerance")

    return {
        "w": w_solve,
        "cond": cond,
        "diff_lstsq": diff_lstsq,
        "diff_sklearn": diff_sklearn,
        "pred_test_log": pred_solve,
        "mae_test": mae_solve,
    }


# ---------------------------------------------------------------------------
# 12c: gradient descent for MSE + LR sweep
# ---------------------------------------------------------------------------

def gradient_descent_mse(
    X: np.ndarray,
    y: np.ndarray,
    lr: float,
    epochs: int,
) -> tuple[np.ndarray, list[float]]:
    """Batch gradient descent for MSE loss L(w) = (1/n)||Xw - y||^2.

    Code comment gradient:
      residual = Xw - y
      grad = (2/n) * X^T (Xw - y)
    """
    n = X.shape[0]
    w = np.zeros(X.shape[1], dtype=float)
    losses: list[float] = []

    for _ in range(epochs):
        residual = X @ w - y
        grad = (2.0 / n) * (X.T @ residual)
        w = w - lr * grad

        loss = float(np.mean(residual ** 2))
        if not np.isfinite(loss) or loss > 1e12:
            losses.append(loss)
            break
        losses.append(loss)
    return w, losses


def run_gd_and_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_closed: np.ndarray,
    X_test: np.ndarray,
    y_test_eur: np.ndarray,
) -> dict:
    """Choose LR from Lipschitz bound, run GD, save loss & LR sweep plots."""
    n = X_train.shape[0]
    gram = X_train.T @ X_train
    # Lipschitz constant L = max eigenvalue of Hessian (2/n) X^T X.
    L = float(np.linalg.eigvalsh((2.0 / n) * gram)[-1])
    lr_good = 1.0 / L
    lr_small = lr_good / 100.0
    lr_large = 3.0 / L  # > 2/L -> diverges

    print(
        f"[12c] Lipschitz L={L:.3e} "
        f"lr_small={lr_small:.3e} lr_good={lr_good:.3e} lr_large={lr_large:.3e}"
    )

    w_gd, losses_good = gradient_descent_mse(
        X_train, y_train, lr_good, config.GD_EPOCHS
    )
    weight_diff = float(np.max(np.abs(w_gd - w_closed)))
    pred_gd_log = X_test @ w_gd
    mae_gd = mae_eur_from_log(y_test_eur, pred_gd_log)
    print(
        f"[12c] GD good LR final loss={losses_good[-1]:.6f} "
        f"max weight diff vs closed form={weight_diff:.3e} "
        f"test MAE={mae_gd:.2f} EUR"
    )
    assert np.isfinite(losses_good[-1])

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(losses_good, label=f"lr={lr_good:.3e}")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss (log target)")
    plt.title("Gradient descent loss curve")
    plt.legend()
    plt.tight_layout()
    loss_plot = config.REPORTS_DIR / "gd_loss_curve.png"
    plt.savefig(loss_plot, dpi=120)
    plt.close()
    print(f"[12c] saved {loss_plot}")

    plt.figure(figsize=(8, 4))
    for name, lr in (
        ("too_small", lr_small),
        ("good", lr_good),
        ("too_large", lr_large),
    ):
        _, losses = gradient_descent_mse(
            X_train, y_train, lr, config.GD_SWEEP_EPOCHS
        )
        plt.plot(losses, label=name)
    plt.xlabel("epoch")
    plt.ylabel("MSE loss (log target)")
    plt.title("Learning-rate sweep")
    plt.legend()
    plt.tight_layout()
    sweep_plot = config.REPORTS_DIR / "gd_lr_sweep.png"
    plt.savefig(sweep_plot, dpi=120)
    plt.close()
    print(f"[12c] saved {sweep_plot}")

    return {
        "w_gd": w_gd,
        "lr_good": lr_good,
        "weight_diff": weight_diff,
        "final_loss": losses_good[-1],
        "mae_test": mae_gd,
        "pred_test_log": pred_gd_log,
    }


# ---------------------------------------------------------------------------
# 12d: Ridge regression (closed form L2) + lambda validation
# ---------------------------------------------------------------------------

def solve_ridge(
    X: np.ndarray, y: np.ndarray, lam: float, intercept_idx: int = 0
) -> np.ndarray:
    """Solve (X^T X + lam * P) w = X^T y with intercept not penalized."""
    n_features = X.shape[1]
    penalty = np.eye(n_features)
    penalty[intercept_idx, intercept_idx] = 0.0
    gram = X.T @ X
    rhs = X.T @ y
    return np.linalg.solve(gram + lam * penalty, rhs)


def choose_ridge_lambda(
    X_train: np.ndarray,
    y_train: np.ndarray,
    y_train_eur: np.ndarray,
    group_df: pd.DataFrame,
    split_name: str,
    group_col: str = "geo_plz",
) -> tuple[float, list[tuple[float, float]]]:
    """Choose Ridge lambda by 5-fold GroupKFold on train (no test info)."""
    fold_data = []
    for _, tr_idx, val_idx in group_kfold_indices(
        group_df, group_col, config.N_FOLDS, config.RANDOM_SEED
    ):
        X_f = X_train[tr_idx]
        y_f = y_train[tr_idx]
        X_v = X_train[val_idx]
        y_v_eur = y_train_eur[val_idx]
        G = X_f.T @ X_f
        b = X_f.T @ y_f
        fold_data.append((G, b, X_v, y_v_eur))

    n_features = X_train.shape[1]
    penalty = np.eye(n_features)
    penalty[0, 0] = 0.0

    results: list[tuple[float, float]] = []
    for lam in config.RIDGE_LAMBDAS:
        fold_maes = []
        for G, b, X_v, y_v_eur in fold_data:
            w = np.linalg.solve(G + lam * penalty, b)
            pred_log = X_v @ w
            fold_maes.append(
                float(np.mean(np.abs(np.exp(pred_log) - y_v_eur)))
            )
        mean_mae = float(np.mean(fold_maes))
        results.append((lam, mean_mae))
        print(f"[12d] {split_name} ridge lambda={lam:<8} val MAE={mean_mae:.2f} EUR")

    best_lam, best_mae = min(results, key=lambda x: x[1])
    print(
        f"[12d] {split_name} best lambda={best_lam} "
        f"(val MAE={best_mae:.2f} EUR)"
    )

    if split_name == "postcode":
        plt.figure(figsize=(7, 4))
        plt.plot(
            [r[0] for r in results],
            [r[1] for r in results],
            marker="o",
        )
        plt.xscale("log")
        plt.xlabel("lambda")
        plt.ylabel("Validation MAE (EUR)")
        plt.title("Ridge: validation MAE vs lambda (postcode split)")
        plt.tight_layout()
        ridge_plot = config.REPORTS_DIR / "ridge_lambda.png"
        plt.savefig(ridge_plot, dpi=120)
        plt.close()
        print(f"[12d] saved {ridge_plot}")

    return best_lam, results


# ---------------------------------------------------------------------------
# Evaluation table helper
# ---------------------------------------------------------------------------

def evaluate_split_models(
    split_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    city_counts: pd.Series,
    run_solver_check: bool = False,
    run_gd_plots: bool = False,
) -> tuple[list[dict], list[str]]:
    """Fit encoder + linear/GD/Ridge + baseline2 on one split and evaluate."""
    rows: list[dict] = []
    notes: list[str] = []

    tr = train_df.reset_index(drop=True)
    te = test_df.reset_index(drop=True)

    enc = FeatureEncoder().fit(tr)
    X_tr_df = enc.transform(tr)
    X_te_df = enc.transform(te)
    assert_no_leakage(X_tr_df)
    assert_no_leakage(X_te_df)

    X_train, X_test, cols, _, _ = build_full_rank_design(X_tr_df, X_te_df)

    y_train_log = tr["log_baseRent"].to_numpy(dtype=float)
    y_train_eur = tr[config.TARGET_COL].to_numpy(dtype=float)
    y_test_eur = te[config.TARGET_COL].to_numpy(dtype=float)

    # Baseline 2 (number to beat)
    tables_b2 = fit_city_median_rent_per_m2(tr)
    pred_b2 = predict_city_median_rent_per_m2(te, tables_b2)

    # Linear regression via normal equation (with optional 12b check)
    if run_solver_check:
        comp = fit_linear_comparison(
            X_train, y_train_log, X_test, y_test_eur
        )
        w_lin = comp["w"]
        pred_lin_log = comp["pred_test_log"]
        cond = comp["cond"]
        notes.append(
            f"{split_name} 12b: cond={cond:.3e}, "
            f"max|solve-lstsq|={comp['diff_lstsq']:.3e}, "
            f"max|solve-sklearn|={comp['diff_sklearn']:.3e}"
        )
    else:
        w_lin = solve_normal_equation(X_train, y_train_log)
        pred_lin_log = X_test @ w_lin

    mae_lin, ci_lo_lin, ci_hi_lin = bootstrap_mae_ci(
        y_test_eur, pred_lin_log
    )

    # GD (12c): full run + plots on postcode split; fast check on others
    if run_gd_plots:
        gd = run_gd_and_sweep(
            X_train, y_train_log, w_lin, X_test, y_test_eur
        )
        pred_gd_log = gd["pred_test_log"]
        mae_gd = gd["mae_test"]
        notes.append(
            f"{split_name} 12c: lr_good={gd['lr_good']:.3e}, "
            f"weight_diff={gd['weight_diff']:.3e}, "
            f"final_loss={gd['final_loss']:.6f}"
        )
    else:
        n = X_train.shape[0]
        L = float(
            np.linalg.eigvalsh((2.0 / n) * (X_train.T @ X_train))[-1]
        )
        lr_good = 1.0 / L
        w_gd, _ = gradient_descent_mse(
            X_train, y_train_log, lr_good, config.GD_EPOCHS
        )
        pred_gd_log = X_test @ w_gd
        mae_gd = mae_eur_from_log(y_test_eur, pred_gd_log)
        weight_diff = float(np.max(np.abs(w_gd - w_lin)))
        notes.append(
            f"{split_name} 12c: lr_good={lr_good:.3e}, "
            f"weight_diff={weight_diff:.3e}"
        )

    # Ridge (12d)
    best_lam, ridge_results = choose_ridge_lambda(
        X_train, y_train_log, y_train_eur, tr, split_name, "geo_plz"
    )
    w_ridge = solve_ridge(X_train, y_train_log, best_lam)
    pred_ridge_log = X_test @ w_ridge
    mae_ridge, ci_lo_r, ci_hi_r = bootstrap_mae_ci(
        y_test_eur, pred_ridge_log
    )

    # Build evaluation rows (all + studio, with city buckets on postcode split)
    buckets = _city_bucket_from_counts(te["regio2"], city_counts)
    studio = studio_mask(te).to_numpy()

    model_preds = [
        ("baseline_city_median_rpm2_x_size", pred_b2),
        ("linear_normal_eq", pred_lin_log),
        ("gradient_descent", pred_gd_log),
        (f"ridge_lambda_{best_lam}", pred_ridge_log),
    ]

    for model_name, pred_log_or_eur in model_preds:
        if model_name.startswith("baseline"):
            pred_eur = np.asarray(pred_log_or_eur, dtype=float)
        else:
            pred_eur = np.exp(np.asarray(pred_log_or_eur, dtype=float))

        subsets = [("all", np.ones(len(te), dtype=bool))]
        if studio.sum() > 0:
            subsets.append(("studio", studio))

        for subset_name, subset_mask in subsets:
            if run_solver_check:
                bucket_list = ["all", "<100", "100-299", ">=300"]
            else:
                bucket_list = ["all"]

            for b in bucket_list:
                if b == "all":
                    mask = subset_mask
                else:
                    mask = subset_mask & (buckets == b).to_numpy()

                if mask.sum() == 0:
                    continue
                y_t = y_test_eur[mask]
                y_p = pred_eur[mask]
                rows.append({
                    "split": split_name,
                    "model": model_name,
                    "subset": subset_name,
                    "city_bucket": b,
                    "n": int(mask.sum()),
                    "mae_eur": round(float(np.mean(np.abs(y_t - y_p))), 2),
                    "mape_pct": round(
                        float(
                            np.mean(
                                np.abs(y_t - y_p)
                                / np.where(y_t != 0, y_t, 1.0)
                            )
                            * 100.0
                        ),
                        2,
                    ),
                })

    notes.append(
        f"{split_name} linear MAE={mae_lin:.2f} EUR "
        f"CI=({ci_lo_lin:.2f},{ci_hi_lin:.2f}); "
        f"GD MAE={mae_gd:.2f}; "
        f"Ridge(lambda={best_lam}) MAE={mae_ridge:.2f} "
        f"CI=({ci_lo_r:.2f},{ci_hi_r:.2f})"
    )
    return rows, notes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    all_rows: list[dict] = []
    all_notes: list[str] = []

    # 1. Postcode split (main Stage 4 gate: beat 129.27 all / 103.78 studio)
    tr_post, te_post = split_by_postcode(df)
    r, n = evaluate_split_models(
        "postcode",
        tr_post,
        te_post,
        city_counts,
        run_solver_check=True,
        run_gd_plots=True,
    )
    all_rows.extend(r)
    all_notes.extend(n)

    # 2. City split (strict unseen cities)
    tr_city, te_city = split_by_city(df)
    r, n = evaluate_split_models(
        "city",
        tr_city,
        te_city,
        city_counts,
        run_solver_check=False,
        run_gd_plots=False,
    )
    all_rows.extend(r)
    all_notes.extend(n)

    # 3. Forward time split
    tr_time, te_time = split_forward_time(df)
    r, n = evaluate_split_models(
        "time_forward",
        tr_time,
        te_time,
        city_counts,
        run_solver_check=False,
        run_gd_plots=False,
    )
    all_rows.extend(r)
    all_notes.extend(n)

    report_df = pd.DataFrame(all_rows)

    # Print compact main table: postcode split all & studio for all models
    print("\n=== STAGE 4 RESULTS (POSTCODE SPLIT: ALL & STUDIO) ===")
    post_main = report_df[
        (report_df["split"] == "postcode")
        & (report_df["city_bucket"] == "all")
    ]
    print(post_main.to_string(index=False))

    # Print postcode per-city-bucket table
    print("\n=== STAGE 4 RESULTS (POSTCODE SPLIT: CITY BUCKETS) ===")
    post_buckets = report_df[
        (report_df["split"] == "postcode")
        & (report_df["city_bucket"] != "all")
    ]
    print(post_buckets.to_string(index=False))

    # Print city and time splits (all & studio)
    print("\n=== STAGE 4 RESULTS (CITY & TIME SPLITS) ===")
    other = report_df[
        (report_df["split"] != "postcode")
        & (report_df["city_bucket"] == "all")
    ]
    print(other.to_string(index=False))

    print("\n=== STAGE 4 NOTES ===")
    for note in all_notes:
        print("[stage4]", note)

    # Save CSVs and summary
    out_csv = config.REPORTS_DIR / "linear_models_report.csv"
    report_df.to_csv(out_csv, index=False)
    out_txt = config.REPORTS_DIR / "linear_models_summary.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        f.write("STAGE 4 LINEAR MODELS REPORT\n")
        f.write("============================\n\n")
        f.write(report_df.to_string(index=False))
        f.write("\n\nNOTES\n-----\n")
        f.write("\n".join(all_notes) + "\n")
    print(f"[save] {out_csv}")
    print(f"[save] {out_txt}")

    # Gate check: Linear/Ridge must beat baseline on postcode split (all + studio)
    post_all = report_df[
        (report_df["split"] == "postcode")
        & (report_df["subset"] == "all")
        & (report_df["city_bucket"] == "all")
    ]
    base_mae = float(
        post_all.loc[
            post_all["model"] == "baseline_city_median_rpm2_x_size",
            "mae_eur",
        ].iloc[0]
    )
    lin_mae = float(
        post_all.loc[
            post_all["model"] == "linear_normal_eq", "mae_eur"
        ].iloc[0]
    )
    print(
        f"[gate] postcode all MAE: baseline={base_mae:.2f} EUR, "
        f"linear={lin_mae:.2f} EUR"
    )
    assert lin_mae < base_mae, "Linear did not beat baseline on postcode split"

    print("[test] all Stage 4 assertions passed")


if __name__ == "__main__":
    main()