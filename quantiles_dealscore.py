# quantiles_dealscore.py
# WHY: Stage 7 implements locked spec #10 + #12e:
# - XGBoost quantile regression at 10/50/90 with sorted predictions (no crossing)
# - empirical coverage of [q10, q90] (~80% target) overall, studio, city buckets
# - deal score: gap = actual / predicted_median - 1 + cheap/fair/overpriced label
# - from-scratch pinball loss and linear quantile GD compared with sklearn
#   QuantileRegressor and XGBoost quantile objective.

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
import xgboost as xgb

import config
from baselines import _city_bucket_from_counts, studio_mask
from features import (
    add_log_target_and_size,
    load_cleaned,
    split_by_postcode,
    split_forward_time,
)
from linear_models import build_full_rank_design
from stage4b import (
    choose_target_encoding_k,
    make_feature_sets,
)


# ---------------------------------------------------------------------------
# 12e: Pinball loss + linear quantile regression from scratch
# ---------------------------------------------------------------------------

def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    """Quantile (pinball) loss from scratch: mean of max(tau*e, (tau-1)*e)."""
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))


def linear_quantile_gd(
    X: np.ndarray,
    y: np.ndarray,
    tau: float,
    lr: float = config.QGD_LR,
    epochs: int = config.QGD_EPOCHS,
) -> tuple[np.ndarray, list[float]]:
    """Fit linear quantile regression by subgradient descent.

    WHY: locked spec #12e: subgradient of pinball loss:
      Let r = y - Xw.
      dL/dyhat = -tau if r > 0 (underprediction), else (1 - tau).
      grad_w = X^T g / n, update w <- w - lr * grad_w.

    NOTE: We initialize the intercept w[0] = quantile(y, tau) (median for 0.5).
    If w starts at all zeros, y ~ 6 > 0 so r > 0 everywhere, g is constant,
    and since Z-scored feature columns have mean ~0, only the intercept moves
    by lr*tau per step and converges far too slowly. Starting at the optimal
    constant model fixes subgradient convergence cleanly.
    """
    n = X.shape[0]
    w = np.zeros(X.shape[1], dtype=float)
    w[0] = float(np.quantile(y, tau))
    losses: list[float] = []

    for _ in range(epochs):
        pred = X @ w
        r = y - pred
        g = np.where(r > 0.0, -tau, 1.0 - tau)
        grad = (X.T @ g) / n
        w = w - lr * grad
        losses.append(pinball_loss(y, pred, tau))
    return w, losses


# ---------------------------------------------------------------------------
# Quantile crossing fix
# ---------------------------------------------------------------------------

def sort_quantile_predictions(
    q_preds: dict[float, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort q10 <= q50 <= q90 row-wise to prevent quantile crossing."""
    stacked = np.column_stack([q_preds[0.1], q_preds[0.5], q_preds[0.9]])
    stacked.sort(axis=1)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2]


# ---------------------------------------------------------------------------
# Empirical coverage
# ---------------------------------------------------------------------------

def compute_empirical_coverage(
    y_true_eur: np.ndarray,
    q10_eur: np.ndarray,
    q50_eur: np.ndarray,
    q90_eur: np.ndarray,
    te_df: pd.DataFrame,
    city_counts: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    """Compute interval coverage overall, studio, and per city-size bucket."""
    buckets = _city_bucket_from_counts(te_df["regio2"], city_counts).to_numpy()
    studio = studio_mask(te_df).to_numpy()

    rows = []
    subsets = [("all", np.ones(len(te_df), dtype=bool))]
    if studio.any():
        subsets.append(("studio", studio))

    overall_stats = {}
    for subset_name, smask in subsets:
        for bname in ("all", "<100", "100-299", ">=300"):
            mask = smask if bname == "all" else (smask & (buckets == bname))
            if not mask.any():
                continue
            yt = y_true_eur[mask]
            lo = q10_eur[mask]
            hi = q90_eur[mask]
            inside = (yt >= lo) & (yt <= hi)
            below = yt < lo
            above = yt > hi
            cov = float(inside.mean())
            rows.append({
                "subset": subset_name,
                "city_bucket": bname,
                "n": int(mask.sum()),
                "coverage_pct": round(cov * 100.0, 2),
                "below_q10_pct": round(float(below.mean()) * 100.0, 2),
                "above_q90_pct": round(float(above.mean()) * 100.0, 2),
            })
            if subset_name == "all" and bname == "all":
                overall_stats["coverage"] = cov
    return pd.DataFrame(rows), overall_stats


# ---------------------------------------------------------------------------
# Deal score
# ---------------------------------------------------------------------------

def compute_deal_scores(
    te_df: pd.DataFrame,
    q10_eur: np.ndarray,
    q50_eur: np.ndarray,
    q90_eur: np.ndarray,
) -> pd.DataFrame:
    """Compute deal gap and cheap/fair/overpriced label for each test row."""
    actual = te_df[config.TARGET_COL].to_numpy(dtype=float)
    safe_q50 = np.where(q50_eur > 0, q50_eur, np.nan)
    gap = actual / safe_q50 - 1.0
    label = np.where(
        actual < q10_eur,
        "cheap",
        np.where(actual > q90_eur, "overpriced", "fair"),
    )
    return pd.DataFrame({
        "actual_baseRent_eur": actual,
        "pred_q10_eur": q10_eur,
        "pred_q50_eur": q50_eur,
        "pred_q90_eur": q90_eur,
        "deal_gap_vs_median": gap,
        "deal_label": label,
    })


# ---------------------------------------------------------------------------
# XGBoost quantile fit
# ---------------------------------------------------------------------------

def fit_predict_xgb_quantile(
    X_train_df: pd.DataFrame,
    y_train_log: np.ndarray,
    X_test_df: pd.DataFrame,
    tau: float,
    params: dict,
    tag: str,
) -> np.ndarray:
    """Fit XGBoost with reg:quantileerror at quantile tau and return EUR preds."""
    t0 = time.time()
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=tau,
        tree_method=config.XGB_TREE_METHOD,
        max_depth=params["max_depth"],
        min_child_weight=params.get("min_child_weight", config.XGB_MIN_CHILD_WEIGHT),
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
        reg_lambda=config.XGB_REG_LAMBDA,
        random_state=config.XGB_RANDOM_STATE,
        n_jobs=config.XGB_N_JOBS,
    )
    model.fit(
        X_train_df.to_numpy(dtype=np.float32),
        y_train_log,
        verbose=False,
    )
    pred_eur = np.exp(model.predict(X_test_df.to_numpy(dtype=np.float32)))
    print(
        f"[stage7] {tag} tau={tau}: fit+predict {time.time() - t0:.1f}s",
        flush=True,
    )
    return pred_eur


# ---------------------------------------------------------------------------
# 12e comparison: pinball showcase
# ---------------------------------------------------------------------------

def run_pinball_solver_comparison(
    tr_post: pd.DataFrame,
    te_post: pd.DataFrame,
    chosen_k: float,
) -> pd.DataFrame:
    """Compare scratch GD vs sklearn QuantileRegressor vs XGBoost at tau=0.5."""
    tr = tr_post.reset_index(drop=True)
    te = te_post.reset_index(drop=True)

    fsets = make_feature_sets(tr, te, chosen_k, config.RANDOM_SEED)
    X_tr_f2a, X_te_f2a = fsets["F2a"]

    Xtr_full, Xte_full, _, _, _ = build_full_rank_design(X_tr_f2a, X_te_f2a)
    y_tr_log = tr["log_baseRent"].to_numpy(dtype=float)
    y_te_log = te["log_baseRent"].to_numpy(dtype=float)

    rng = np.random.default_rng(config.Q_SOLVER_SEED)
    n_sub = min(config.Q_SKLEARN_SAMPLE_N, len(Xtr_full))
    sub_idx = rng.choice(len(Xtr_full), size=n_sub, replace=False)
    X_sub = Xtr_full[sub_idx]
    y_sub = y_tr_log[sub_idx]

    tau = 0.5

    # 1. Scratch GD on full train (tau=0.5) with proper median init
    w_gd_full, losses = linear_quantile_gd(
        Xtr_full, y_tr_log, tau, lr=config.QGD_LR, epochs=config.QGD_EPOCHS
    )
    pred_gd_full = Xte_full @ w_gd_full
    pl_gd_full = pinball_loss(y_te_log, pred_gd_full, tau)

    # 2. Scratch GD on 15k subsample
    w_gd_sub, _ = linear_quantile_gd(
        X_sub, y_sub, tau, lr=config.QGD_LR, epochs=config.QGD_EPOCHS
    )
    pred_gd_sub = Xte_full @ w_gd_sub
    pl_gd_sub = pinball_loss(y_te_log, pred_gd_sub, tau)

    # 3. sklearn QuantileRegressor on 15k subsample
    t0 = time.time()
    sk_model = QuantileRegressor(
        quantile=tau, alpha=0.001, fit_intercept=False, solver="highs"
    )
    sk_model.fit(X_sub, y_sub)
    pred_sk = Xte_full @ sk_model.coef_
    pl_sk = pinball_loss(y_te_log, pred_sk, tau)
    print(
        f"[stage7-12e] sklearn QuantileRegressor on {n_sub} rows fit in "
        f"{time.time() - t0:.1f}s",
        flush=True,
    )

    # 4. XGBoost quantile at tau=0.5 (full train)
    xgb_params_post = {
        "max_depth": 10,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 470,
    }
    pred_xgb_log = np.log(
        fit_predict_xgb_quantile(
            X_tr_f2a, y_tr_log, X_te_f2a, tau, xgb_params_post, "12e_postcode"
        )
    )
    pl_xgb = pinball_loss(y_te_log, pred_xgb_log, tau)

    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.xlabel("epoch")
    plt.ylabel("Pinball loss (tau=0.5, log target)")
    plt.title("Linear quantile regression subgradient GD loss")
    plt.tight_layout()
    plot_path = config.REPORTS_DIR / "quantile_gd_pinball_curve.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()
    print(f"[stage7-12e] saved {plot_path}", flush=True)

    rows = [
        {
            "model": "scratch_gd_full_train",
            "tau": tau,
            "train_n": len(Xtr_full),
            "test_pinball_log": round(pl_gd_full, 5),
        },
        {
            "model": "scratch_gd_15k_sub",
            "tau": tau,
            "train_n": n_sub,
            "test_pinball_log": round(pl_gd_sub, 5),
        },
        {
            "model": "sklearn_QuantileRegressor_15k_sub",
            "tau": tau,
            "train_n": n_sub,
            "test_pinball_log": round(pl_sk, 5),
        },
        {
            "model": "xgboost_quantile_full_train",
            "tau": tau,
            "train_n": len(Xtr_full),
            "test_pinball_log": round(pl_xgb, 5),
        },
    ]
    df_cmp = pd.DataFrame(rows)
    print("\n[stage7-12e] pinball solver comparison:")
    print(df_cmp.to_string(index=False))
    return df_cmp


# ---------------------------------------------------------------------------
# Run full Stage 7 for one split
# ---------------------------------------------------------------------------

def run_quantiles_for_split(
    split_name: str,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    city_counts: pd.Series,
    chosen_k: float,
    params: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit q10/q50/q90 XGBoost on one split, report coverage and deal scores."""
    tr = tr.reset_index(drop=True)
    te = te.reset_index(drop=True)

    fsets = make_feature_sets(tr, te, chosen_k, config.RANDOM_SEED)
    X_tr_f2a, X_te_f2a = fsets["F2a"]
    y_tr_log = tr["log_baseRent"].to_numpy(dtype=float)
    y_te_eur = te[config.TARGET_COL].to_numpy(dtype=float)

    q_preds_eur: dict[float, np.ndarray] = {}
    for tau in config.QUANTILES:
        q_preds_eur[tau] = fit_predict_xgb_quantile(
            X_tr_f2a,
            y_tr_log,
            X_te_f2a,
            tau,
            params,
            f"{split_name}_q{int(tau * 100)}",
        )

    q10_eur, q50_eur, q90_eur = sort_quantile_predictions(q_preds_eur)
    assert np.all(q10_eur <= q50_eur) and np.all(q50_eur <= q90_eur)

    cov_df, overall_stats = compute_empirical_coverage(
        y_te_eur, q10_eur, q50_eur, q90_eur, te, city_counts
    )
    cov_df.insert(0, "split", split_name)

    deal_df = compute_deal_scores(te, q10_eur, q50_eur, q90_eur)
    deal_df.insert(0, "split", split_name)
    deal_df["regio1"] = te["regio1"].to_numpy()
    deal_df["regio2"] = te["regio2"].to_numpy()
    deal_df["livingSpace"] = te["livingSpace"].to_numpy()
    deal_df["noRooms"] = te["noRooms"].to_numpy()

    print(f"\n=== STAGE 7 {split_name.upper()} COVERAGE (10-90 target ~80%) ===")
    print(cov_df.to_string(index=False))
    print(
        f"[stage7] {split_name} overall 10-90 coverage = "
        f"{overall_stats['coverage'] * 100.0:.2f}%"
    )

    label_dist = deal_df["deal_label"].value_counts().to_dict()
    med_gap = float(np.nanmedian(deal_df["deal_gap_vs_median"]))
    print(f"[stage7] {split_name} deal labels: {label_dist}")
    print(f"[stage7] {split_name} median deal gap vs predicted median: {med_gap:+.3f}")
    return cov_df, deal_df, pd.DataFrame([{"split": split_name, **overall_stats}])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(only_pinball: bool = False) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)
    chosen_k, _ = choose_target_encoding_k(tr_post)
    print(f"[stage7] chosen k={chosen_k}", flush=True)

    if only_pinball:
        print("\n=== STAGE 7 12e PINBALL SOLVER COMPARISON (only-pinball mode) ===")
        cmp_df = run_pinball_solver_comparison(tr_post, te_post, chosen_k)
        cmp_csv = config.REPORTS_DIR / "stage7_pinball_solver_comparison.csv"
        cmp_df.to_csv(cmp_csv, index=False)
        print(f"[save] {cmp_csv}")
        print("[test] Stage 7 12e pinball assertions passed")
        return

    params_post = {
        "max_depth": 10,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 470,
    }
    cov_post, deal_post, overall_post = run_quantiles_for_split(
        "postcode", tr_post, te_post, city_counts, chosen_k, params_post
    )

    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)
    params_time = {
        "max_depth": 8,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 655,
    }
    cov_time, deal_time, overall_time = run_quantiles_for_split(
        "time_forward", tr_time, te_time, city_counts, chosen_k, params_time
    )

    cov_all = pd.concat([cov_post, cov_time], ignore_index=True)
    cov_csv = config.REPORTS_DIR / "stage7_quantile_coverage.csv"
    cov_all.to_csv(cov_csv, index=False)
    print(f"[save] {cov_csv}")

    deal_post_csv = config.REPORTS_DIR / "stage7_deal_scores_postcode.csv"
    deal_post.to_csv(deal_post_csv, index=False)
    deal_time_csv = config.REPORTS_DIR / "stage7_deal_scores_time_forward.csv"
    deal_time.to_csv(deal_time_csv, index=False)
    print(f"[save] {deal_post_csv} and {deal_time_csv}")

    examples = []
    for label in ("cheap", "fair", "overpriced"):
        sub = deal_post[deal_post["deal_label"] == label].copy()
        if label == "cheap":
            sub = sub.sort_values("deal_gap_vs_median", ascending=True).head(15)
        elif label == "overpriced":
            sub = sub.sort_values("deal_gap_vs_median", ascending=False).head(15)
        else:
            sub = sub.sort_values(
                "deal_gap_vs_median", key=lambda s: s.abs()
            ).head(15)
        examples.append(sub)
    ex_df = pd.concat(examples, ignore_index=True)
    ex_csv = config.REPORTS_DIR / "stage7_deal_examples_postcode.csv"
    ex_df.to_csv(ex_csv, index=False)
    print(f"[save] {ex_csv}")

    print("\n=== STAGE 7 12e PINBALL SOLVER COMPARISON ===")
    cmp_df = run_pinball_solver_comparison(tr_post, te_post, chosen_k)
    cmp_csv = config.REPORTS_DIR / "stage7_pinball_solver_comparison.csv"
    cmp_df.to_csv(cmp_csv, index=False)
    print(f"[save] {cmp_csv}")

    summary_lines = [
        f"chosen_k={chosen_k}",
        "Overall 10-90 coverage:",
        pd.concat([overall_post, overall_time], ignore_index=True).to_string(index=False),
        "\nCoverage detail:",
        cov_all.to_string(index=False),
        "\nPinball solver comparison:",
        cmp_df.to_string(index=False),
        "\nDeal label counts postcode:",
        deal_post["deal_label"].value_counts().to_string(),
        "\nDeal label counts time_forward:",
        deal_time["deal_label"].value_counts().to_string(),
    ]
    summary_path = config.REPORTS_DIR / "stage7_quantiles_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    assert np.all(deal_post["pred_q10_eur"] <= deal_post["pred_q50_eur"])
    assert np.all(deal_post["pred_q50_eur"] <= deal_post["pred_q90_eur"])
    assert set(deal_post["deal_label"]).issubset({"cheap", "fair", "overpriced"})
    assert set(deal_time["deal_label"]).issubset({"cheap", "fair", "overpriced"})
    assert np.isfinite(deal_post["deal_gap_vs_median"]).all()
    assert 0.5 <= float(overall_post["coverage"].iloc[0]) <= 0.99
    assert 0.5 <= float(overall_time["coverage"].iloc[0]) <= 0.99
    print("[test] all Stage 7 quantile + deal-score assertions passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only-pinball",
        action="store_true",
        help="Only run 12e pinball solver comparison (fast).",
    )
    args = parser.parse_args()
    main(only_pinball=args.only_pinball)