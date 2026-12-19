# xgboost_models.py
# WHY: Stage 5 trains XGBoost Regressor on log(baseRent) across feature sets
# F0, F1, F2a, F2b, tunes depth/learning-rate with 5-fold GroupKFold by
# postcode on train only, and compares honestly with Stage 4 linear models
# and baselines on postcode and forward-time splits, all/studio, city buckets,
# and row/cluster bootstrap CIs.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError(
        "xgboost is not installed. Run: python -m pip install xgboost"
    ) from exc

import config
from baselines import (
    fit_city_median_rent_per_m2,
    predict_city_median_rent_per_m2,
    studio_mask,
)
from features import (
    add_log_target_and_size,
    group_kfold_indices,
    load_cleaned,
    split_by_postcode,
    split_forward_time,
)
from stage4b import (
    choose_target_encoding_k,
    evaluate_model_rows,
    make_feature_sets,
)


# ---------------------------------------------------------------------------
# Feature sanity check
# ---------------------------------------------------------------------------

def assert_no_nans(X: pd.DataFrame, name: str) -> None:
    """Fail loudly if any feature matrix contains NaN/inf.

    WHY: XGBoost can handle NaNs natively, but our encoder/imputation/target
    encoding should already produce clean numeric matrices. Silent NaNs from
    an encoding bug would hide a feature-pipeline problem.
    """
    n_nan = int(X.isna().sum().sum())
    n_inf = int(np.isinf(X.to_numpy(dtype=float)).sum())
    if n_nan > 0 or n_inf > 0:
        raise AssertionError(
            f"{name} contains NaNs={n_nan}, infs={n_inf}"
        )


# ---------------------------------------------------------------------------
# XGBoost CV tuning (5-fold GroupKFold by postcode on train only)
# ---------------------------------------------------------------------------

def tune_xgboost_groupkfold(
    X_train_df: pd.DataFrame,
    y_train_log: np.ndarray,
    train_df: pd.DataFrame,
    split_name: str,
) -> tuple[dict, pd.DataFrame]:
    """Grid-search depth and learning_rate with 5-fold GroupKFold by postcode.

    WHY: locked spec requires GroupKFold tuning, never random row splits.
    Early stopping determines n_estimators per fold; validation MAE is
    computed in euros after exp(pred_log) so grid choice matches our metric.
    """
    y_train_eur = train_df[config.TARGET_COL].to_numpy(dtype=float)
    X_vals = X_train_df.to_numpy(dtype=np.float32)

    rows = []
    for max_depth in config.XGB_MAX_DEPTH_GRID:
        for lr in config.XGB_LR_GRID:
            fold_maes = []
            fold_best_iters = []

            for fold, tr_idx, val_idx in group_kfold_indices(
                train_df, "geo_plz", config.N_FOLDS, config.RANDOM_SEED
            ):
                X_tr_f = X_vals[tr_idx]
                y_tr_f = y_train_log[tr_idx]
                X_val_f = X_vals[val_idx]
                y_val_log = y_train_log[val_idx]
                y_val_eur = y_train_eur[val_idx]

                model = xgb.XGBRegressor(
                    objective="reg:squarederror",
                    eval_metric="mae",
                    tree_method=config.XGB_TREE_METHOD,
                    max_depth=max_depth,
                    learning_rate=lr,
                    n_estimators=config.XGB_N_ESTIMATORS_MAX,
                    subsample=config.XGB_SUBSAMPLE,
                    colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
                    min_child_weight=config.XGB_MIN_CHILD_WEIGHT,
                    reg_lambda=config.XGB_REG_LAMBDA,
                    random_state=config.XGB_RANDOM_STATE,
                    n_jobs=config.XGB_N_JOBS,
                    early_stopping_rounds=config.XGB_EARLY_STOPPING_ROUNDS,
                )
                model.fit(
                    X_tr_f,
                    y_tr_f,
                    eval_set=[(X_val_f, y_val_log)],
                    verbose=False,
                )
                pred_log = model.predict(X_val_f)
                pred_eur = np.exp(pred_log)
                mae = float(np.mean(np.abs(pred_eur - y_val_eur)))
                fold_maes.append(mae)
                fold_best_iters.append(
                    int(getattr(model, "best_iteration", config.XGB_N_ESTIMATORS_MAX))
                )

            mean_mae = float(np.mean(fold_maes))
            mean_iters = int(np.mean(fold_best_iters))
            rows.append({
                "split": split_name,
                "max_depth": max_depth,
                "learning_rate": lr,
                "mean_val_mae_eur": round(mean_mae, 2),
                "mean_best_iteration": mean_iters,
            })
            print(
                f"[stage5] {split_name} depth={max_depth} lr={lr} "
                f"val_MAE={mean_mae:.2f} EUR mean_iters={mean_iters}"
            )

    grid_df = pd.DataFrame(rows)
    best_row = grid_df.loc[grid_df["mean_val_mae_eur"].idxmin()]
    best_params = {
        "max_depth": int(best_row["max_depth"]),
        "learning_rate": float(best_row["learning_rate"]),
        "n_estimators": int(max(100, best_row["mean_best_iteration"])),
    }
    print(
        f"[stage5] {split_name} best params: {best_params} "
        f"(val_MAE={best_row['mean_val_mae_eur']:.2f} EUR)"
    )
    return best_params, grid_df


# ---------------------------------------------------------------------------
# Fit final XGBoost on full train with tuned params and predict test
# ---------------------------------------------------------------------------

def fit_predict_xgboost(
    X_train_df: pd.DataFrame,
    y_train_log: np.ndarray,
    X_test_df: pd.DataFrame,
    params: dict,
) -> tuple[xgb.XGBRegressor, np.ndarray]:
    """Fit final XGBoost on full training split and return test preds in euros.

    WHY: n_estimators comes from GroupKFold early-stopping average, so we
    do not need a validation set for the final fit; we train on all train rows.
    """
    X_tr = X_train_df.to_numpy(dtype=np.float32)
    X_te = X_test_df.to_numpy(dtype=np.float32)

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        tree_method=config.XGB_TREE_METHOD,
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
        min_child_weight=config.XGB_MIN_CHILD_WEIGHT,
        reg_lambda=config.XGB_REG_LAMBDA,
        random_state=config.XGB_RANDOM_STATE,
        n_jobs=config.XGB_N_JOBS,
    )
    model.fit(X_tr, y_train_log, verbose=False)
    pred_log = model.predict(X_te)
    return model, np.exp(pred_log)


# ---------------------------------------------------------------------------
# Feature importance plot
# ---------------------------------------------------------------------------

def save_feature_importance(
    model: xgb.XGBRegressor,
    feature_names: list[str],
    tag: str,
) -> None:
    """Save top-N feature importances (gain) as PNG and CSV.

    WHY: feature importance explains what drives rent in the model and is
    useful for README/viva.
    """
    importances = model.feature_importances_
    df_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    top_n = config.XGB_FEATURE_IMPORTANCE_TOP_N
    top = df_imp.head(top_n)

    csv_path = config.REPORTS_DIR / f"xgb_feature_importance_{tag}.csv"
    df_imp.to_csv(csv_path, index=False)

    plt.figure(figsize=(8, max(4, 0.3 * top_n)))
    plt.barh(top["feature"][::-1], top["importance"][::-1])
    plt.xlabel("Importance (gain)")
    plt.title(f"XGBoost top {top_n} features ({tag})")
    plt.tight_layout()
    png_path = config.REPORTS_DIR / f"xgb_feature_importance_{tag}.png"
    plt.savefig(png_path, dpi=120)
    plt.close()
    print(f"[stage5] saved {png_path} and {csv_path}")


# ---------------------------------------------------------------------------
# Run one split across feature sets
# ---------------------------------------------------------------------------

def run_xgboost_for_split(
    split_name: str,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    city_counts: pd.Series,
    chosen_k: float,
    seed: int,
) -> tuple[list[dict], pd.DataFrame]:
    """Run baseline + XGBoost on F0, F1, F2a, F2b for one split.

    WHY: returns report rows and tuning grid table so we can compare all
    feature sets honestly against linear F2a and baseline.
    """
    tr = tr.reset_index(drop=True)
    te = te.reset_index(drop=True)

    fsets = make_feature_sets(tr, te, chosen_k, seed)
    y_train_log = tr["log_baseRent"].to_numpy(dtype=float)
    clusters = te["geo_plz"].fillna("__MISSING_CLUSTER__").astype(str).to_numpy()

    rows: list[dict] = []
    grid_tables: list[pd.DataFrame] = []

    # Baseline row for context
    tables = fit_city_median_rent_per_m2(tr)
    pred_base = predict_city_median_rent_per_m2(te, tables)
    rows.extend(
        evaluate_model_rows(
            split_name,
            "baseline_city_median_rpm2_x_size",
            te,
            pred_base,
            city_counts,
            clusters,
            seed,
        )
    )

    for fname in ("F0", "F1", "F2a", "F2b"):
        X_tr_df, X_te_df = fsets[fname]
        assert_no_nans(X_tr_df, f"{split_name}_{fname}_train")
        assert_no_nans(X_te_df, f"{split_name}_{fname}_test")

        print(
            f"[stage5] {split_name} {fname}: "
            f"train={X_tr_df.shape} test={X_te_df.shape}"
        )

        params, grid_df = tune_xgboost_groupkfold(
            X_tr_df, y_train_log, tr, f"{split_name}_{fname}"
        )
        grid_tables.append(grid_df)

        model, pred_eur = fit_predict_xgboost(
            X_tr_df, y_train_log, X_te_df, params
        )

        if fname == "F2a":
            save_feature_importance(
                model, list(X_tr_df.columns), f"{split_name}_{fname}"
            )

        rows.extend(
            evaluate_model_rows(
                split_name,
                f"xgboost_{fname}",
                te,
                pred_eur,
                city_counts,
                clusters,
                seed,
            )
        )

    all_grid = pd.concat(grid_tables, ignore_index=True)
    return rows, all_grid


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines: list[str] = []

    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    # --- Postcode split (main gate) ---
    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)

    chosen_k, k_df = choose_target_encoding_k(tr_post)
    print(f"[stage5] chosen k for target encoding: {chosen_k}")

    post_rows, post_grid = run_xgboost_for_split(
        "postcode",
        tr_post,
        te_post,
        city_counts,
        chosen_k,
        config.RANDOM_SEED,
    )

    # --- Forward-time split ---
    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)

    time_rows, time_grid = run_xgboost_for_split(
        "time_forward",
        tr_time,
        te_time,
        city_counts,
        chosen_k,
        config.RANDOM_SEED,
    )

    report_df = pd.DataFrame(post_rows + time_rows)
    grid_df = pd.concat([post_grid, time_grid], ignore_index=True)

    # Save outputs
    report_csv = config.REPORTS_DIR / "stage5_xgboost_report.csv"
    report_df.to_csv(report_csv, index=False)
    grid_csv = config.REPORTS_DIR / "stage5_xgboost_tuning_grid.csv"
    grid_df.to_csv(grid_csv, index=False)
    print(f"[save] {report_csv}")
    print(f"[save] {grid_csv}")

    # Compact headline table: postcode & time, all & studio overall
    print("\n=== STAGE 5 XGBOOST RESULTS (ALL & STUDIO, OVERALL) ===")
    headline = report_df[
        (report_df["city_bucket"] == "all")
        & (report_df["subset"].isin(["all", "studio"]))
    ]
    print(headline.to_string(index=False))

    print("\n=== STAGE 5 XGBOOST RESULTS (POSTCODE CITY BUCKETS, ALL) ===")
    buckets = report_df[
        (report_df["split"] == "postcode")
        & (report_df["subset"] == "all")
        & (report_df["city_bucket"] != "all")
    ]
    print(buckets.to_string(index=False))

    # Save summary text
    summary_lines.append(f"chosen_k={chosen_k}")
    summary_lines.append("\nHeadline results (overall):")
    summary_lines.append(headline.to_string(index=False))
    summary_lines.append("\nPostcode city buckets:")
    summary_lines.append(buckets.to_string(index=False))
    summary_lines.append("\nTuning grid:")
    summary_lines.append(grid_df.to_string(index=False))
    summary_path = config.REPORTS_DIR / "stage5_xgboost_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    # Basic assertions and gate check
    assert len(report_df) > 0
    assert np.isfinite(report_df["mae_eur"].dropna()).all()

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
    best_xgb_row = post_all.loc[
        post_all["model"].str.startswith("xgboost_")
    ].sort_values("mae_eur").iloc[0]
    print(
        f"[gate] postcode all MAE: baseline={base_mae:.2f} EUR, "
        f"best {best_xgb_row['model']}={best_xgb_row['mae_eur']:.2f} EUR"
    )
    assert float(best_xgb_row["mae_eur"]) < base_mae, (
        "XGBoost did not beat baseline on postcode split"
    )
    print("[test] all Stage 5 XGBoost assertions passed")


if __name__ == "__main__":
    main()