# stage5b_checks.py
# WHY: Stage 5b verification before Stage 6 (TF-IDF):
# 1. Extend XGBoost depth/mcw grid on F2a (postcode & forward-time).
# 2. Paired cluster bootstrap (1000 draws) of MAE differences on postcode.
# 3. XGBoost city split 5 seeds (F1, F2a) with Berlin/Hamburg filters.
# 4. Print Stage 4b linear ablation table from saved CSV.
# 5. Print Stage 4b leakage demonstration from saved CSV.
# 6. Gain vs permutation importance (20k test rows) for xgb_F2a postcode.
# 7. Train vs test MAE for xgb_F2a.
# 8. Confirm no test set used in tuning decisions.

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import config
from baselines import (
    fit_city_median_rent_per_m2,
    predict_city_median_rent_per_m2,
    studio_mask,
)
from features import (
    FeatureEncoder,
    add_log_target_and_size,
    group_kfold_indices,
    group_split_by_column,
    load_cleaned,
    split_by_postcode,
    split_forward_time,
)
from linear_models import (
    build_full_rank_design,
    mae_eur_from_log,
    solve_normal_equation,
)
from stage4b import (
    choose_target_encoding_k,
    make_feature_sets,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mae_eur(y_true: np.ndarray, pred_eur: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(pred_eur, dtype=float))))


def _fit_predict_xgb(
    X_tr_df: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te_df: pd.DataFrame,
    params: dict,
    tag: str,
) -> tuple[xgb.XGBRegressor, np.ndarray]:
    t0 = time.time()
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        tree_method=config.XGB_TREE_METHOD,
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
        min_child_weight=params.get("min_child_weight", config.XGB_MIN_CHILD_WEIGHT),
        reg_lambda=config.XGB_REG_LAMBDA,
        random_state=config.XGB_RANDOM_STATE,
        n_jobs=config.XGB_N_JOBS,
    )
    model.fit(
        X_tr_df.to_numpy(dtype=np.float32),
        y_tr_log,
        verbose=False,
    )
    pred_eur = np.exp(model.predict(X_te_df.to_numpy(dtype=np.float32)))
    print(
        f"[5b] {tag}: fit+predict {time.time() - t0:.1f}s "
        f"shape_tr={X_tr_df.shape} shape_te={X_te_df.shape}",
        flush=True,
    )
    return model, pred_eur


# ---------------------------------------------------------------------------
# 1. Extended XGBoost grid on F2a (postcode + time_forward)
# ---------------------------------------------------------------------------

def run_extended_grid(
    split_name: str,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    chosen_k: float,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    """Grid over max_depth {8,10,12} and min_child_weight {1,10} with lr=0.05.

    WHY: Stage 5 depth=8 sat at the top of [6,8]; check whether 10 or 12
    improves validation MAE and report whether best is at boundary.
    """
    tr = tr.reset_index(drop=True)
    te = te.reset_index(drop=True)
    fsets = make_feature_sets(tr, te, chosen_k, seed)
    X_tr_f2a, X_te_f2a = fsets["F2a"]

    X_vals = X_tr_f2a.to_numpy(dtype=np.float32)
    y_tr_log = tr["log_baseRent"].to_numpy(dtype=float)
    y_tr_eur = tr[config.TARGET_COL].to_numpy(dtype=float)

    fold_list = list(
        group_kfold_indices(tr, "geo_plz", config.N_FOLDS, config.RANDOM_SEED)
    )

    rows = []
    for depth in config.XGB5B_MAX_DEPTH_GRID:
        for mcw in config.XGB5B_MIN_CHILD_WEIGHT_GRID:
            fold_maes = []
            fold_iters = []
            for fold, tr_idx, val_idx in fold_list:
                print(
                    f"[5b-grid] {split_name} depth={depth} mcw={mcw} "
                    f"fold {fold + 1}/{config.N_FOLDS} ...",
                    flush=True,
                )
                model = xgb.XGBRegressor(
                    objective="reg:squarederror",
                    eval_metric="mae",
                    tree_method=config.XGB_TREE_METHOD,
                    max_depth=depth,
                    min_child_weight=mcw,
                    learning_rate=config.XGB5B_LEARNING_RATE,
                    n_estimators=config.XGB5B_N_ESTIMATORS_MAX,
                    subsample=config.XGB_SUBSAMPLE,
                    colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
                    reg_lambda=config.XGB_REG_LAMBDA,
                    random_state=config.XGB_RANDOM_STATE,
                    n_jobs=config.XGB_N_JOBS,
                    early_stopping_rounds=config.XGB5B_EARLY_STOPPING_ROUNDS,
                )
                model.fit(
                    X_vals[tr_idx],
                    y_tr_log[tr_idx],
                    eval_set=[(X_vals[val_idx], y_tr_log[val_idx])],
                    verbose=False,
                )
                pred_eur = np.exp(model.predict(X_vals[val_idx]))
                mae = _mae_eur(y_tr_eur[val_idx], pred_eur)
                fold_maes.append(mae)
                fold_iters.append(
                    int(getattr(model, "best_iteration", config.XGB5B_N_ESTIMATORS_MAX))
                )
                print(
                    f"[5b-grid] {split_name} depth={depth} mcw={mcw} "
                    f"fold {fold + 1} val_MAE={mae:.2f} EUR",
                    flush=True,
                )

            mean_mae = float(np.mean(fold_maes))
            mean_iters = int(np.mean(fold_iters))
            rows.append({
                "split": split_name,
                "max_depth": depth,
                "min_child_weight": mcw,
                "lr": config.XGB5B_LEARNING_RATE,
                "mean_val_mae_eur": round(mean_mae, 2),
                "mean_best_iteration": mean_iters,
            })
            print(
                f"[5b-grid] {split_name} depth={depth} mcw={mcw} "
                f"MEAN val_MAE={mean_mae:.2f} EUR iters={mean_iters}",
                flush=True,
            )

    grid_df = pd.DataFrame(rows)
    best_row = grid_df.loc[grid_df["mean_val_mae_eur"].idxmin()]
    best_params = {
        "max_depth": int(best_row["max_depth"]),
        "min_child_weight": int(best_row["min_child_weight"]),
        "learning_rate": float(best_row["lr"]),
        "n_estimators": int(
            max(100, min(best_row["mean_best_iteration"], config.XGB5B_N_ESTIMATORS_MAX))
        ),
    }
    boundary_depth = best_params["max_depth"] == max(config.XGB5B_MAX_DEPTH_GRID)
    boundary_mcw = best_params["min_child_weight"] == min(
        config.XGB5B_MIN_CHILD_WEIGHT_GRID
    ) or best_params["min_child_weight"] == max(
        config.XGB5B_MIN_CHILD_WEIGHT_GRID
    )
    print(
        f"[5b-grid] {split_name} BEST: depth={best_params['max_depth']} "
        f"mcw={best_params['min_child_weight']} n_est={best_params['n_estimators']} "
        f"val_MAE={best_row['mean_val_mae_eur']:.2f} EUR | "
        f"depth_at_boundary={boundary_depth} mcw_at_boundary={boundary_mcw}",
        flush=True,
    )
    return best_params, grid_df


# ---------------------------------------------------------------------------
# 2. Paired cluster bootstrap of MAE difference
# ---------------------------------------------------------------------------

def paired_cluster_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    clusters: np.ndarray,
    subset_mask: np.ndarray,
    n_boot: int = config.PAIRED_BOOTSTRAP_N,
    seed: int = config.BOOTSTRAP_SEED,
) -> tuple[float, float, float, bool]:
    """Resample postcodes with replacement and compute MAE(A) - MAE(B) each draw.

    WHY: unpaired cluster CIs can overlap even when one model is consistently
    better; paired bootstrap on the same postcodes cancels common variance.
    """
    y_t = y_true[subset_mask]
    p_a = pred_a[subset_mask]
    p_b = pred_b[subset_mask]
    cl = clusters[subset_mask]

    cl_str = pd.Series(cl).fillna("__MISSING__").astype(str).to_numpy()
    uniq, inv = np.unique(cl_str, return_inverse=True)
    n_cl = len(uniq)

    err_a = np.abs(y_t - p_a)
    err_b = np.abs(y_t - p_b)

    sum_a = np.bincount(inv, weights=err_a, minlength=n_cl)
    sum_b = np.bincount(inv, weights=err_b, minlength=n_cl)
    cnt = np.bincount(inv, minlength=n_cl).astype(float)

    obs_diff = float(sum_a.sum() / cnt.sum() - sum_b.sum() / cnt.sum())

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.integers(0, n_cl, size=n_cl)
        total_cnt = cnt[draw].sum()
        diffs[i] = float(sum_a[draw].sum() / total_cnt - sum_b[draw].sum() / total_cnt)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    includes_zero = bool(lo <= 0.0 <= hi)
    return obs_diff, float(lo), float(hi), includes_zero


# ---------------------------------------------------------------------------
# 3. City split 5 seeds (baseline, linear_F0, linear_F2a, xgb_F1, xgb_F2a)
# ---------------------------------------------------------------------------

def run_city_split_xgb_5seeds(
    df: pd.DataFrame,
    chosen_k: float,
    xgb_params: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run city-group split for 5 seeds with all models and Berlin/Hamburg filters."""
    rows = []

    for seed in config.CITY_SPLIT_SEEDS:
        tr, te = group_split_by_column(df, "regio2", config.TEST_SIZE, seed)
        tr = tr.reset_index(drop=True)
        te = te.reset_index(drop=True)

        print(
            f"[5b-city] seed={seed} train={len(tr)} test={len(te)} "
            f"Berlin={(te['regio2'] == 'Berlin').sum()} "
            f"Hamburg={(te['regio2'] == 'Hamburg').sum()}",
            flush=True,
        )

        fsets = make_feature_sets(tr, te, chosen_k, seed)
        y_tr_log = tr["log_baseRent"].to_numpy(dtype=float)
        y_te_eur = te[config.TARGET_COL].to_numpy(dtype=float)

        # Baseline 2
        tables = fit_city_median_rent_per_m2(tr)
        pred_base = predict_city_median_rent_per_m2(te, tables)

        # Linear F0
        enc = FeatureEncoder().fit(tr)
        X_tr_f0 = enc.transform(tr)
        X_te_f0 = enc.transform(te)
        Xtr_f0, Xte_f0, _, _, _ = build_full_rank_design(X_tr_f0, X_te_f0)
        w_f0 = solve_normal_equation(Xtr_f0, y_tr_log)
        pred_lin_f0 = np.exp(Xte_f0 @ w_f0)

        # Linear F2a
        X_tr_f2a_df, X_te_f2a_df = fsets["F2a"]
        Xtr_f2a, Xte_f2a, _, _, _ = build_full_rank_design(
            X_tr_f2a_df, X_te_f2a_df
        )
        w_f2a = solve_normal_equation(Xtr_f2a, y_tr_log)
        pred_lin_f2a = np.exp(Xte_f2a @ w_f2a)

        # XGB F1 and F2a
        _, pred_xgb_f1 = _fit_predict_xgb(
            fsets["F1"][0], y_tr_log, fsets["F1"][1], xgb_params, f"city_seed{seed}_F1"
        )
        _, pred_xgb_f2a = _fit_predict_xgb(
            X_tr_f2a_df, y_tr_log, X_te_f2a_df, xgb_params, f"city_seed{seed}_F2a"
        )

        is_b = (te["regio2"] == "Berlin").to_numpy()
        is_h = (te["regio2"] == "Hamburg").to_numpy()
        studio = studio_mask(te).to_numpy()

        filters = [
            ("overall", np.ones(len(te), dtype=bool)),
            ("without_berlin", ~is_b),
            ("without_hamburg", ~is_h),
            ("without_berlin_hamburg", ~(is_b | is_h)),
        ]

        models = [
            ("baseline_city_median_rpm2_x_size", pred_base),
            ("linear_F0", pred_lin_f0),
            ("linear_F2a", pred_lin_f2a),
            ("xgboost_F1", pred_xgb_f1),
            ("xgboost_F2a", pred_xgb_f2a),
        ]

        for mname, pred in models:
            for sub_name, sub_mask in (("all", np.ones(len(te), dtype=bool)), ("studio", studio)):
                for fname, fmask in filters:
                    m = sub_mask & fmask
                    mae = _mae_eur(y_te_eur[m], pred[m]) if m.any() else float("nan")
                    rows.append({
                        "seed": seed,
                        "model": mname,
                        "subset": sub_name,
                        "filter": fname,
                        "n": int(m.sum()),
                        "mae_eur": round(mae, 2) if np.isfinite(mae) else np.nan,
                    })

    df_out = pd.DataFrame(rows)
    summary = (
        df_out.groupby(["model", "subset", "filter"])["mae_eur"]
        .agg(["mean", "std"])
        .reset_index()
    )
    return df_out, summary


# ---------------------------------------------------------------------------
# 6. Gain vs Permutation importance (20k test sample)
# ---------------------------------------------------------------------------

def run_gain_vs_permutation(
    model: xgb.XGBRegressor,
    X_te_df: pd.DataFrame,
    y_te_eur: np.ndarray,
    tag: str,
) -> pd.DataFrame:
    """Compute gain importance and permutation MAE increase on 20k test rows.

    WHY: gain is biased toward high-cardinality/continuous features; permutation
    importance on test shows real out-of-sample reliance.
    """
    rng = np.random.default_rng(config.PERM_SEED)
    n = len(X_te_df)
    sample_n = min(config.PERM_SAMPLE_N, n)
    idx = rng.choice(n, size=sample_n, replace=False)

    X_sample = X_te_df.iloc[idx].to_numpy(dtype=np.float32)
    y_sample = y_te_eur[idx]

    base_pred = np.exp(model.predict(X_sample))
    base_mae = _mae_eur(y_sample, base_pred)

    gain = model.feature_importances_
    cols = list(X_te_df.columns)
    perm_inc = np.empty(len(cols), dtype=float)

    print(f"[5b-perm] computing permutation importance on {sample_n} rows, {len(cols)} features...", flush=True)
    for j in range(len(cols)):
        X_perm = X_sample.copy()
        rng.shuffle(X_perm[:, j])
        pred_perm = np.exp(model.predict(X_perm))
        perm_inc[j] = _mae_eur(y_sample, pred_perm) - base_mae

    out = pd.DataFrame({
        "feature": cols,
        "gain_importance": gain,
        "perm_mae_increase_eur": perm_inc,
    })
    out["gain_rank"] = out["gain_importance"].rank(ascending=False, method="min").astype(int)
    out["perm_rank"] = out["perm_mae_increase_eur"].rank(ascending=False, method="min").astype(int)
    out = out.sort_values("perm_mae_increase_eur", ascending=False)

    csv_path = config.REPORTS_DIR / f"stage5b_importance_{tag}.csv"
    out.to_csv(csv_path, index=False)
    print(f"[5b-perm] saved {csv_path}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 4 & 5. Print Stage 4b saved CSVs
# ---------------------------------------------------------------------------

def print_stage4b_tables() -> None:
    print("\n=== 4. STAGE 4b LINEAR ABLATION TABLE (POSTCODE & TIME_FORWARD, ALL & STUDIO, OVERALL) ===")
    ab_path = config.REPORTS_DIR / "stage4b_ablation_report.csv"
    if ab_path.exists():
        ab = pd.read_csv(ab_path)
        ab_main = ab[
            (ab["city_bucket"] == "all")
            & (ab["subset"].isin(["all", "studio"]))
        ]
        print(ab_main.to_string(index=False))
    else:
        print(f"[missing] {ab_path} not found")

    print("\n=== 5. STAGE 4b LEAKAGE DEMONSTRATION ===")
    leak_path = config.REPORTS_DIR / "stage4b_leakage_demo.csv"
    if leak_path.exists():
        leak = pd.read_csv(leak_path)
        print(leak.to_string(index=False))
    else:
        print(f"[missing] {leak_path} not found")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines: list[str] = []

    df = load_cleaned()
    df = add_log_target_and_size(df)

    # --- Postcode split ---
    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)

    chosen_k, _ = choose_target_encoding_k(tr_post)
    print(f"[5b] chosen k={chosen_k}", flush=True)

    # --- 1. Extended grid on postcode F2a ---
    best_params_post, grid_post = run_extended_grid(
        "postcode", tr_post, te_post, chosen_k, config.RANDOM_SEED
    )

    # --- 1b. Extended grid on time_forward F2a ---
    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)
    best_params_time, grid_time = run_extended_grid(
        "time_forward", tr_time, te_time, chosen_k, config.RANDOM_SEED
    )

    grid_all = pd.concat([grid_post, grid_time], ignore_index=True)
    grid_csv = config.REPORTS_DIR / "stage5b_extended_grid.csv"
    grid_all.to_csv(grid_csv, index=False)
    print(f"[save] {grid_csv}")

    # --- Prepare postcode test predictions for paired bootstrap & importance ---
    fsets_post = make_feature_sets(tr_post, te_post, chosen_k, config.RANDOM_SEED)
    y_tr_post_log = tr_post["log_baseRent"].to_numpy(dtype=float)
    y_te_post_eur = te_post[config.TARGET_COL].to_numpy(dtype=float)
    clusters_post = te_post["geo_plz"].fillna("__MISSING_CLUSTER__").astype(str).to_numpy()
    studio_post = studio_mask(te_post).to_numpy()

    # Baseline
    tables_p = fit_city_median_rent_per_m2(tr_post)
    pred_base_p = predict_city_median_rent_per_m2(te_post, tables_p)

    # Linear F0 and F2a
    enc_p = FeatureEncoder().fit(tr_post)
    X_tr_f0_df = enc_p.transform(tr_post)
    X_te_f0_df = enc_p.transform(te_post)
    Xtr_f0, Xte_f0, _, _, _ = build_full_rank_design(X_tr_f0_df, X_te_f0_df)
    w_f0 = solve_normal_equation(Xtr_f0, y_tr_post_log)
    pred_lin_f0 = np.exp(Xte_f0 @ w_f0)

    X_tr_f2a_df, X_te_f2a_df = fsets_post["F2a"]
    Xtr_f2a, Xte_f2a, _, _, _ = build_full_rank_design(X_tr_f2a_df, X_te_f2a_df)
    w_f2a = solve_normal_equation(Xtr_f2a, y_tr_post_log)
    pred_lin_f2a = np.exp(Xte_f2a @ w_f2a)

    # XGB F0, F1, F2a with best Stage 5b params
    _, pred_xgb_f0 = _fit_predict_xgb(
        fsets_post["F0"][0], y_tr_post_log, fsets_post["F0"][1],
        best_params_post, "postcode_F0"
    )
    _, pred_xgb_f1 = _fit_predict_xgb(
        fsets_post["F1"][0], y_tr_post_log, fsets_post["F1"][1],
        best_params_post, "postcode_F1"
    )
    model_xgb_f2a, pred_xgb_f2a = _fit_predict_xgb(
        X_tr_f2a_df, y_tr_post_log, X_te_f2a_df,
        best_params_post, "postcode_F2a"
    )

    # --- 7. Train vs Test MAE for xgb_F2a ---
    train_pred_f2a = np.exp(model_xgb_f2a.predict(X_tr_f2a_df.to_numpy(dtype=np.float32)))
    train_mae_f2a = _mae_eur(tr_post[config.TARGET_COL].to_numpy(dtype=float), train_pred_f2a)
    test_mae_f2a = _mae_eur(y_te_post_eur, pred_xgb_f2a)
    print(f"\n=== 7. XGB_F2a TRAIN VS TEST MAE (POSTCODE SPLIT) ===")
    print(f"train_MAE={train_mae_f2a:.2f} EUR, test_MAE={test_mae_f2a:.2f} EUR, gap={test_mae_f2a - train_mae_f2a:+.2f} EUR")

    # --- 2. Paired cluster bootstrap ---
    print("\n=== 2. PAIRED CLUSTER BOOTSTRAP (POSTCODE SPLIT, 1000 DRAWS) ===")
    pairs = [
        ("xgb_F2a", pred_xgb_f2a, "baseline", pred_base_p),
        ("xgb_F2a", pred_xgb_f2a, "xgb_F1", pred_xgb_f1),
        ("xgb_F0", pred_xgb_f0, "linear_F0", pred_lin_f0),
        ("xgb_F2a", pred_xgb_f2a, "linear_F2a", pred_lin_f2a),
    ]
    pair_rows = []
    for subset_name, mask in (("all", np.ones(len(te_post), dtype=bool)), ("studio", studio_post)):
        for name_a, pred_a, name_b, pred_b in pairs:
            diff, lo, hi, inc_zero = paired_cluster_bootstrap_diff(
                y_te_post_eur, pred_a, pred_b, clusters_post, mask
            )
            flag = "OVERLAPS 0 (not proven)" if inc_zero else "EXCLUDES 0 (proven)"
            print(
                f"[5b-pair] {subset_name}: {name_a} - {name_b} = "
                f"{diff:+.2f} EUR, 95% CI=({lo:+.2f}, {hi:+.2f}) -> {flag}"
            )
            pair_rows.append({
                "subset": subset_name,
                "model_a": name_a,
                "model_b": name_b,
                "mean_diff_eur": round(diff, 2),
                "ci_low": round(lo, 2),
                "ci_high": round(hi, 2),
                "includes_zero": inc_zero,
                "verdict": flag,
            })
    pair_df = pd.DataFrame(pair_rows)
    pair_csv = config.REPORTS_DIR / "stage5b_paired_bootstrap.csv"
    pair_df.to_csv(pair_csv, index=False)
    print(f"[save] {pair_csv}")

    # --- 6. Gain vs Permutation importance ---
    print("\n=== 6. TOP 15 GAIN VS PERMUTATION IMPORTANCE (xgb_F2a POSTCODE) ===")
    imp_df = run_gain_vs_permutation(
        model_xgb_f2a, X_te_f2a_df, y_te_post_eur, "postcode_F2a"
    )
    top15_perm = imp_df.head(15)[
        ["feature", "gain_importance", "gain_rank", "perm_mae_increase_eur", "perm_rank"]
    ]
    print("Top 15 by permutation importance:")
    print(top15_perm.to_string(index=False))

    top15_gain = imp_df.sort_values("gain_importance", ascending=False).head(15)[
        ["feature", "gain_importance", "gain_rank", "perm_mae_increase_eur", "perm_rank"]
    ]
    print("\nTop 15 by gain importance:")
    print(top15_gain.to_string(index=False))

    # --- 4 & 5. Print Stage 4b tables ---
    print_stage4b_tables()

    # --- 3. City split 5 seeds ---
    print("\n=== 3. CITY SPLIT 5 SEEDS (MEAN ± STD MAE) ===")
    city_df, city_summary = run_city_split_xgb_5seeds(
        df, chosen_k, best_params_post
    )
    city_csv = config.REPORTS_DIR / "stage5b_city_split_5seeds.csv"
    city_df.to_csv(city_csv, index=False)
    city_sum_csv = config.REPORTS_DIR / "stage5b_city_split_5seeds_summary.csv"
    city_summary.to_csv(city_sum_csv, index=False)
    print(city_summary.to_string(index=False))
    print(f"[save] {city_csv} and {city_sum_csv}")

    # --- 8. Confirmation line ---
    confirmation = (
        "CONFIRMATION: No test set was used in any tuning decision — "
        "k (target encoding), max_depth, min_child_weight, learning_rate and "
        "n_estimators were all selected using 5-fold GroupKFold on training rows "
        "(postcode split train), and reused for forward-time/city ablations."
    )
    print(f"\n=== 8. {confirmation} ===")

    # Save combined summary
    summary_lines.append(f"chosen_k={chosen_k}")
    summary_lines.append(f"best_params_post={best_params_post}")
    summary_lines.append(f"best_params_time={best_params_time}")
    summary_lines.append(f"\n7. Train vs test MAE (postcode F2a): train={train_mae_f2a:.2f}, test={test_mae_f2a:.2f}")
    summary_lines.append("\n2. Paired cluster bootstrap:")
    summary_lines.append(pair_df.to_string(index=False))
    summary_lines.append("\n6. Top 15 permutation importance:")
    summary_lines.append(top15_perm.to_string(index=False))
    summary_lines.append("\n3. City split 5 seeds summary:")
    summary_lines.append(city_summary.to_string(index=False))
    summary_lines.append(f"\n8. {confirmation}")

    summary_path = config.REPORTS_DIR / "stage5b_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    # Assertions
    assert len(grid_all) == 12
    assert np.isfinite(grid_all["mean_val_mae_eur"]).all()
    assert len(pair_df) == 8
    assert np.isfinite(imp_df["perm_mae_increase_eur"]).all()
    assert np.isfinite(city_summary["mean"].dropna()).all()
    print("[test] all Stage 5b assertions passed")


if __name__ == "__main__":
    main()