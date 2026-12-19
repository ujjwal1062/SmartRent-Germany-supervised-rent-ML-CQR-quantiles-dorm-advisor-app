# stage4b.py
# WHY: Stage 4b fixes missing Stage 4 checks (5-seed city split, cluster
# bootstrap, 20k GD weight convergence) and tests better features:
# B = condition/interiorQual/typeOfFlat/heatingType categoricals,
# C = smoothed hierarchical target encoding for city + district (regio3)
#     with out-of-fold training encodings and leakage demonstration,
# D = ablation table (F0/F1/F2a/F2b + baseline) on postcode and time splits.

import matplotlib
matplotlib.use("Agg")  # WHY: headless plotting backend.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from baselines import (
    _city_bucket_from_counts,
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


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _mae_direct(y_true: np.ndarray, y_pred_eur: np.ndarray) -> float:
    """MAE in euros when predictions are already in euros."""
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred_eur, dtype=float))))


def _mape_direct(y_true: np.ndarray, y_pred_eur: np.ndarray) -> float:
    """MAPE in percent when predictions are already in euros."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred_eur, dtype=float)
    denom = np.where(y_t != 0, y_t, 1.0)
    return float(np.mean(np.abs(y_t - y_p) / denom) * 100.0)


def _safe_name(text: str) -> str:
    """Make a category safe for a DataFrame column name."""
    return str(text).replace(" ", "_").replace("-", "_").replace("/", "_")


# ---------------------------------------------------------------------------
# B. New categorical encoder (train-only vocabulary, rare -> other, missing -> missing)
# ---------------------------------------------------------------------------

class CategoricalEncoder:
    """Fit vocabulary on train and produce 0/1 dummy columns for new categoricals.

    WHY: condition, interiorQual, typeOfFlat and heatingType were missing from
    Stage 4. For a linear model we drop one reference category per column so
    there is no dummy trap.
    """

    def __init__(self) -> None:
        self.cols_: list[str] = list(config.NEW_CATEGORICALS)
        self.categories_: dict[str, list[str]] = {}
        self.reference_: dict[str, str] = {}
        self.feature_columns_: list[str] = []

    def _clean_series(self, series: pd.Series) -> pd.Series:
        s = series.astype(object)
        return s.where(s.notna(), config.CAT_MISSING).astype(str)

    def fit(self, train_df: pd.DataFrame) -> "CategoricalEncoder":
        self.categories_ = {}
        self.reference_ = {}
        dummy_cols: list[str] = []

        for col in self.cols_:
            if col not in train_df.columns:
                print(f"[cat] WARNING: column {col!r} not found; skipping")
                continue

            s = self._clean_series(train_df[col])
            counts = s.value_counts()
            # Rare values -> OTHER, but keep MISSING as its own category even if rare.
            rare = counts[
                (counts < config.CAT_MIN_TRAIN_ROWS)
                & (counts.index != config.CAT_MISSING)
            ].index
            mapped = s.where(~s.isin(rare), config.CAT_OTHER)

            counts2 = mapped.value_counts()
            non_special = counts2.index.difference(
                [config.CAT_MISSING, config.CAT_OTHER]
            )
            if len(non_special) > 0:
                reference = counts2[non_special].idxmax()
            else:
                reference = counts2.idxmax()

            cats = set(mapped.unique())
            # Always include MISSING and OTHER as possible categories so unseen/
            # missing values in test never silently fall into the reference.
            cats.add(config.CAT_MISSING)
            cats.add(config.CAT_OTHER)
            cats.discard(reference)

            self.reference_[col] = reference
            self.categories_[col] = sorted(cats)
            for cat in self.categories_[col]:
                dummy_cols.append(f"cat_{col}_{_safe_name(cat)}")

        self.feature_columns_ = dummy_cols
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, np.ndarray] = {}
        for col in self.cols_:
            if col not in self.categories_:
                continue
            s = self._clean_series(df[col])
            known = set(self.categories_[col]) | {self.reference_[col]}
            # Unseen values in test map to OTHER, missing stays MISSING.
            mapped = s.where(s.isin(known), config.CAT_OTHER)
            for cat in self.categories_[col]:
                col_name = f"cat_{col}_{_safe_name(cat)}"
                out[col_name] = (mapped == cat).astype(int).to_numpy()
        res = pd.DataFrame(out, index=df.index)
        if self.feature_columns_:
            res = res.reindex(columns=self.feature_columns_, fill_value=0)
        return res.astype(float)


# ---------------------------------------------------------------------------
# C. Hierarchical smoothed target encoding for city and district
# ---------------------------------------------------------------------------

def _fit_hierarchy_stats(
    train_df: pd.DataFrame, target_col: str, k: float
) -> dict:
    """Fit smoothed target means for district -> city -> state -> national.

    WHY: small districts/cities are noisy; smoothing toward the parent mean
    with strength k controls overfitting while still capturing local level.
    Target is log(baseRent / livingSpace), i.e. log rent per m2.
    """
    national_mean = float(train_df[target_col].mean())

    state_stats = train_df.groupby("regio1")[target_col].agg(["mean", "count"])
    state_enc = (
        state_stats["count"] * state_stats["mean"] + k * national_mean
    ) / (state_stats["count"] + k)

    city_stats = train_df.groupby("regio2")[target_col].agg(["mean", "count"])
    city_state = (
        train_df.dropna(subset=["regio2", "regio1"])
        .groupby("regio2")["regio1"]
        .first()
    )
    parent_state = city_state.map(state_enc).fillna(national_mean)
    city_parent = parent_state.reindex(city_stats.index).fillna(national_mean)
    city_enc = (
        city_stats["count"] * city_stats["mean"] + k * city_parent
    ) / (city_stats["count"] + k)

    district_stats = train_df.groupby("regio3")[target_col].agg(["mean", "count"])
    district_city = (
        train_df.dropna(subset=["regio3", "regio2"])
        .groupby("regio3")["regio2"]
        .first()
    )
    parent_city = district_city.map(city_enc).fillna(national_mean)
    dist_parent = parent_city.reindex(district_stats.index).fillna(national_mean)
    district_enc = (
        district_stats["count"] * district_stats["mean"] + k * dist_parent
    ) / (district_stats["count"] + k)

    return {
        "k": float(k),
        "national_mean": national_mean,
        "state_enc": state_enc,
        "city_enc": city_enc,
        "district_enc": district_enc,
        "city_count": city_stats["count"],
        "district_count": district_stats["count"],
    }


def _transform_hierarchy(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Apply hierarchical encoding to rows, falling back parent-by-parent.

    WHY: an unseen district falls back to its city encoding, then state, then
    national; unseen city falls back to state, etc. Counts give log(n+1)
    reliability features.
    """
    national = stats["national_mean"]

    state_enc = df["regio1"].map(stats["state_enc"]).fillna(national)
    city_enc = df["regio2"].map(stats["city_enc"]).fillna(state_enc)
    district_enc = df["regio3"].map(stats["district_enc"]).fillna(city_enc)

    city_count = df["regio2"].map(stats["city_count"]).fillna(0.0)
    district_count = df["regio3"].map(stats["district_count"]).fillna(0.0)

    return pd.DataFrame(
        {
            "city_enc": city_enc.to_numpy(dtype=float),
            "district_enc": district_enc.to_numpy(dtype=float),
            "log_city_n": np.log1p(city_count.to_numpy(dtype=float)),
            "log_district_n": np.log1p(district_count.to_numpy(dtype=float)),
        },
        index=df.index,
    )


def build_oof_location_encodings(
    train_df: pd.DataFrame, k: float, seed: int
) -> pd.DataFrame:
    """Compute out-of-fold location encodings for training rows.

    WHY: if training rows use encodings computed with their own target, the
    model sees a leaked feature and train MAE looks unrealistically good.
    OOF by postcode (GroupKFold) prevents that.
    """
    tr = train_df.reset_index(drop=True).copy()
    # WHY: group_kfold_indices drops NaN groups; fill missing postcode so every
    # row is assigned to a fold and gets an encoding.
    tr["_plz_group"] = tr["geo_plz"].fillna("__MISSING_PLZ__").astype(str)
    tr["_target"] = np.log(tr["baseRent"] / tr["livingSpace"])

    out = pd.DataFrame(
        index=tr.index,
        columns=["city_enc", "district_enc", "log_city_n", "log_district_n"],
        dtype=float,
    )

    for _, tr_idx, val_idx in group_kfold_indices(
        tr, "_plz_group", config.N_FOLDS, seed
    ):
        sub_train = tr.iloc[tr_idx].copy()
        stats = _fit_hierarchy_stats(sub_train, "_target", k)
        enc_val = _transform_hierarchy(tr.iloc[val_idx], stats)
        out.iloc[val_idx, :] = enc_val.to_numpy()
    return out


def build_location_encodings_for_split(
    tr: pd.DataFrame, te: pd.DataFrame, k: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return OOF encodings for train and full-train encodings for test."""
    loc_tr = build_oof_location_encodings(tr, k, seed)
    tr_tmp = tr.copy()
    tr_tmp["_target"] = np.log(tr_tmp["baseRent"] / tr_tmp["livingSpace"])
    stats = _fit_hierarchy_stats(tr_tmp, "_target", k)
    loc_te = _transform_hierarchy(te, stats)
    return loc_tr, loc_te


# ---------------------------------------------------------------------------
# Feature set builder (F0, F1, F2a, F2b)
# ---------------------------------------------------------------------------

def make_feature_sets(
    tr: pd.DataFrame, te: pd.DataFrame, k: float, seed: int
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Build F0/F1/F2a/F2b train and test feature DataFrames.

    WHY: ablation needs the same split with progressively added features:
    F0 = current features; F1 = + new categoricals; F2a = F1 + location
    encodings keeping city dummies; F2b = F1 + encodings without city dummies.
    """
    base_enc = FeatureEncoder().fit(tr)
    X_tr_f0 = base_enc.transform(tr)
    X_te_f0 = base_enc.transform(te)

    cat_enc = CategoricalEncoder().fit(tr)
    X_tr_f1 = pd.concat([X_tr_f0, cat_enc.transform(tr)], axis=1)
    X_te_f1 = pd.concat([X_te_f0, cat_enc.transform(te)], axis=1)

    loc_tr, loc_te = build_location_encodings_for_split(tr, te, k, seed)
    X_tr_f2a = pd.concat([X_tr_f1, loc_tr], axis=1)
    X_te_f2a = pd.concat([X_te_f1, loc_te], axis=1)

    city_cols_tr = [c for c in X_tr_f2a.columns if c.startswith("city_")]
    city_cols_te = [c for c in X_te_f2a.columns if c.startswith("city_")]
    X_tr_f2b = X_tr_f2a.drop(columns=city_cols_tr)
    X_te_f2b = X_te_f2a.drop(columns=city_cols_te)

    return {
        "F0": (X_tr_f0, X_te_f0),
        "F1": (X_tr_f1, X_te_f1),
        "F2a": (X_tr_f2a, X_te_f2a),
        "F2b": (X_tr_f2b, X_te_f2b),
    }


def choose_target_encoding_k(tr_post: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Choose smoothing k on an inner postcode-group validation split.

    WHY: k=10/20/50 is a model choice; selecting it on the test split would
    leak. We hold out 20% of postcodes inside training only.
    """
    inner_tr, inner_val = group_split_by_column(
        tr_post.reset_index(drop=True), "geo_plz", 0.2, config.RANDOM_SEED + 100
    )
    inner_tr = inner_tr.reset_index(drop=True)
    inner_val = inner_val.reset_index(drop=True)

    base_enc = FeatureEncoder().fit(inner_tr)
    X_tr_f0 = base_enc.transform(inner_tr)
    X_val_f0 = base_enc.transform(inner_val)

    cat_enc = CategoricalEncoder().fit(inner_tr)
    X_tr_f1 = pd.concat([X_tr_f0, cat_enc.transform(inner_tr)], axis=1)
    X_val_f1 = pd.concat([X_val_f0, cat_enc.transform(inner_val)], axis=1)

    rows = []
    for k in config.TARGET_ENCODING_K_GRID:
        loc_tr = build_oof_location_encodings(
            inner_tr, k, config.RANDOM_SEED + 200
        )
        tr_tmp = inner_tr.copy()
        tr_tmp["_target"] = np.log(tr_tmp["baseRent"] / tr_tmp["livingSpace"])
        stats = _fit_hierarchy_stats(tr_tmp, "_target", k)
        loc_val = _transform_hierarchy(inner_val, stats)

        X_tr_f2b = pd.concat([X_tr_f1, loc_tr], axis=1)
        X_val_f2b = pd.concat([X_val_f1, loc_val], axis=1)
        X_tr_f2b = X_tr_f2b.drop(
            columns=[c for c in X_tr_f2b.columns if c.startswith("city_")]
        )
        X_val_f2b = X_val_f2b.drop(
            columns=[c for c in X_val_f2b.columns if c.startswith("city_")]
        )

        Xtr, Xval, _, _, _ = build_full_rank_design(X_tr_f2b, X_val_f2b)
        w = solve_normal_equation(
            Xtr, inner_tr["log_baseRent"].to_numpy(dtype=float)
        )
        val_mae = mae_eur_from_log(
            inner_val["baseRent"].to_numpy(dtype=float), Xval @ w
        )
        rows.append({"k": float(k), "inner_val_mae_eur": round(val_mae, 2)})
        print(f"[4b-C] k={k:<4} inner-val MAE={val_mae:.2f} EUR")

    df_k = pd.DataFrame(rows)
    best_k = float(df_k.loc[df_k["inner_val_mae_eur"].idxmin(), "k"])
    print(f"[4b-C] chosen k={best_k}")
    return best_k, df_k


# ---------------------------------------------------------------------------
# A.3: 20k GD weight convergence using precomputed Gram matrix
# ---------------------------------------------------------------------------

def run_gd_20k_weight_diff(
    X_train: np.ndarray, y_train: np.ndarray, w_closed: np.ndarray, split_name: str
) -> tuple[int, float, np.ndarray]:
    """Run exact full-batch GD for 20,000 iterations and plot weight error.

    WHY: recomputing Xw and X^T(Xw-y) 20k times is slow; gradient is linear
    in w so we precompute H=(2/n)X^T X and b=(2/n)X^T y. Update is
    w <- w - lr*(Hw - b), mathematically identical to full-batch GD.
    """
    n = X_train.shape[0]
    gram = X_train.T @ X_train
    rhs_raw = X_train.T @ y_train
    H = (2.0 / n) * gram
    rhs = (2.0 / n) * rhs_raw

    L = float(np.linalg.eigvalsh(H)[-1])
    lr = 1.0 / L

    w = np.zeros(X_train.shape[1], dtype=float)
    iters = config.GD_WEIGHT_PLOT_ITERS
    diffs = np.empty(iters, dtype=float)

    for t in range(1, iters + 1):
        grad = H @ w - rhs
        w = w - lr * grad
        diffs[t - 1] = float(np.max(np.abs(w - w_closed)))

    print(
        f"[4b-A3] GD {split_name}: iters={iters}, lr={lr:.3e}, "
        f"first_diff={diffs[0]:.3e}, final_diff={diffs[-1]:.3e}"
    )

    plt.figure(figsize=(8, 4))
    plt.semilogy(np.arange(1, iters + 1), diffs)
    plt.xlabel("iteration")
    plt.ylabel("max |w_gd - w_closed| (log scale)")
    plt.title(f"GD weight convergence ({split_name}, {iters} iterations)")
    plt.tight_layout()
    plot_path = config.REPORTS_DIR / "gd_weight_diff_20k.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()
    print(f"[4b-A3] saved {plot_path}")
    return iters, lr, diffs


# ---------------------------------------------------------------------------
# A.2: Row bootstrap and cluster bootstrap by postcode
# ---------------------------------------------------------------------------

def row_bootstrap_mae_ci(
    abs_err: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float, float]:
    """Row-level bootstrap CI for MAE (resamples rows)."""
    abs_err = np.asarray(abs_err, dtype=float)
    mae = float(np.mean(abs_err))
    rng = np.random.default_rng(seed)
    n = len(abs_err)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(np.mean(abs_err[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return mae, float(lo), float(hi)


def cluster_bootstrap_mae_ci(
    y_true: np.ndarray,
    pred_eur: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    """Cluster bootstrap CI resampling postcodes (rows in a postcode correlated).

    WHY: row bootstrap understates uncertainty when rows share postcode.
    We precompute per-cluster sum of abs errors and counts, then resample
    clusters with replacement.
    """
    y_true = np.asarray(y_true, dtype=float)
    pred_eur = np.asarray(pred_eur, dtype=float)
    abs_err = np.abs(y_true - pred_eur)

    clusters_str = (
        pd.Series(clusters).fillna("__MISSING_CLUSTER__").astype(str).to_numpy()
    )
    uniq, inv = np.unique(clusters_str, return_inverse=True)
    n_clusters = len(uniq)

    cluster_sum = np.bincount(inv, weights=abs_err, minlength=n_clusters)
    cluster_cnt = np.bincount(inv, minlength=n_clusters).astype(float)

    mae = float(cluster_sum.sum() / cluster_cnt.sum())
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        boot[i] = float(cluster_sum[draw].sum() / cluster_cnt[draw].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return mae, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Evaluation helper for ablation
# ---------------------------------------------------------------------------

def evaluate_model_rows(
    split_name: str,
    model_name: str,
    te_df: pd.DataFrame,
    pred_eur: np.ndarray,
    city_counts: pd.Series,
    clusters: np.ndarray,
    seed: int,
) -> list[dict]:
    """Build report rows for all/studio and city-size buckets with both CIs."""
    y_true = te_df[config.TARGET_COL].to_numpy(dtype=float)
    buckets = _city_bucket_from_counts(te_df["regio2"], city_counts).to_numpy()
    studio = studio_mask(te_df).to_numpy()

    rows: list[dict] = []
    subsets = [("all", np.ones(len(te_df), dtype=bool))]
    if studio.any():
        subsets.append(("studio", studio))

    for subset_name, subset_mask in subsets:
        for bucket in ("all", "<100", "100-299", ">=300"):
            if bucket == "all":
                mask = subset_mask
            else:
                mask = subset_mask & (buckets == bucket)
            if not mask.any():
                continue

            y_t = y_true[mask]
            y_p = pred_eur[mask]
            abs_err = np.abs(y_t - y_p)

            mae, row_lo, row_hi = row_bootstrap_mae_ci(
                abs_err, config.BOOTSTRAP_N, seed
            )
            _, cl_lo, cl_hi = cluster_bootstrap_mae_ci(
                y_t,
                y_p,
                clusters[mask],
                config.CLUSTER_BOOTSTRAP_N,
                seed,
            )
            mape = _mape_direct(y_t, y_p)

            rows.append({
                "split": split_name,
                "model": model_name,
                "subset": subset_name,
                "city_bucket": bucket,
                "n": int(mask.sum()),
                "mae_eur": round(mae, 2),
                "mape_pct": round(mape, 2),
                "ci_row_low": round(row_lo, 2),
                "ci_row_high": round(row_hi, 2),
                "ci_cluster_low": round(cl_lo, 2),
                "ci_cluster_high": round(cl_hi, 2),
            })
    return rows


def run_ablation_for_split(
    split_name: str,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    city_counts: pd.Series,
    chosen_k: float,
    seed: int,
) -> list[dict]:
    """Run F0/F1/F2a/F2b + baseline on one split and return report rows."""
    tr = tr.reset_index(drop=True)
    te = te.reset_index(drop=True)
    fsets = make_feature_sets(tr, te, chosen_k, seed)
    clusters = te["geo_plz"].fillna("__MISSING_CLUSTER__").astype(str).to_numpy()

    rows: list[dict] = []

    # Baseline: city median rent/m2 * livingSpace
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

    # Linear normal equation on each feature set
    y_train_log = tr["log_baseRent"].to_numpy(dtype=float)
    for model_name in ("F0", "F1", "F2a", "F2b"):
        X_tr_df, X_te_df = fsets[model_name]
        Xtr, Xte, _, _, _ = build_full_rank_design(X_tr_df, X_te_df)
        w = solve_normal_equation(Xtr, y_train_log)
        pred_eur = np.exp(Xte @ w)
        rows.extend(
            evaluate_model_rows(
                split_name,
                f"linear_{model_name}",
                te,
                pred_eur,
                city_counts,
                clusters,
                seed,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# A.1: City split with 5 seeds + Berlin/Hamburg filters
# ---------------------------------------------------------------------------

def run_city_split_5seeds(
    df: pd.DataFrame, city_counts: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run city-group split with 5 seeds; report MAE with/without Berlin/Hamburg."""
    rows: list[dict] = []

    for seed in config.CITY_SPLIT_SEEDS:
        tr, te = group_split_by_column(
            df, "regio2", config.TEST_SIZE, seed
        )
        tr = tr.reset_index(drop=True)
        te = te.reset_index(drop=True)

        n_berlin = int((te["regio2"] == "Berlin").sum())
        n_hamburg = int((te["regio2"] == "Hamburg").sum())
        print(
            f"[4b-A1] seed={seed} test_rows={len(te)} "
            f"Berlin={n_berlin} Hamburg={n_hamburg}"
        )

        # Linear F0 (fixing Stage 4 missing seeds)
        enc = FeatureEncoder().fit(tr)
        X_tr_f0 = enc.transform(tr)
        X_te_f0 = enc.transform(te)
        Xtr, Xte, _, _, _ = build_full_rank_design(X_tr_f0, X_te_f0)
        w = solve_normal_equation(
            Xtr, tr["log_baseRent"].to_numpy(dtype=float)
        )
        pred_lin = np.exp(Xte @ w)

        # Baseline 2
        tables = fit_city_median_rent_per_m2(tr)
        pred_base = predict_city_median_rent_per_m2(te, tables)

        y_true = te[config.TARGET_COL].to_numpy(dtype=float)
        is_b = (te["regio2"] == "Berlin").to_numpy()
        is_h = (te["regio2"] == "Hamburg").to_numpy()
        studio = studio_mask(te).to_numpy()

        filters = [
            ("overall", np.ones(len(te), dtype=bool)),
            ("without_berlin", ~is_b),
            ("without_hamburg", ~is_h),
            ("without_berlin_hamburg", ~(is_b | is_h)),
        ]

        for model_name, pred_eur in (
            ("linear_normal_eq", pred_lin),
            ("baseline_city_median_rpm2_x_size", pred_base),
        ):
            for subset_name, subset_mask in (
                ("all", np.ones(len(te), dtype=bool)),
                ("studio", studio),
            ):
                for filter_name, filter_mask in filters:
                    m = subset_mask & filter_mask
                    if m.sum() == 0:
                        mae = float("nan")
                    else:
                        mae = _mae_direct(y_true[m], pred_eur[m])
                    rows.append({
                        "seed": seed,
                        "model": model_name,
                        "subset": subset_name,
                        "filter": filter_name,
                        "n": int(m.sum()),
                        "mae_eur": round(mae, 2) if np.isfinite(mae) else np.nan,
                    })

    out_df = pd.DataFrame(rows)
    summary = (
        out_df.groupby(["model", "subset", "filter"])["mae_eur"]
        .agg(["mean", "std"])
        .reset_index()
    )
    return out_df, summary


# ---------------------------------------------------------------------------
# Leakage demonstration
# ---------------------------------------------------------------------------

def run_leakage_demo(
    tr_post: pd.DataFrame, te_post: pd.DataFrame, chosen_k: float
) -> pd.DataFrame:
    """Compare naive in-sample encoding vs OOF encoding train/test MAE.

    WHY: shows why target encoding must be OOF for training rows. Naive
    in-sample will have suspiciously low train MAE, while OOF train MAE is
    realistic and close to test.
    """
    tr = tr_post.reset_index(drop=True)
    te = te_post.reset_index(drop=True)

    base_enc = FeatureEncoder().fit(tr)
    X_tr_f0 = base_enc.transform(tr)
    X_te_f0 = base_enc.transform(te)

    cat_enc = CategoricalEncoder().fit(tr)
    X_tr_f1 = pd.concat([X_tr_f0, cat_enc.transform(tr)], axis=1)
    X_te_f1 = pd.concat([X_te_f0, cat_enc.transform(te)], axis=1)

    # Full-train stats used for test in both modes
    tr_tmp = tr.copy()
    tr_tmp["_target"] = np.log(tr_tmp["baseRent"] / tr_tmp["livingSpace"])
    stats_full = _fit_hierarchy_stats(tr_tmp, "_target", chosen_k)
    loc_te = _transform_hierarchy(te, stats_full)

    # Naive in-sample train encoding
    loc_tr_naive = _transform_hierarchy(tr, stats_full)

    X_tr_naive = pd.concat([X_tr_f1, loc_tr_naive], axis=1)
    X_te_naive = pd.concat([X_te_f1, loc_te], axis=1)
    X_tr_naive = X_tr_naive.drop(
        columns=[c for c in X_tr_naive.columns if c.startswith("city_")]
    )
    X_te_naive = X_te_naive.drop(
        columns=[c for c in X_te_naive.columns if c.startswith("city_")]
    )

    Xtr_n, Xte_n, _, _, _ = build_full_rank_design(X_tr_naive, X_te_naive)
    y_tr_log = tr["log_baseRent"].to_numpy(dtype=float)
    w_n = solve_normal_equation(Xtr_n, y_tr_log)
    train_mae_n = mae_eur_from_log(
        tr[config.TARGET_COL].to_numpy(dtype=float), Xtr_n @ w_n
    )
    test_mae_n = mae_eur_from_log(
        te[config.TARGET_COL].to_numpy(dtype=float), Xte_n @ w_n
    )

    # OOF train encoding
    loc_tr_oof = build_oof_location_encodings(
        tr, chosen_k, config.RANDOM_SEED
    )
    X_tr_oof = pd.concat([X_tr_f1, loc_tr_oof], axis=1)
    X_te_oof = pd.concat([X_te_f1, loc_te], axis=1)
    X_tr_oof = X_tr_oof.drop(
        columns=[c for c in X_tr_oof.columns if c.startswith("city_")]
    )
    X_te_oof = X_te_oof.drop(
        columns=[c for c in X_te_oof.columns if c.startswith("city_")]
    )

    Xtr_o, Xte_o, _, _, _ = build_full_rank_design(X_tr_oof, X_te_oof)
    w_o = solve_normal_equation(Xtr_o, y_tr_log)
    train_mae_o = mae_eur_from_log(
        tr[config.TARGET_COL].to_numpy(dtype=float), Xtr_o @ w_o
    )
    test_mae_o = mae_eur_from_log(
        te[config.TARGET_COL].to_numpy(dtype=float), Xte_o @ w_o
    )

    demo = pd.DataFrame([
        {
            "mode": "naive_in_sample",
            "train_mae_eur": round(train_mae_n, 2),
            "test_mae_eur": round(test_mae_n, 2),
            "train_test_gap": round(test_mae_n - train_mae_n, 2),
        },
        {
            "mode": "out_of_fold",
            "train_mae_eur": round(train_mae_o, 2),
            "test_mae_eur": round(test_mae_o, 2),
            "train_test_gap": round(test_mae_o - train_mae_o, 2),
        },
    ])
    print("\n[4b-C] leakage demonstration (F2b, postcode split):")
    print(demo.to_string(index=False))
    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines: list[str] = []

    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    # --- Postcode split and choose k on train only ---
    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)

    chosen_k, k_df = choose_target_encoding_k(tr_post)
    k_csv = config.REPORTS_DIR / "stage4b_k_selection.csv"
    k_df.to_csv(k_csv, index=False)
    print(f"[save] {k_csv}")

    # --- A.3 GD 20k weight convergence on Stage 4 F0 postcode design ---
    base_enc = FeatureEncoder().fit(tr_post)
    X_tr_f0 = base_enc.transform(tr_post)
    X_te_f0 = base_enc.transform(te_post)
    Xtr_f0, Xte_f0, _, _, _ = build_full_rank_design(X_tr_f0, X_te_f0)
    y_tr_log = tr_post["log_baseRent"].to_numpy(dtype=float)
    w_closed = solve_normal_equation(Xtr_f0, y_tr_log)
    iters, lr, diffs = run_gd_20k_weight_diff(
        Xtr_f0, y_tr_log, w_closed, "postcode"
    )
    summary_lines.append(
        f"A3 GD 20k: iters={iters}, lr={lr:.3e}, "
        f"final_diff={diffs[-1]:.3e}"
    )

    # --- C leakage demo ---
    leak_df = run_leakage_demo(tr_post, te_post, chosen_k)
    leak_csv = config.REPORTS_DIR / "stage4b_leakage_demo.csv"
    leak_df.to_csv(leak_csv, index=False)
    print(f"[save] {leak_csv}")

    # --- D ablation: postcode and forward time ---
    ablation_rows: list[dict] = []
    ablation_rows.extend(
        run_ablation_for_split(
            "postcode",
            tr_post,
            te_post,
            city_counts,
            chosen_k,
            config.RANDOM_SEED,
        )
    )

    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)
    ablation_rows.extend(
        run_ablation_for_split(
            "time_forward",
            tr_time,
            te_time,
            city_counts,
            chosen_k,
            config.RANDOM_SEED,
        )
    )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_csv = config.REPORTS_DIR / "stage4b_ablation_report.csv"
    ablation_df.to_csv(ablation_csv, index=False)
    print(f"[save] {ablation_csv}")

    print("\n=== STAGE 4b ABLATION TABLE ===")
    print(ablation_df.to_string(index=False))

    # --- A.1 city split 5 seeds ---
    city_df, city_summary = run_city_split_5seeds(df, city_counts)
    city_csv = config.REPORTS_DIR / "stage4b_city_split_5seeds.csv"
    city_df.to_csv(city_csv, index=False)
    print(f"[save] {city_csv}")

    print("\n=== STAGE 4b CITY SPLIT 5 SEEDS SUMMARY (mean ± std MAE) ===")
    print(city_summary.to_string(index=False))

    # --- Save summary text ---
    summary_lines.append(f"chosen_k={chosen_k}")
    summary_lines.append("k selection:")
    summary_lines.append(k_df.to_string(index=False))
    summary_lines.append("\nleakage demo:")
    summary_lines.append(leak_df.to_string(index=False))
    summary_lines.append("\ncity split 5 seeds summary:")
    summary_lines.append(city_summary.to_string(index=False))
    summary_lines.append("\nablation rows (all/studio overall):")
    main_ab = ablation_df[
        (ablation_df["city_bucket"] == "all")
        & (ablation_df["subset"].isin(["all", "studio"]))
    ]
    summary_lines.append(main_ab.to_string(index=False))

    summary_path = config.REPORTS_DIR / "stage4b_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    # --- Basic assertions ---
    assert chosen_k in config.TARGET_ENCODING_K_GRID
    assert len(ablation_df) > 0
    assert np.isfinite(ablation_df["mae_eur"].dropna()).all()
    assert np.isfinite(leak_df["train_mae_eur"]).all()
    assert np.isfinite(leak_df["test_mae_eur"]).all()
    assert np.isfinite(city_summary["mean"].dropna()).all()
    print("[test] all Stage 4b assertions passed")


if __name__ == "__main__":
    main()