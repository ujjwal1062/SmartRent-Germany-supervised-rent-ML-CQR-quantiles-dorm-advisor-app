# text_ablation.py
# WHY: Stage 6 implements locked spec #11: TF-IDF on description text as an
# honest ablation ("does text help?"). Missing description -> empty string +
# has_description indicator. German stopwords. Same XGBoost with and without
# text on postcode and forward-time splits (all + studio + city buckets).
# Uses Stage 5b tuned hyperparameters (including min_child_weight) so the
# comparison is consistent with the final XGBoost model.

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
import xgboost as xgb

import config
from features import (
    add_log_target_and_size,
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
# Text preprocessing + TF-IDF (train only)
# ---------------------------------------------------------------------------

def clean_description_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return cleaned text (missing -> empty string) and has_description 0/1.

    WHY: locked spec #11: missing description -> empty string plus
    has_description indicator. Converting non-strings to "" avoids TF-IDF
    crashes on mixed dtypes.
    """
    s = series.fillna("").astype(str)
    has_desc = (s.str.strip().str.len() > 0).astype(np.float32)
    return s, has_desc


def fit_tfidf_train_only(
    train_text: pd.Series, test_text: pd.Series
) -> tuple[TfidfVectorizer, csr_matrix, csr_matrix]:
    """Fit TF-IDF on train text only, transform train and test.

    WHY: fitting vectorizer on full data would leak test vocabulary/IDF.
    Using unigrams+bigrams, German stopwords, capped max_features/min_df/max_df
    keeps CPU XGBoost fast.
    """
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(config.GERMAN_STOPWORDS),
        ngram_range=config.TEXT_TFIDF_NGRAM_RANGE,
        max_features=config.TEXT_TFIDF_MAX_FEATURES,
        min_df=config.TEXT_TFIDF_MIN_DF,
        max_df=config.TEXT_TFIDF_MAX_DF,
        dtype=np.float32,
    )
    X_tr_tfidf = vectorizer.fit_transform(train_text)
    X_te_tfidf = vectorizer.transform(test_text)
    print(
        f"[stage6] TF-IDF fit on train only: shape_train={X_tr_tfidf.shape}, "
        f"shape_test={X_te_tfidf.shape}, time={time.time() - t0:.1f}s",
        flush=True,
    )
    return vectorizer, X_tr_tfidf, X_te_tfidf


def build_sparse_feature_matrix(
    X_dense: pd.DataFrame,
    X_tfidf: csr_matrix | None,
    has_desc: pd.Series | None,
) -> csr_matrix:
    """Stack dense structured features + optional has_description + TF-IDF.

    WHY: XGBoost hist supports scipy CSR natively; sparse stacking avoids
    allocating dense 200k x ~1200 float arrays.
    """
    parts = [csr_matrix(X_dense.to_numpy(dtype=np.float32))]
    if has_desc is not None:
        parts.append(
            csr_matrix(has_desc.to_numpy(dtype=np.float32).reshape(-1, 1))
        )
    if X_tfidf is not None:
        parts.append(X_tfidf.tocsr())
    return hstack(parts, format="csr")


# ---------------------------------------------------------------------------
# XGBoost fit (same hyperparameters for fair ablation)
# ---------------------------------------------------------------------------

def fit_predict_xgb_sparse(
    X_train,
    y_train_log: np.ndarray,
    X_test,
    params: dict,
    tag: str,
) -> tuple[xgb.XGBRegressor, np.ndarray]:
    """Train XGBoost on sparse/dense matrix and return test predictions in EUR.

    WHY: uses the exact same params for without_text and with_text so any MAE
    difference is purely due to adding text features.
    """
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
        min_child_weight=params.get(
            "min_child_weight", config.XGB_MIN_CHILD_WEIGHT
        ),
        reg_lambda=config.XGB_REG_LAMBDA,
        random_state=config.XGB_RANDOM_STATE,
        n_jobs=config.XGB_N_JOBS,
    )
    model.fit(X_train, y_train_log, verbose=False)
    pred_eur = np.exp(model.predict(X_test))
    print(
        f"[stage6] {tag}: fit+predict done in {time.time() - t0:.1f}s "
        f"(train_shape={X_train.shape}, test_shape={X_test.shape})",
        flush=True,
    )
    return model, pred_eur


def save_top_text_features(
    model: xgb.XGBRegressor,
    structured_cols: list[str],
    tfidf_feature_names: np.ndarray,
    tag: str,
) -> None:
    """Save top TF-IDF text features by XGBoost gain importance.

    WHY: answers which words/bigrams the model actually uses (or whether text
    barely matters).
    """
    importances = model.feature_importances_
    n_struct = len(structured_cols)
    text_imp = importances[n_struct:]
    top_k = min(25, len(text_imp))
    idx = np.argsort(text_imp)[::-1][:top_k]

    df_top = pd.DataFrame({
        "tfidf_feature": tfidf_feature_names[idx],
        "gain_importance": text_imp[idx],
    })
    out_csv = config.REPORTS_DIR / f"stage6_top_text_features_{tag}.csv"
    df_top.to_csv(out_csv, index=False)

    plt.figure(figsize=(8, 5))
    plt.barh(
        df_top["tfidf_feature"][::-1],
        df_top["gain_importance"][::-1],
    )
    plt.xlabel("XGBoost gain importance")
    plt.title(f"Top {top_k} TF-IDF text features ({tag})")
    plt.tight_layout()
    out_png = config.REPORTS_DIR / f"stage6_top_text_features_{tag}.png"
    plt.savefig(out_png, dpi=120)
    plt.close()
    print(f"[stage6] saved {out_csv} and {out_png}")


# ---------------------------------------------------------------------------
# Run ablation on one split
# ---------------------------------------------------------------------------

def run_text_ablation_for_split(
    split_name: str,
    tr: pd.DataFrame,
    te: pd.DataFrame,
    city_counts: pd.Series,
    chosen_k: float,
    params: dict,
    seed: int,
) -> tuple[list[dict], pd.DataFrame | None]:
    """Compare XGBoost F2a without text vs F2a + TF-IDF (+ has_description).

    WHY: locked spec says ablation only: same XGBoost with and without text.
    Returns report rows and top text feature table for the postcode split.
    """
    tr = tr.reset_index(drop=True)
    te = te.reset_index(drop=True)

    fsets = make_feature_sets(tr, te, chosen_k, seed)
    X_tr_f2a, X_te_f2a = fsets["F2a"]
    y_train_log = tr["log_baseRent"].to_numpy(dtype=float)
    clusters = (
        te["geo_plz"].fillna("__MISSING_CLUSTER__").astype(str).to_numpy()
    )

    rows: list[dict] = []

    # 1. Without text: structured F2a only
    print(
        f"[stage6] {split_name}: without_text (F2a structured only)",
        flush=True,
    )
    X_tr_no = csr_matrix(X_tr_f2a.to_numpy(dtype=np.float32))
    X_te_no = csr_matrix(X_te_f2a.to_numpy(dtype=np.float32))
    _, pred_no = fit_predict_xgb_sparse(
        X_tr_no,
        y_train_log,
        X_te_no,
        params,
        f"{split_name}_without_text",
    )
    rows.extend(
        evaluate_model_rows(
            split_name,
            "xgboost_F2a_without_text",
            te,
            pred_no,
            city_counts,
            clusters,
            seed,
        )
    )

    # 2. With text: F2a + has_description + TF-IDF
    tr_text, tr_has = clean_description_series(tr[config.TEXT_COLUMN])
    te_text, te_has = clean_description_series(te[config.TEXT_COLUMN])
    vectorizer, X_tr_tfidf, X_te_tfidf = fit_tfidf_train_only(
        tr_text, te_text
    )

    X_tr_with = build_sparse_feature_matrix(X_tr_f2a, X_tr_tfidf, tr_has)
    X_te_with = build_sparse_feature_matrix(X_te_f2a, X_te_tfidf, te_has)

    print(
        f"[stage6] {split_name}: with_text (F2a + has_description + TF-IDF)",
        flush=True,
    )
    model_with, pred_with = fit_predict_xgb_sparse(
        X_tr_with,
        y_train_log,
        X_te_with,
        params,
        f"{split_name}_with_text",
    )
    rows.extend(
        evaluate_model_rows(
            split_name,
            "xgboost_F2a_with_text",
            te,
            pred_with,
            city_counts,
            clusters,
            seed,
        )
    )

    top_df = None
    if split_name == "postcode":
        structured_cols = list(X_tr_f2a.columns) + ["has_description"]
        save_top_text_features(
            model_with,
            structured_cols,
            vectorizer.get_feature_names_out(),
            tag="postcode_F2a",
        )
        top_df = pd.read_csv(
            config.REPORTS_DIR / "stage6_top_text_features_postcode_F2a.csv"
        )

    return rows, top_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines: list[str] = []

    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    # --- Postcode split ---
    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)

    chosen_k, _ = choose_target_encoding_k(tr_post)
    print(f"[stage6] chosen k={chosen_k}", flush=True)

    # Stage 5b tuned params for postcode F2a (depth=10, mcw=10, n_est=470).
    post_params = {
        "max_depth": 10,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 470,
    }
    post_rows, top_text_df = run_text_ablation_for_split(
        "postcode",
        tr_post,
        te_post,
        city_counts,
        chosen_k,
        post_params,
        config.RANDOM_SEED,
    )

    # --- Forward-time split ---
    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)
    # Stage 5b tuned params for time_forward F2a (depth=8, mcw=10, n_est=655).
    time_params = {
        "max_depth": 8,
        "min_child_weight": 10,
        "learning_rate": 0.05,
        "n_estimators": 655,
    }

    time_rows, _ = run_text_ablation_for_split(
        "time_forward",
        tr_time,
        te_time,
        city_counts,
        chosen_k,
        time_params,
        config.RANDOM_SEED,
    )

    report_df = pd.DataFrame(post_rows + time_rows)
    report_csv = config.REPORTS_DIR / "stage6_text_ablation_report.csv"
    report_df.to_csv(report_csv, index=False)
    print(f"[save] {report_csv}", flush=True)

    print("\n=== STAGE 6 TEXT ABLATION (OVERALL ALL & STUDIO) ===")
    headline = report_df[
        (report_df["city_bucket"] == "all")
        & (report_df["subset"].isin(["all", "studio"]))
    ]
    print(headline.to_string(index=False))

    print("\n=== STAGE 6 POSTCODE CITY BUCKETS (ALL) ===")
    buckets = report_df[
        (report_df["split"] == "postcode")
        & (report_df["subset"] == "all")
        & (report_df["city_bucket"] != "all")
    ]
    print(buckets.to_string(index=False))

    summary_lines.append(f"chosen_k={chosen_k}")
    summary_lines.append("\nHeadline results (overall):")
    summary_lines.append(headline.to_string(index=False))
    summary_lines.append("\nPostcode city buckets:")
    summary_lines.append(buckets.to_string(index=False))

    deltas = []
    for split in ("postcode", "time_forward"):
        for subset in ("all", "studio"):
            sub = headline[
                (headline["split"] == split)
                & (headline["subset"] == subset)
            ]
            m_no = float(
                sub.loc[
                    sub["model"] == "xgboost_F2a_without_text", "mae_eur"
                ].iloc[0]
            )
            m_with = float(
                sub.loc[
                    sub["model"] == "xgboost_F2a_with_text", "mae_eur"
                ].iloc[0]
            )
            delta = m_with - m_no
            verdict = "HELPS" if delta < 0 else "DOES NOT HELP"
            line = (
                f"{split} / {subset}: without_text={m_no:.2f} EUR, "
                f"with_text={m_with:.2f} EUR, delta={delta:+.2f} EUR ({verdict})"
            )
            print(f"[stage6] {line}")
            deltas.append(line)
    summary_lines.append("\nText ablation deltas:")
    summary_lines.extend(deltas)

    if top_text_df is not None:
        summary_lines.append("\nTop TF-IDF text features (postcode F2a):")
        summary_lines.append(top_text_df.to_string(index=False))

    summary_path = config.REPORTS_DIR / "stage6_text_ablation_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    # Robust assertions: check expected headline rows exist rather than a fixed total
    expected_splits = {"postcode", "time_forward"}
    expected_models = {"xgboost_F2a_without_text", "xgboost_F2a_with_text"}
    expected_subsets = {"all", "studio"}
    assert set(report_df["split"]) == expected_splits
    assert set(report_df["model"]) == expected_models
    assert expected_subsets.issubset(set(headline["subset"]))
    assert len(headline) >= 8
    assert np.isfinite(report_df["mae_eur"].dropna()).all()
    assert report_df["mae_eur"].min() > 0
    print("[test] all Stage 6 text ablation assertions passed")


if __name__ == "__main__":
    main()