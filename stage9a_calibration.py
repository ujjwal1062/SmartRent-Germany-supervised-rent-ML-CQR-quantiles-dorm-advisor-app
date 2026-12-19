# stage9a_calibration.py
# WHY: Stage 9a patches P1-P4 + final q10/q50/q90 XGBoost models on all cleaned rows.

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import config
from baselines import _city_bucket_from_counts, studio_mask
from features import (
    FeatureEncoder,
    add_log_target_and_size,
    group_split_by_column,
    load_cleaned,
    split_by_postcode,
    split_forward_time,
)
from stage4b import (
    CategoricalEncoder,
    _fit_hierarchy_stats,
    build_oof_location_encodings,
    choose_target_encoding_k,
    make_feature_sets,
)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save_json(payload: dict, path: Path) -> None:
    _ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[save] {path}", flush=True)


def _map_float_dict(series_or_dict) -> dict:
    if isinstance(series_or_dict, pd.Series):
        return {str(k): float(v) for k, v in series_or_dict.items()}
    return {str(k): float(v) for k, v in series_or_dict.items()}


# ---------------------------------------------------------------------------
# P1: reference dates (rent ref AND overall HICP ref) + scenarios
# ---------------------------------------------------------------------------

def compute_reference_and_scenarios(df: pd.DataFrame) -> dict:
    """Compute weighted rent reference and weighted overall-HICP reference.

    WHY: P1: high scenario must divide latest overall HICP by its own weighted
    snapshot mean, not by rent index reference.
    """
    rent_path = config.EXTERNAL_DIR / "eurostat_rent_index_de.csv"
    cpi_path = config.EXTERNAL_DIR / "eurostat_cpi_overall_de.csv"
    rent_df = pd.read_csv(rent_path).sort_values("month")
    cpi_df = pd.read_csv(cpi_path).sort_values("month")

    latest_rent_month = str(rent_df["month"].iloc[-1])
    latest_rent_val = float(rent_df["index_value"].iloc[-1])
    latest_cpi_month = str(cpi_df["month"].iloc[-1])
    latest_cpi_val = float(cpi_df["index_value"].iloc[-1])

    counts = df[config.SNAPSHOT_COL].value_counts()
    total_rows = int(counts.sum())

    weighted_rent_sum = 0.0
    weighted_cpi_sum = 0.0
    rows = []
    for snap_label, month in config.SNAPSHOT_TO_MONTH.items():
        rent_match = rent_df[rent_df["month"] == month]
        cpi_match = cpi_df[cpi_df["month"] == month]
        if rent_match.empty or cpi_match.empty:
            raise ValueError(f"Snapshot month {month} missing in Eurostat CSV")
        rent_val = float(rent_match["index_value"].iloc[0])
        cpi_val = float(cpi_match["index_value"].iloc[0])
        cnt = int(counts.get(snap_label, 0))
        weighted_rent_sum += cnt * rent_val
        weighted_cpi_sum += cnt * cpi_val
        rows.append({
            "snapshot_label": snap_label,
            "snapshot_month": month,
            "row_count": cnt,
            "rent_index_value": rent_val,
            "overall_cpi_value": cpi_val,
        })

    ref_rent = weighted_rent_sum / total_rows
    ref_cpi = weighted_cpi_sum / total_rows

    low = latest_rent_val / ref_rent
    high = latest_cpi_val / ref_cpi
    midpoint = 0.5 * (low + high)

    print("\n=== STAGE 9a REFERENCE DATE & SCENARIOS (P1) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        f"weighted rent ref = {ref_rent:.4f}; "
        f"weighted overall HICP ref = {ref_cpi:.4f} (total_rows={total_rows})"
    )
    print(
        f"latest rent index {latest_rent_month}={latest_rent_val:.2f}; "
        f"latest overall HICP {latest_cpi_month}={latest_cpi_val:.2f}"
    )
    print(
        f"scenario_low={low:.4f}, scenario_high={high:.4f}, "
        f"midpoint={midpoint:.4f}"
    )

    out = {
        "snapshot_rows": rows,
        "total_rows": total_rows,
        "ref_rent_index": float(ref_rent),
        "ref_overall_cpi_index": float(ref_cpi),
        "latest_rent_month": latest_rent_month,
        "latest_rent_index": float(latest_rent_val),
        "latest_cpi_month": latest_cpi_month,
        "latest_cpi_index": float(latest_cpi_val),
        "scenario_low": float(low),
        "scenario_high": float(high),
        "scenario_midpoint": float(midpoint),
    }
    _save_json(out, config.REPORTS_DIR / "stage9a_reference_and_scenarios.json")
    return out


# ---------------------------------------------------------------------------
# Target cities check + city lookup
# ---------------------------------------------------------------------------

def verify_target_cities(df: pd.DataFrame) -> pd.DataFrame:
    all_regio2 = set(df["regio2"].dropna().astype(str).unique())
    counts_all = df["regio2"].value_counts()
    counts_studio = df.loc[studio_mask(df), "regio2"].value_counts()

    rows = []
    for city in config.TARGET_CITIES + ["Landau"]:
        mapped = config.CITY_REGIO2_MAP.get(city, city)
        in_data = mapped in all_regio2
        n_all = int(counts_all.get(mapped, 0))
        n_studio = int(counts_studio.get(mapped, 0))
        if not in_data:
            low = city.lower()
            candidates = [r for r in all_regio2 if low in str(r).lower()][:10]
            print(
                f"[9a-city] WARNING: {mapped!r} for {city!r} not found; "
                f"candidates={candidates}"
            )
        rows.append({
            "city": city,
            "mapped_regio2": mapped,
            "found_in_data": in_data,
            "cleaned_rows": n_all,
            "studio_rows": n_studio,
        })

    city_df = pd.DataFrame(rows)
    print("\n=== STAGE 9a TARGET CITIES ===")
    print(city_df.to_string(index=False))
    out_csv = config.REPORTS_DIR / "stage9a_target_cities_check.csv"
    city_df.to_csv(out_csv, index=False)
    print(f"[save] {out_csv}", flush=True)
    return city_df


def save_city_lookup(
    df: pd.DataFrame, warm_city_table: pd.DataFrame
) -> dict:
    """Save models/city_lookup.json for app: regio1, counts, bucket, warm ratio."""
    _ensure_dir(config.MODELS_DIR)
    city_counts = df["regio2"].value_counts()
    studio_counts = df.loc[studio_mask(df), "regio2"].value_counts()
    regio1_map = df.groupby("regio2")["regio1"].first().to_dict()

    warm_idx = warm_city_table.set_index("regio2")

    lookup = {}
    for regio2, cleaned_rows in city_counts.items():
        regio2 = str(regio2)
        cleaned_rows = int(cleaned_rows)
        studio_rows = int(studio_counts.get(regio2, 0))
        if cleaned_rows < config.CITY_MIN_ROWS_INSUFFICIENT:
            bucket = "insufficient data"
        elif cleaned_rows < config.CITY_MIN_ROWS_LOW_CONFIDENCE:
            bucket = "low confidence"
        else:
            bucket = "normal"

        if regio2 in warm_idx.index:
            wrow = warm_idx.loc[regio2]
            warm_ratio = float(wrow["used_warm_ratio"])
            fallback = str(wrow["fallback_level"])
        else:
            warm_ratio = float(warm_idx["used_warm_ratio"].median()) if len(warm_idx) else 1.3118
            fallback = "national_all"

        lookup[regio2] = {
            "regio1": str(regio1_map.get(regio2, "")),
            "cleaned_rows": cleaned_rows,
            "studio_rows": studio_rows,
            "city_size_flag": bucket,
            "warm_ratio_used": warm_ratio,
            "warm_fallback_level": fallback,
        }

    _save_json(lookup, config.CITY_LOOKUP_JSON)
    return lookup


# ---------------------------------------------------------------------------
# P3: warm rent studios with fallback reporting
# ---------------------------------------------------------------------------

def compute_warm_rent_tables(df: pd.DataFrame, city_counts: pd.Series) -> dict:
    """Median totalRent/baseRent: studio city -> all city -> national."""
    both_all = df[
        df["totalRent"].notna()
        & df[config.TARGET_COL].notna()
        & (df[config.TARGET_COL] > 0)
        & (df["totalRent"] > 0)
    ].copy()
    both_all["warm_ratio"] = both_all["totalRent"] / both_all[config.TARGET_COL]

    both_studio = both_all[studio_mask(both_all)].copy()

    national_all = float(both_all["warm_ratio"].median())
    national_studio = (
        float(both_studio["warm_ratio"].median())
        if len(both_studio) > 0 else national_all
    )

    city_all = both_all.groupby("regio2")["warm_ratio"].agg(
        all_median_ratio="median", all_n="count"
    )
    city_studio = both_studio.groupby("regio2")["warm_ratio"].agg(
        studio_median_ratio="median", studio_n="count"
    )

    rows = []
    for regio2 in city_counts.index:
        regio2 = str(regio2)
        s_med = city_studio["studio_median_ratio"].get(regio2, np.nan)
        s_n = int(city_studio["studio_n"].get(regio2, 0)) if regio2 in city_studio.index else 0
        a_med = city_all["all_median_ratio"].get(regio2, np.nan)
        a_n = int(city_all["all_n"].get(regio2, 0)) if regio2 in city_all.index else 0

        if s_n > 0 and np.isfinite(s_med):
            used = float(s_med)
            fallback = "studio_city"
        elif a_n > 0 and np.isfinite(a_med):
            used = float(a_med)
            fallback = "all_city"
        else:
            used = national_all
            fallback = "national_all"

        rows.append({
            "regio2": regio2,
            "studio_median_ratio": s_med,
            "studio_n": s_n,
            "all_median_ratio": a_med,
            "all_n": a_n,
            "used_warm_ratio": used,
            "fallback_level": fallback,
            "national_all_median": national_all,
            "national_studio_median": national_studio,
        })

    warm_city_df = pd.DataFrame(rows)
    out_city_csv = config.REPORTS_DIR / "stage9a_warm_rent_city.csv"
    warm_city_df.to_csv(out_city_csv, index=False)

    # bucket table
    cities = pd.DataFrame({
        "regio2": city_counts.index.astype(str),
        "cleaned_rows": city_counts.values,
    })
    cities["city_bucket"] = np.where(
        cities["cleaned_rows"] < config.CITY_MIN_ROWS_INSUFFICIENT, "<100",
        np.where(cities["cleaned_rows"] < config.CITY_MIN_ROWS_LOW_CONFIDENCE, "100-299", ">=300")
    )
    merged = warm_city_df.merge(cities[["regio2", "cleaned_rows", "city_bucket"]], on="regio2", how="left")
    bucket_table = merged.groupby("city_bucket").agg(
        n_cities=("regio2", "count"),
        median_used_ratio=("used_warm_ratio", "median"),
        n_studio_city=("fallback_level", lambda s: int((s == "studio_city").sum())),
        n_all_city=("fallback_level", lambda s: int((s == "all_city").sum())),
        n_national=("fallback_level", lambda s: int((s == "national_all").sum())),
    ).reset_index()
    bucket_table["rule"] = bucket_table["city_bucket"].map({
        "<100": "insufficient data", "100-299": "low confidence", ">=300": "normal"
    })
    out_bucket_csv = config.REPORTS_DIR / "stage9a_city_size_table.csv"
    bucket_table.to_csv(out_bucket_csv, index=False)

    print("\n=== STAGE 9a WARM RENT (P3) ===")
    print(f"national all median={national_all:.4f}, national studio median={national_studio:.4f}")
    print(bucket_table.to_string(index=False))
    print(f"[save] {out_city_csv} and {out_bucket_csv}", flush=True)

    return {
        "national_all_median": national_all,
        "national_studio_median": national_studio,
        "fallback_counts": warm_city_df["fallback_level"].value_counts().to_dict(),
        "warm_city_df": warm_city_df,
    }


# ---------------------------------------------------------------------------
# Quantile helpers + CQR (deltas in snapshot euros)
# ---------------------------------------------------------------------------

def fit_xgb_quantile_model(
    X_train_df: pd.DataFrame, y_train_log: np.ndarray, tau: float, params: dict
) -> xgb.XGBRegressor:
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
    model.fit(X_train_df.to_numpy(dtype=np.float32), y_train_log, verbose=False)
    return model


def predict_xgb_quantile_eur(model: xgb.XGBRegressor, X_df: pd.DataFrame) -> np.ndarray:
    return np.exp(model.predict(X_df.to_numpy(dtype=np.float32)))


def sort_q_preds(q10, q50, q90):
    stacked = np.column_stack([q10, q50, q90])
    stacked.sort(axis=1)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2]


def evaluate_interval_table(
    split_name, te_df, q10_eur, q50_eur, q90_eur, city_counts, stage_label
) -> pd.DataFrame:
    y = te_df[config.TARGET_COL].to_numpy(dtype=float)
    buckets = _city_bucket_from_counts(te_df["regio2"], city_counts).to_numpy()
    studio = studio_mask(te_df).to_numpy()
    rows = []
    subsets = [("all", np.ones(len(te_df), dtype=bool))]
    if studio.any():
        subsets.append(("studio", studio))
    for subset_name, smask in subsets:
        for bname in ("all", "<100", "100-299", ">=300"):
            mask = smask if bname == "all" else (smask & (buckets == bname))
            if not mask.any():
                continue
            yt = y[mask]
            lo = q10_eur[mask]
            hi = q90_eur[mask]
            inside = (yt >= lo) & (yt <= hi)
            rows.append({
                "split": split_name,
                "stage": stage_label,
                "subset": subset_name,
                "city_bucket": bname,
                "n": int(mask.sum()),
                "coverage_pct": round(float(inside.mean()) * 100.0, 2),
                "below_q10_pct": round(float((yt < lo).mean()) * 100.0, 2),
                "above_q90_pct": round(float((yt > hi).mean()) * 100.0, 2),
                "mean_width_eur": round(float((hi - lo).mean()), 2),
            })
    return pd.DataFrame(rows)


def run_conformal_for_split(
    split_name, tr_df, te_df, city_counts, chosen_k, params, seed
) -> dict:
    tr = tr_df.reset_index(drop=True)
    te = te_df.reset_index(drop=True)
    fit_df, cal_df = group_split_by_column(
        tr, "geo_plz", config.CONFORMAL_CALIB_FRACTION, seed + 300
    )
    fit_df = fit_df.reset_index(drop=True)
    cal_df = cal_df.reset_index(drop=True)

    fsets_fc = make_feature_sets(fit_df, cal_df, chosen_k, seed)
    X_fit, X_cal = fsets_fc["F2a"]
    y_fit_log = fit_df["log_baseRent"].to_numpy(dtype=float)
    y_cal_eur = cal_df[config.TARGET_COL].to_numpy(dtype=float)

    models = {}
    q_cal_preds = {}
    for tau in config.QUANTILES:
        print(f"[9a-CQR] {split_name} fitting tau={tau}...", flush=True)
        m = fit_xgb_quantile_model(X_fit, y_fit_log, tau, params)
        models[tau] = m
        q_cal_preds[tau] = predict_xgb_quantile_eur(m, X_cal)

    q10_cal, q50_cal, q90_cal = sort_q_preds(
        q_cal_preds[0.1], q_cal_preds[0.5], q_cal_preds[0.9]
    )
    score_lo = q10_cal - y_cal_eur
    score_hi = y_cal_eur - q90_cal
    delta_lo = max(0.0, float(np.quantile(score_lo, 1.0 - config.CONFORMAL_ALPHA_LO)))
    delta_hi = max(0.0, float(np.quantile(score_hi, 1.0 - config.CONFORMAL_ALPHA_HI)))

    fsets_ft = make_feature_sets(fit_df, te, chosen_k, seed)
    _, X_te = fsets_ft["F2a"]
    q_te_preds = {tau: predict_xgb_quantile_eur(models[tau], X_te) for tau in config.QUANTILES}
    q10_te, q50_te, q90_te = sort_q_preds(q_te_preds[0.1], q_te_preds[0.5], q_te_preds[0.9])

    # deltas applied in snapshot euros
    q10_after = np.minimum(q10_te - delta_lo, q50_te)
    q90_after = np.maximum(q90_te + delta_hi, q50_te)

    before_df = evaluate_interval_table(split_name, te, q10_te, q50_te, q90_te, city_counts, "before_cqr")
    after_df = evaluate_interval_table(split_name, te, q10_after, q50_te, q90_after, city_counts, "after_cqr")

    print(f"\n=== STAGE 9a CQR {split_name.upper()} BEFORE/AFTER ===")
    print(pd.concat([before_df, after_df], ignore_index=True).to_string(index=False))
    print(f"[9a-CQR] {split_name} delta_lo={delta_lo:.2f}, delta_hi={delta_hi:.2f}")

    return {
        "split": split_name,
        "delta_lo_eur": delta_lo,
        "delta_hi_eur": delta_hi,
        "before_df": before_df,
        "after_df": after_df,
        "q10_te": q10_te,
        "q50_te": q50_te,
        "q90_te": q90_te,
        "te_df": te,
    }


# ---------------------------------------------------------------------------
# Market anchor simulation (kept from Stage 9a, uses updated scenarios)
# ---------------------------------------------------------------------------

def estimate_market_factor(actuals, preds, m, prior):
    actuals = np.asarray(actuals, dtype=float)
    preds = np.asarray(preds, dtype=float)
    valid = np.isfinite(actuals) & np.isfinite(preds) & (preds > 0)
    ratios = actuals[valid] / preds[valid]
    if len(ratios) == 0:
        return float(prior), float("nan")
    med = float(np.median(ratios))
    k = len(ratios)
    factor = (k * med + m * prior) / (k + m)
    mad = float(np.median(np.abs(ratios - med)))
    return float(factor), mad


def _deal_labels(actuals, q10, q50, q90):
    return np.where(actuals < q10, "cheap", np.where(actuals > q90, "overpriced", "fair"))


def run_market_anchor_simulation(
    te_post, q10_te, q50_te, q90_te, delta_lo, delta_hi, scenario_low, scenario_high
) -> pd.DataFrame:
    prior = 0.5 * (scenario_low + scenario_high)
    y_base = te_post[config.TARGET_COL].to_numpy(dtype=float)
    regio2 = te_post["regio2"].astype(str).to_numpy()
    city_counts_test = te_post["regio2"].value_counts()
    eligible = sorted(city_counts_test[city_counts_test >= config.MARKET_SIM_MIN_CITY_ROWS].index.tolist())
    city_to_pos = {c: np.where(regio2 == c)[0] for c in eligible}
    eligible_mask = np.isin(regio2, eligible)

    q10_cal_base = q10_te - delta_lo
    q90_cal_base = q90_te + delta_hi
    q50_base = q50_te

    rows = []
    rng = np.random.default_rng(config.MARKET_SIM_SEED)

    for s in config.MARKET_SIM_SHIFTS:
        y_shift = y_base * s
        q10_o = s * q10_cal_base[eligible_mask]
        q90_o = s * q90_cal_base[eligible_mask]
        q50_o = s * q50_base[eligible_mask]
        y_e = y_shift[eligible_mask]
        labels_o = _deal_labels(y_e, q10_o, q50_o, q90_o)
        oracle_cov = float(np.mean((y_e >= q10_o) & (y_e <= q90_o)))

        for strat, f_fixed in (
            ("fixed_low", scenario_low), ("fixed_high", scenario_high), ("no_anchor", 1.0)
        ):
            q10_f = f_fixed * q10_cal_base[eligible_mask]
            q90_f = f_fixed * q90_cal_base[eligible_mask]
            q50_f = f_fixed * q50_base[eligible_mask]
            labels_f = _deal_labels(y_e, q10_f, q50_f, q90_f)
            rows.append({
                "shift_s": s, "strategy": strat, "k_comparables": "all",
                "factor_mae": round(abs(f_fixed - s), 4),
                "factor_bias": round(f_fixed - s, 4),
                "coverage_pct": round(float(np.mean((y_e >= q10_f) & (y_e <= q90_f))) * 100, 2),
                "oracle_coverage_pct": round(oracle_cov * 100, 2),
                "label_agreement_pct": round(float(np.mean(labels_f == labels_o)) * 100, 2),
                "n_eval_rows": int(eligible_mask.sum()),
            })

        for k_cmp in config.MARKET_SIM_K_GRID:
            n_eval = 0
            sum_abs = sum_bias = sum_cov = sum_agree = 0.0
            for _ in range(config.MARKET_SIM_REPEATS):
                for city in eligible:
                    pos = city_to_pos[city]
                    n_c = len(pos)
                    if n_c <= k_cmp:
                        continue
                    perm = rng.permutation(n_c)
                    cmp_idx = pos[perm[:k_cmp]]
                    rem_idx = pos[perm[k_cmp:]]
                    f_est, _ = estimate_market_factor(
                        y_shift[cmp_idx], q50_base[cmp_idx],
                        m=config.MARKET_ANCHOR_SHRINK_M, prior=prior
                    )
                    y_rem = y_shift[rem_idx]
                    labels_o_rem = _deal_labels(
                        y_rem, s * q10_cal_base[rem_idx], s * q50_base[rem_idx], s * q90_cal_base[rem_idx]
                    )
                    labels_f_rem = _deal_labels(
                        y_rem, f_est * q10_cal_base[rem_idx], f_est * q50_base[rem_idx], f_est * q90_cal_base[rem_idx]
                    )
                    n_rem = len(rem_idx)
                    n_eval += n_rem
                    sum_abs += n_rem * abs(f_est - s)
                    sum_bias += n_rem * (f_est - s)
                    sum_cov += float(np.sum((y_rem >= f_est * q10_cal_base[rem_idx]) & (y_rem <= f_est * q90_cal_base[rem_idx])))
                    sum_agree += float(np.sum(labels_f_rem == labels_o_rem))
            if n_eval == 0:
                continue
            rows.append({
                "shift_s": s, "strategy": f"anchored_k={k_cmp}", "k_comparables": k_cmp,
                "factor_mae": round(sum_abs / n_eval, 4),
                "factor_bias": round(sum_bias / n_eval, 4),
                "coverage_pct": round((sum_cov / n_eval) * 100, 2),
                "oracle_coverage_pct": round(oracle_cov * 100, 2),
                "label_agreement_pct": round((sum_agree / n_eval) * 100, 2),
                "n_eval_rows": int(n_eval),
            })

    res_df = pd.DataFrame(rows)
    print("\n=== STAGE 9a MARKET ANCHOR SIMULATION ===")
    print(res_df.to_string(index=False))
    out_csv = config.REPORTS_DIR / "stage9a_market_anchor_simulation.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"[save] {out_csv}", flush=True)
    return res_df


# ---------------------------------------------------------------------------
# Paired F1 vs F2a city split
# ---------------------------------------------------------------------------

def compute_f1_vs_f2a_paired_city() -> pd.DataFrame:
    path = config.REPORTS_DIR / "stage5b_city_split_5seeds.csv"
    df = pd.read_csv(path)
    sub = df[
        df["model"].isin(["xgboost_F1", "xgboost_F2a"])
        & df["filter"].isin(["overall", "without_berlin_hamburg"])
    ].copy()
    pivot = sub.pivot_table(
        index=["subset", "filter", "seed"], columns="model", values="mae_eur"
    ).reset_index()
    pivot["diff_f2a_minus_f1_eur"] = pivot["xgboost_F2a"] - pivot["xgboost_F1"]

    summary_rows = []
    for (subset_name, filt), grp in pivot.groupby(["subset", "filter"]):
        diffs = grp["diff_f2a_minus_f1_eur"].to_numpy(dtype=float)
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        se = std_d / np.sqrt(len(diffs)) if len(diffs) > 0 else np.nan
        ci_lo = mean_d - 1.96 * se
        ci_hi = mean_d + 1.96 * se
        summary_rows.append({
            "subset": subset_name,
            "filter": filt,
            "n_seeds": int(len(diffs)),
            "mean_diff_f2a_minus_f1_eur": round(mean_d, 2),
            "std_diff_eur": round(std_d, 2),
            "paired_ci_low": round(ci_lo, 2),
            "paired_ci_high": round(ci_hi, 2),
            "includes_zero_95ci": bool(ci_lo <= 0 <= ci_hi),
        })
    summary_df = pd.DataFrame(summary_rows)
    print("\n=== STAGE 9a CITY SPLIT PAIRED (F2a - F1) ===")
    print(summary_df.to_string(index=False))
    out_sum = config.REPORTS_DIR / "stage9a_f1_vs_f2a_city_paired_summary.csv"
    summary_df.to_csv(out_sum, index=False)
    return summary_df


# ---------------------------------------------------------------------------
# Final quantile models on all cleaned rows + all artifacts
# ---------------------------------------------------------------------------

def train_and_save_final_models(
    df: pd.DataFrame, chosen_k: float, calibration_payload: dict
) -> dict:
    """Fit encoders, OOF target encoding, and final q10/q50/q90 XGBoost models.

    WHY: app needs calibrated q10/q50/q90 in snapshot euros. Save three final
    quantile models trained on all 258,980 cleaned rows (no text).
    """
    _ensure_dir(config.MODELS_DIR)
    t0 = time.time()

    base_enc = FeatureEncoder().fit(df)
    X_base = base_enc.transform(df)
    cat_enc = CategoricalEncoder().fit(df)
    X_cat = cat_enc.transform(df)
    loc_oof = build_oof_location_encodings(df, chosen_k, config.RANDOM_SEED)
    X_all = pd.concat([X_base, X_cat, loc_oof], axis=1)
    y_all_log = df["log_baseRent"].to_numpy(dtype=float)

    params = config.FINAL_MODEL_XGB_PARAMS
    model_files = {}
    for tau in config.QUANTILES:
        tag = f"q{int(tau * 100)}"
        m = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=tau,
            tree_method=config.XGB_TREE_METHOD,
            max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            learning_rate=params["learning_rate"],
            n_estimators=params["n_estimators"],
            subsample=config.XGB_SUBSAMPLE,
            colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
            reg_lambda=config.XGB_REG_LAMBDA,
            random_state=config.XGB_RANDOM_STATE,
            n_jobs=config.XGB_N_JOBS,
        )
        m.fit(X_all.to_numpy(dtype=np.float32), y_all_log, verbose=False)
        fname = f"final_xgb_F2a_{tag}.json"
        fpath = config.MODELS_DIR / fname
        m.save_model(str(fpath))
        model_files[tag] = str(fpath)
        print(f"[save] {fpath}", flush=True)

    # Save feature/cat/target encoders
    fe_payload = {
        "numeric_cols_": list(base_enc.numeric_cols_),
        "boolean_cols_": list(base_enc.boolean_cols_),
        "missing_indicator_cols_": list(base_enc.missing_indicator_cols_),
        "numeric_medians_": _map_float_dict(base_enc.numeric_medians_),
        "top_cities_": list(base_enc.top_cities_),
        "states_": list(base_enc.states_),
        "feature_columns_": list(base_enc.feature_columns_),
        "scaler_mean_": _map_float_dict(base_enc.scaler_mean_),
        "scaler_std_": _map_float_dict(base_enc.scaler_std_),
    }
    _save_json(fe_payload, config.MODELS_DIR / "final_feature_encoder.json")

    ce_payload = {
        "cols_": list(cat_enc.cols_),
        "categories_": {str(k): list(v) for k, v in cat_enc.categories_.items()},
        "reference_": {str(k): str(v) for k, v in cat_enc.reference_.items()},
        "feature_columns_": list(cat_enc.feature_columns_),
    }
    _save_json(ce_payload, config.MODELS_DIR / "final_categorical_encoder.json")

    df_tmp = df.copy()
    df_tmp["_target"] = np.log(df_tmp["baseRent"] / df_tmp["livingSpace"])
    stats = _fit_hierarchy_stats(df_tmp, "_target", chosen_k)
    te_payload = {
        "k": float(stats["k"]),
        "national_mean": float(stats["national_mean"]),
        "state_enc": _map_float_dict(stats["state_enc"]),
        "city_enc": _map_float_dict(stats["city_enc"]),
        "district_enc": _map_float_dict(stats["district_enc"]),
        "city_count": _map_float_dict(stats["city_count"]),
        "district_count": _map_float_dict(stats["district_count"]),
    }
    _save_json(te_payload, config.MODELS_DIR / "final_target_encoding_tables.json")

    feature_list = {"feature_columns": list(X_all.columns)}
    _save_json(feature_list, config.MODELS_DIR / "final_feature_list.json")

    meta = {
        "note": (
            "FINAL QUANTILE MODELS (q10/q50/q90) TRAINED ON ALL 258,980 CLEANED ROWS. "
            "NO HONEST TEST SCORE. ALL REPORTED ACCURACY NUMBERS COME FROM SPLIT-TRAINED "
            "MODELS (STAGES 3-8)."
        ),
        "model_type": "xgboost_F2a_no_text_quantiles",
        "params": params,
        "target_encoding_k": float(chosen_k),
        "n_train_rows": int(len(df)),
        "n_features": int(X_all.shape[1]),
        "model_files": model_files,
        "calibration": calibration_payload,
    }
    _save_json(meta, config.FINAL_MODEL_METADATA_JSON)
    print(
        f"[9a-final] trained q10/q50/q90 on {len(df)} rows, "
        f"{X_all.shape[1]} features in {time.time() - t0:.1f}s",
        flush=True,
    )
    return meta


def main() -> None:
    _ensure_dir(config.REPORTS_DIR)
    df = load_cleaned()
    df = add_log_target_and_size(df)
    city_counts = df["regio2"].value_counts()

    verify_target_cities(df)
    ref_info = compute_reference_and_scenarios(df)
    warm_info = compute_warm_rent_tables(df, city_counts)
    save_city_lookup(df, warm_info["warm_city_df"])
    paired_city_summary = compute_f1_vs_f2a_paired_city()

    tr_post, te_post = split_by_postcode(df)
    tr_post = tr_post.reset_index(drop=True)
    te_post = te_post.reset_index(drop=True)
    chosen_k, _ = choose_target_encoding_k(tr_post)
    params_post = {"max_depth": 10, "min_child_weight": 10, "learning_rate": 0.05, "n_estimators": 470}

    cqr_post = run_conformal_for_split(
        "postcode", tr_post, te_post, city_counts, chosen_k, params_post, config.RANDOM_SEED
    )

    tr_time, te_time = split_forward_time(df)
    tr_time = tr_time.reset_index(drop=True)
    te_time = te_time.reset_index(drop=True)
    params_time = {"max_depth": 8, "min_child_weight": 10, "learning_rate": 0.05, "n_estimators": 655}
    cqr_time = run_conformal_for_split(
        "time_forward", tr_time, te_time, city_counts, chosen_k, params_time, config.RANDOM_SEED
    )

    cqr_all = pd.concat([
        cqr_post["before_df"], cqr_post["after_df"],
        cqr_time["before_df"], cqr_time["after_df"],
    ], ignore_index=True)
    cqr_csv = config.REPORTS_DIR / "stage9a_conformal_cqr_report.csv"
    cqr_all.to_csv(cqr_csv, index=False)

    anchor_df = run_market_anchor_simulation(
        te_post,
        cqr_post["q10_te"], cqr_post["q50_te"], cqr_post["q90_te"],
        cqr_post["delta_lo_eur"], cqr_post["delta_hi_eur"],
        ref_info["scenario_low"], ref_info["scenario_high"],
    )

    calibration_payload = {
        "reference_and_scenarios": ref_info,
        "warm_rent": {
            "national_all_median": warm_info["national_all_median"],
            "national_studio_median": warm_info["national_studio_median"],
            "fallback_counts": warm_info["fallback_counts"],
        },
        "conformal_postcode": {
            "delta_lo_eur": cqr_post["delta_lo_eur"],
            "delta_hi_eur": cqr_post["delta_hi_eur"],
        },
        "conformal_time_forward": {
            "delta_lo_eur": cqr_time["delta_lo_eur"],
            "delta_hi_eur": cqr_time["delta_hi_eur"],
        },
        "conformal_default_used_by_app": "postcode",
        "city_to_regio2": config.CITY_REGIO2_MAP,
        "target_cities": config.TARGET_CITIES,
        "priority_cities_for_manual_entry": config.PRIORITY_CITIES_FOR_MANUAL_ENTRY,
        "city_size_rules": {
            "insufficient_below": config.CITY_MIN_ROWS_INSUFFICIENT,
            "low_confidence_below": config.CITY_MIN_ROWS_LOW_CONFIDENCE,
        },
        "market_anchor": {
            "shrink_m": config.MARKET_ANCHOR_SHRINK_M,
            "prior_midpoint": ref_info["scenario_midpoint"],
        },
    }
    final_meta = train_and_save_final_models(df, chosen_k, calibration_payload)

    print("\n" + "=" * 72)
    print(final_meta["note"])
    print("=" * 72)

    summary_lines = [
        "STAGE 9a SUMMARY (patched)",
        f"reference_and_scenarios: {json.dumps(ref_info, indent=2)}",
        "\nCQR postcode deltas:",
        f"delta_lo={cqr_post['delta_lo_eur']:.2f}, delta_hi={cqr_post['delta_hi_eur']:.2f}",
        "\nCQR time_forward deltas:",
        f"delta_lo={cqr_time['delta_lo_eur']:.2f}, delta_hi={cqr_time['delta_hi_eur']:.2f}",
        "\nPaired city split F2a - F1:",
        paired_city_summary.to_string(index=False),
        "\nWarm rent fallback counts:",
        json.dumps(warm_info["fallback_counts"]),
        f"\nFINAL MODEL NOTE: {final_meta['note']}",
    ]
    summary_path = config.REPORTS_DIR / "stage9a_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[save] {summary_path}")

    assert ref_info["scenario_low"] > 1.0
    assert ref_info["scenario_high"] >= ref_info["scenario_low"]
    assert cqr_post["delta_lo_eur"] >= 0 and cqr_post["delta_hi_eur"] >= 0
    assert len(anchor_df) > 0
    print("[test] all Stage 9a patched assertions passed")


if __name__ == "__main__":
    main()