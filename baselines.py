# baselines.py
# WHY: Stage 3 evaluates two "do nothing smart" rules before any ML model:
# (1) per-city median rent, (2) per-city median rent per m2 times size.
# Every statistic is learned from TRAIN ONLY, and errors are reported in
# euros (MAE) and percent (MAPE) on all three locked splits, studio proxy,
# and city-size buckets.

import numpy as np
import pandas as pd

import config
from features import (
    add_log_target_and_size,
    load_cleaned,
    split_by_city,
    split_by_postcode,
    split_forward_time,
)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def mae_eur(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error in euros.

    WHY: locked spec reports MAE in euros after any back-transform.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def mape_pct(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error in percent.

    WHY: scale-free companion to MAE; baseRent >= 50 after cleaning so no
    division-by-zero guard is needed, but we add one to be safe.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true_arr) > 0, np.abs(y_true_arr), 1.0)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr) / denom) * 100.0)


def studio_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask for the locked studio proxy (1 room, 15-50 m2).

    WHY: studio MAE is reported separately from all-apartment MAE.
    """
    return (
        df["noRooms"].between(config.STUDIO_ROOMS, config.STUDIO_ROOMS)
        & df["livingSpace"].between(
            config.STUDIO_SPACE_MIN, config.STUDIO_SPACE_MAX
        )
    )


# ---------------------------------------------------------------------------
# Baseline 1: per-city median rent (with state -> national fallback)
# ---------------------------------------------------------------------------

def fit_city_median_rent(train_df: pd.DataFrame) -> dict:
    """Learn median baseRent per city, per state, and nationally from train.

    WHY: the simplest baseline; every fallback level is stored so unseen test
    cities (city split) and unseen states (e.g. city-states) can be handled
    explicitly.
    """
    return {
        "city": train_df.groupby("regio2")[config.TARGET_COL].median(),
        "state": train_df.groupby("regio1")[config.TARGET_COL].median(),
        "national": float(train_df[config.TARGET_COL].median()),
    }


def predict_city_median_rent(df: pd.DataFrame, tables: dict) -> np.ndarray:
    """Predict baseRent using city median -> state median -> national median.

    WHY: city median is the baseline; fallback prevents NaN when a city was
    not seen in train (especially in the city group split).
    """
    pred = pd.Series(tables["national"], index=df.index, dtype=float)
    # state replaces national where state is known
    pred = df["regio1"].map(tables["state"]).fillna(pred)
    # city replaces state/national where city is known
    pred = df["regio2"].map(tables["city"]).fillna(pred)
    return pred.to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Baseline 2: per-city median rent per m2 * livingSpace
# ---------------------------------------------------------------------------

def fit_city_median_rent_per_m2(train_df: pd.DataFrame) -> dict:
    """Learn median rent/m2 per city, per state, nationally from train.

    WHY: second baseline accounts for apartment size; city differences in
    EUR/m2 are captured, then multiplied by the test row's livingSpace.
    """
    rpm2 = train_df[config.TARGET_COL] / train_df["livingSpace"]
    return {
        "city": rpm2.groupby(train_df["regio2"]).median(),
        "state": rpm2.groupby(train_df["regio1"]).median(),
        "national": float(rpm2.median()),
    }


def predict_city_median_rent_per_m2(
    df: pd.DataFrame, tables: dict
) -> np.ndarray:
    """Predict baseRent = fallback median rent/m2 * livingSpace.

    WHY: same city->state->national fallback order as baseline 1, then scaled
    by each listing's size.
    """
    pred_rpm2 = pd.Series(tables["national"], index=df.index, dtype=float)
    pred_rpm2 = df["regio1"].map(tables["state"]).fillna(pred_rpm2)
    pred_rpm2 = df["regio2"].map(tables["city"]).fillna(pred_rpm2)
    return (
        pred_rpm2.to_numpy(dtype=float)
        * df["livingSpace"].to_numpy(dtype=float)
    )


# ---------------------------------------------------------------------------
# Fallback diagnostics
# ---------------------------------------------------------------------------

def fallback_counts(df: pd.DataFrame, tables: dict) -> dict:
    """Count how many test rows use city, state, or national fallback.

    WHY: silent fallback would hide that the city baseline is mostly state/
    national in the city split; we report counts explicitly.
    """
    city_seen = df["regio2"].isin(tables["city"].index)
    state_seen = df["regio1"].isin(tables["state"].index)
    return {
        "city": int(city_seen.sum()),
        "state": int((~city_seen & state_seen).sum()),
        "national": int((~city_seen & ~state_seen).sum()),
    }


# ---------------------------------------------------------------------------
# Evaluation by subset + city-size bucket
# ---------------------------------------------------------------------------

def _city_bucket_from_counts(
    city_series: pd.Series, city_counts: pd.Series
) -> pd.Series:
    """Map each row to city-size bucket based on full cleaned dataset counts.

    WHY: locked spec requires MAE per city-size bucket (<100, 100-299, >=300)
    using cleaned listing counts per city.
    """
    counts = city_series.map(city_counts).fillna(0)
    bucket = np.where(
        counts < config.CITY_MIN_ROWS_INSUFFICIENT,
        "<100",
        np.where(
            counts < config.CITY_MIN_ROWS_LOW_CONFIDENCE,
            "100-299",
            ">=300",
        ),
    )
    return pd.Series(bucket, index=city_series.index)


def _metric_row(
    split_name: str,
    baseline_name: str,
    subset_name: str,
    bucket_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    """Build one report row with n, MAE, MAPE.

    WHY: one helper keeps all evaluation rows in the same schema for CSV.
    """
    return {
        "split": split_name,
        "baseline": baseline_name,
        "subset": subset_name,
        "city_bucket": bucket_name,
        "n": int(len(y_true)),
        "mae_eur": round(mae_eur(y_true, y_pred), 2),
        "mape_pct": round(mape_pct(y_true, y_pred), 2),
    }


def evaluate_predictions(
    split_name: str,
    baseline_name: str,
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    city_counts: pd.Series,
) -> list[dict]:
    """Evaluate one baseline on overall, studio, and city-size buckets.

    WHY: locked spec requires MAE in euros overall, on studios separately,
    and per city-size bucket. Returning rows makes reporting uniform.
    """
    rows: list[dict] = []
    buckets = _city_bucket_from_counts(test_df["regio2"], city_counts)
    studio = studio_mask(test_df)

    y_true = test_df[config.TARGET_COL]

    # Overall + buckets on all rows
    rows.append(
        _metric_row(split_name, baseline_name, "all", "all", y_true, y_pred)
    )
    for b in ("<100", "100-299", ">=300"):
        mask = (buckets == b).to_numpy()
        if mask.sum() > 0:
            rows.append(
                _metric_row(
                    split_name,
                    baseline_name,
                    "all",
                    b,
                    y_true[mask],
                    y_pred[mask],
                )
            )

    # Studio subset + buckets on studios
    st_mask = studio.to_numpy()
    if st_mask.sum() > 0:
        rows.append(
            _metric_row(
                split_name,
                baseline_name,
                "studio",
                "all",
                y_true[st_mask],
                y_pred[st_mask],
            )
        )
        for b in ("<100", "100-299", ">=300"):
            mask = st_mask & (buckets == b).to_numpy()
            if mask.sum() > 0:
                rows.append(
                    _metric_row(
                        split_name,
                        baseline_name,
                        "studio",
                        b,
                        y_true[mask],
                        y_pred[mask],
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# Run all splits x baselines
# ---------------------------------------------------------------------------

def run_baselines_for_split(
    split_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    city_counts: pd.Series,
) -> tuple[list[dict], list[str]]:
    """Fit both baselines on train and evaluate on test for one split.

    WHY: one function per split keeps train/test isolation obvious and makes
    it impossible to fit on test by accident.
    """
    rows: list[dict] = []
    notes: list[str] = []

    # Baseline 1: city median rent
    t1 = fit_city_median_rent(train_df)
    p1 = predict_city_median_rent(test_df, t1)
    fc1 = fallback_counts(test_df, t1)
    rows.extend(
        evaluate_predictions(
            split_name, "city_median_rent", test_df, p1, city_counts
        )
    )
    notes.append(
        f"{split_name} / city_median_rent fallback counts: {fc1}"
    )

    # Baseline 2: city median rent/m2 * size
    t2 = fit_city_median_rent_per_m2(train_df)
    p2 = predict_city_median_rent_per_m2(test_df, t2)
    fc2 = fallback_counts(test_df, t2)
    rows.extend(
        evaluate_predictions(
            split_name, "city_median_rpm2_x_size", test_df, p2, city_counts
        )
    )
    notes.append(
        f"{split_name} / city_median_rpm2_x_size fallback counts: {fc2}"
    )

    return rows, notes


def save_baseline_report(rows: list[dict], notes: list[str]) -> None:
    """Save report to CSV and text summary.

    WHY: Stage 3 output must be auditable in reports/ for README/viva.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df = pd.DataFrame(rows)
    out_csv = config.REPORTS_DIR / "baseline_report.csv"
    report_df.to_csv(out_csv, index=False)

    out_txt = config.REPORTS_DIR / "baseline_summary.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        f.write("BASELINE SUMMARY\n")
        f.write("================\n\n")
        f.write(report_df.to_string(index=False))
        f.write("\n\nFALLBACK NOTES\n--------------\n")
        f.write("\n".join(notes) + "\n")

    print(f"[save] {out_csv}")
    print(f"[save] {out_txt}")


if __name__ == "__main__":
    df = load_cleaned()
    # Keeps data shape identical to features stage; livingSpace already clean.
    df = add_log_target_and_size(df)

    # City counts from full cleaned dataset for reporting buckets only.
    city_counts = df["regio2"].value_counts()

    all_rows: list[dict] = []
    all_notes: list[str] = []

    # Split (a): postcode
    tr_post, te_post = split_by_postcode(df)
    r, n = run_baselines_for_split(
        "postcode", tr_post, te_post, city_counts
    )
    all_rows.extend(r)
    all_notes.extend(n)

    # Split (b): city
    tr_city, te_city = split_by_city(df)
    r, n = run_baselines_for_split("city", tr_city, te_city, city_counts)
    all_rows.extend(r)
    all_notes.extend(n)

    # Split (c): forward time
    tr_time, te_time = split_forward_time(df)
    r, n = run_baselines_for_split(
        "time_forward", tr_time, te_time, city_counts
    )
    all_rows.extend(r)
    all_notes.extend(n)

    report_df = pd.DataFrame(all_rows)
    print("\n[baseline] report:")
    print(report_df.to_string(index=False))
    for note in all_notes:
        print("[baseline]", note)

    # Assertions: predictions/metrics must be finite and non-negative,
    # and every evaluation row must have rows > 0.
    assert len(all_rows) > 0
    for row in all_rows:
        assert np.isfinite(row["mae_eur"]) and row["mae_eur"] >= 0
        assert np.isfinite(row["mape_pct"]) and row["mape_pct"] >= 0
        assert row["n"] > 0
    print("[test] all Stage 3 baseline assertions passed")
    save_baseline_report(all_rows, all_notes)