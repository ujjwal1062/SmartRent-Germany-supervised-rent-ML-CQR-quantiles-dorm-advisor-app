# audit_stage3.py
# WHY: read-only audit of Stage 3 outputs before starting Stage 4.
# Prints postcode city_median_rpm2_x_size rows and city-split Berlin/Hamburg impact.

import numpy as np
import pandas as pd

import config
from features import add_log_target_and_size, load_cleaned, split_by_city
from baselines import (
    fit_city_median_rent_per_m2,
    predict_city_median_rent_per_m2,
    mae_eur,
    studio_mask,
)


def _city_bucket(te_df: pd.DataFrame, full_counts: pd.Series) -> pd.Series:
    counts = te_df["regio2"].map(full_counts).fillna(0)
    return pd.Series(
        np.where(
            counts < config.CITY_MIN_ROWS_INSUFFICIENT,
            "<100",
            np.where(
                counts < config.CITY_MIN_ROWS_LOW_CONFIDENCE,
                "100-299",
                ">=300",
            ),
        ),
        index=te_df.index,
    )


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 1. Postcode split: city_median_rpm2_x_size rows from saved CSV
    # ------------------------------------------------------------------
    report_csv = config.REPORTS_DIR / "baseline_report.csv"
    rep = pd.read_csv(report_csv)
    post_rep = rep[
        (rep["split"] == "postcode")
        & (rep["baseline"] == "city_median_rpm2_x_size")
    ]
    print("\n=== 1. POSTCODE SPLIT: city_median_rpm2_x_size ===")
    print(post_rep.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. City split: top 15 held-out cities + Berlin/Hamburg impact
    # ------------------------------------------------------------------
    df = load_cleaned()
    df = add_log_target_and_size(df)
    full_city_counts = df["regio2"].value_counts()

    tr_city, te_city = split_by_city(df)
    te_counts = te_city["regio2"].value_counts()

    print("\n=== 2a. CITY SPLIT: TOP 15 HELD-OUT CITIES BY ROW COUNT ===")
    print(te_counts.head(15).to_string())

    print("\n=== 2b. BERLIN / HAMBURG MEMBERSHIP ===")
    for city in ("Berlin", "Hamburg"):
        in_test = bool((te_city["regio2"] == city).any())
        in_train = bool((tr_city["regio2"] == city).any())
        n_test = int((te_city["regio2"] == city).sum())
        n_train = int((tr_city["regio2"] == city).sum())
        print(
            f"{city}: in_test={in_test} (n={n_test}), "
            f"in_train={in_train} (n={n_train})"
        )

    # Fit baseline 2 on city-split train only
    tables = fit_city_median_rent_per_m2(tr_city)
    pred = predict_city_median_rent_per_m2(te_city, tables)
    y_true = te_city[config.TARGET_COL].to_numpy(dtype=float)

    def _mae_mask(mask: np.ndarray) -> tuple[int, float]:
        if mask.sum() == 0:
            return 0, float("nan")
        return int(mask.sum()), mae_eur(y_true[mask], pred[mask])

    is_berlin = (te_city["regio2"] == "Berlin").to_numpy()
    is_hamburg = (te_city["regio2"] == "Hamburg").to_numpy()

    print("\n=== 2c. CITY SPLIT city_median_rpm2_x_size MAE (BERLIN/HAMBURG) ===")
    for label, mask in (
        ("overall (all held-out rows)", np.ones(len(te_city), dtype=bool)),
        ("without Berlin", ~is_berlin),
        ("without Hamburg", ~is_hamburg),
        ("without Berlin AND Hamburg", ~(is_berlin | is_hamburg)),
        ("Berlin rows only", is_berlin),
        ("Hamburg rows only", is_hamburg),
    ):
        n, val = _mae_mask(mask)
        print(f"{label:<32} n={n:<6} MAE={val:.2f} EUR")

    # Optional: also show studio-only breakdown for the same masks
    st = studio_mask(te_city).to_numpy()
    print("\n=== 2d. STUDIO-ONLY (city split, city_median_rpm2_x_size) ===")
    for label, mask in (
        ("studio overall", st),
        ("studio without Berlin", st & ~is_berlin),
        ("studio without Hamburg", st & ~is_hamburg),
        ("studio without Berlin & Hamburg", st & ~(is_berlin | is_hamburg)),
    ):
        n, val = _mae_mask(mask)
        print(f"{label:<32} n={n:<6} MAE={val:.2f} EUR")