# features.py
# WHY: Stage 2 turns cleaned rows into model-ready features and defines the
# three splits + GroupKFold. Everything statistical (medians, city vocabulary,
# scaling stats) is fitted on TRAIN ONLY.

import time

import numpy as np
import pandas as pd

import config
from cleaning import run_cleaning


# ---------------------------------------------------------------------------
# Safe cache helpers
# ---------------------------------------------------------------------------

def _read_csv_with_retry(path, retries: int = 3, delay: float = 1.0):
    """Read a CSV, retrying on PermissionError.

    WHY: antivirus or another process can briefly lock a file after it is
    written. A short retry avoids a false failure.
    """
    last_exc = None
    for attempt in range(retries):
        try:
            return pd.read_csv(path, low_memory=False)
        except PermissionError as exc:
            last_exc = exc
            print(
                f"[load_cleaned] read locked on attempt {attempt + 1}/{retries}: "
                f"{path}"
            )
            time.sleep(delay)
    raise last_exc


def _try_write_cache(df: pd.DataFrame, cache_csv) -> None:
    """Write the cleaned cache, but never crash if the file is locked.

    WHY: the cache is only an optimisation; failing to save it must not stop
    the pipeline.
    """
    try:
        df.to_csv(cache_csv, index=False)
        print(f"[load_cleaned] saved cache: {cache_csv} shape={df.shape}")
    except OSError as exc:
        print(
            f"[load_cleaned] WARNING: could not save cache {cache_csv}: {exc}"
        )


# ---------------------------------------------------------------------------
# Load cleaned data (with a small cache so we do not re-clean every run)
# ---------------------------------------------------------------------------

def load_cleaned() -> pd.DataFrame:
    """Return the cleaned DataFrame, using a cached CSV when available.

    WHY: cleaning takes a few seconds and prints a long report; caching the
    result keeps Stage 2 runs quiet while remaining reproducible. If the
    cache is locked, read-only, empty, or corrupt, we fall back to running
    cleaning again instead of crashing.
    """
    cache_dir = config.PROJECT_ROOT / "data_processed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_csv = cache_dir / "cleaned_immo.csv"

    if cache_csv.exists():
        try:
            df = _read_csv_with_retry(cache_csv)
            print(f"[load_cleaned] cache hit: {cache_csv} shape={df.shape}")
            return df
        except PermissionError as exc:
            print(
                f"[load_cleaned] cache is locked or read-only: {cache_csv} "
                f"({exc})"
            )
            print(
                "[load_cleaned] falling back to re-running cleaning; "
                "cache will not be overwritten"
            )
            df, _ = run_cleaning()
            return df
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            print(
                f"[load_cleaned] cache is empty or corrupt: {cache_csv} "
                f"({exc})"
            )
            print("[load_cleaned] regenerating cache from raw data")
            df, _ = run_cleaning()
            _try_write_cache(df, cache_csv)
            return df

    df, _ = run_cleaning()
    _try_write_cache(df, cache_csv)
    return df


def add_log_target_and_size(df: pd.DataFrame) -> pd.DataFrame:
    """Add log(baseRent) target and log(livingSpace) feature.

    WHY: locked spec: model log(baseRent) so effects are multiplicative and
    errors scale-free; report MAE in euros after back-transform.
    """
    out = df.copy()
    # livingSpace is >= 10 after cleaning, so log is always safe.
    out["log_livingSpace"] = np.log(out["livingSpace"])
    out["log_baseRent"] = np.log(out[config.TARGET_COL])
    return out


def clean_year_constructed(df: pd.DataFrame) -> pd.DataFrame:
    """Set impossible yearConstructed values to NaN.

    WHY: no row is dropped for yearConstructed (per your decision); instead
    invalid years become NaN and the encoder adds a missing indicator.
    """
    out = df.copy()
    years = pd.to_numeric(out["yearConstructed"], errors="coerce")
    valid = years.between(
        config.YEAR_CONSTRUCTED_MIN, config.YEAR_CONSTRUCTED_MAX
    )
    out["yearConstructed"] = years.where(valid, np.nan)
    return out


# ---------------------------------------------------------------------------
# Feature encoder (fit on train only, transform any split)
# ---------------------------------------------------------------------------

class FeatureEncoder:
    """Fit imputation/encoding statistics on train, apply to any split.

    WHY: a simple class with fit/transform makes the train-only rule explicit
    and easy to explain in an interview. No global state, no leakage.
    """

    def __init__(self) -> None:
        self.numeric_cols_: list[str] = []
        self.boolean_cols_: list[str] = list(config.BOOLEAN_FEATURES)
        self.missing_indicator_cols_: list[str] = []
        self.numeric_medians_: dict[str, float] = {}
        self.top_cities_: list[str] = []
        self.states_: list[str] = []
        self.feature_columns_: list[str] = []
        self.scaler_mean_: dict[str, float] = {}
        self.scaler_std_: dict[str, float] = {}

    def _base_numeric_cols(self) -> list[str]:
        # Include log_livingSpace as required by locked spec #3.
        return list(config.NUMERIC_FEATURES) + ["log_livingSpace"]

    def _to_binary(self, series: pd.Series) -> pd.Series:
        # Normalise booleans/0-1/float values to float 0/1; NaN stays NaN.
        mapped = series.replace({True: 1, False: 0})
        return pd.to_numeric(mapped, errors="coerce")

    def fit(self, train_df: pd.DataFrame) -> "FeatureEncoder":
        """Learn medians, vocabularies and scaler stats from train rows only.

        WHY: every statistic that could leak test information is computed
        here from train_df and stored for transform().
        """
        # Reset state so re-fitting on the same object cannot duplicate stats.
        self.missing_indicator_cols_ = []
        self.numeric_medians_ = {}
        self.feature_columns_ = []
        self.scaler_mean_ = {}
        self.scaler_std_ = {}

        df = clean_year_constructed(train_df)
        self.numeric_cols_ = self._base_numeric_cols()

        # Decide which columns get a missing indicator based on TRAIN missingness.
        for col in self.numeric_cols_ + self.boolean_cols_:
            if col in df.columns and df[col].isna().any():
                self.missing_indicator_cols_.append(f"{col}_missing")

        # Numeric medians (for imputation).
        for col in self.numeric_cols_:
            median = pd.to_numeric(df[col], errors="coerce").median()
            self.numeric_medians_[col] = 0.0 if pd.isna(median) else float(median)

        # City vocabulary: only cities with >= threshold rows in TRAIN.
        city_counts = df["regio2"].value_counts()
        self.top_cities_ = sorted(
            city_counts[city_counts >= config.TOP_CITY_MIN_TRAIN_ROWS].index.tolist()
        )
        # Bundesland vocabulary from train.
        self.states_ = sorted(df["regio1"].dropna().unique().tolist())

        # Fit transform on train once to learn column order and scaling stats.
        encoded = self.transform(train_df, add_indicators=True)
        self.feature_columns_ = list(encoded.columns)

        for col in self.feature_columns_:
            vals = encoded[col].astype(float)
            mean = float(vals.mean())
            std = float(vals.std(ddof=0))
            self.scaler_mean_[col] = mean
            self.scaler_std_[col] = std if std > 0 else 1.0

        return self

    def transform(
        self, df: pd.DataFrame, add_indicators: bool = True
    ) -> pd.DataFrame:
        """Apply learned imputation/encoding to any DataFrame.

        WHY: test/validation splits must use train statistics, never their
        own. `add_indicators` is False only for the internal fit pass to
        avoid recursion.
        """
        out = clean_year_constructed(df).copy()

        # WHY: make transform robust if caller passes a cleaned frame before
        # add_log_target_and_size. This prevents a silent KeyError later.
        if "log_livingSpace" not in out.columns:
            out["log_livingSpace"] = np.log(
                pd.to_numeric(out["livingSpace"], errors="coerce")
            )

        # 1. Missing indicators (using pre-imputation NaN pattern).
        if add_indicators:
            for ind_col in self.missing_indicator_cols_:
                base_col = ind_col.replace("_missing", "")
                out[ind_col] = out[base_col].isna().astype(int)

        # 2. Impute numeric features.
        for col in self.numeric_cols_:
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals.fillna(self.numeric_medians_[col])

        # 3. Booleans -> 0/1, fill NaN with 0.
        for col in self.boolean_cols_:
            vals = self._to_binary(out[col])
            out[col] = vals.fillna(0).astype(float)

        # 4. Location dummies. Build each block as a dict then one DataFrame
        # WHY: inserting 167 city columns one by one triggered pandas
        # PerformanceWarning (highly fragmented DataFrame). One dict -> one
        # DataFrame is faster and keeps output identical.
        state_data = {
            f"state_{state}": (out["regio1"] == state).astype(int).to_numpy()
            for state in self.states_
        }
        state_dummies = pd.DataFrame(state_data, index=out.index)

        is_top_city = out["regio2"].isin(self.top_cities_)
        city_data = {
            f"city_{city}": (out["regio2"] == city).astype(int).to_numpy()
            for city in self.top_cities_
        }
        city_data["city_other_city"] = (~is_top_city).astype(int).to_numpy()
        city_dummies = pd.DataFrame(city_data, index=out.index)

        parts = [
            out[self.numeric_cols_],
            out[self.boolean_cols_],
        ]
        if add_indicators and self.missing_indicator_cols_:
            parts.append(out[self.missing_indicator_cols_])
        parts.extend([state_dummies, city_dummies])

        encoded = pd.concat(parts, axis=1)

        # During fit(), feature_columns_ is not set yet; return as built.
        if self.feature_columns_:
            encoded = encoded.reindex(columns=self.feature_columns_, fill_value=0)

        return encoded.astype(float)

    def standardize(self, X: pd.DataFrame) -> pd.DataFrame:
        """Z-score a feature frame using TRAIN mean/std stored during fit.

        WHY: linear regression and gradient descent need scaled inputs; the
        scaler stats come only from train, never from the target split.
        """
        out = X.copy()
        for col in out.columns:
            mean = self.scaler_mean_.get(col, 0.0)
            std = self.scaler_std_.get(col, 1.0)
            out[col] = (out[col].astype(float) - mean) / std
        return out


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------

def assert_no_leakage(X: pd.DataFrame) -> None:
    """Fail if target, postcode or excluded columns appear in features.

    WHY: this single guard prevents the most common silent bug in this project:
    accidentally feeding totalRent, pricetrend, binned target or postcode into
    the model.
    """
    forbidden = set(config.EXCLUDED_COLUMNS) | {
        config.TARGET_COL,
        "log_baseRent",
        "geo_plz",
    }
    present = forbidden & set(X.columns)
    if present:
        raise AssertionError(f"Leakage columns in X: {sorted(present)}")

    for prefix in config.EXCLUDED_PREFIXES:
        bad = [c for c in X.columns if c.startswith(prefix)]
        if bad:
            raise AssertionError(f"Excluded prefix columns in X: {bad}")


# ---------------------------------------------------------------------------
# Splits (all three required by locked spec #6)
# ---------------------------------------------------------------------------

def _shuffled_groups(groups: pd.Series, seed: int) -> np.ndarray:
    """Return unique non-null group values in a reproducible shuffled order.

    WHY: all group splits must be deterministic with a fixed seed.
    """
    unique = pd.Series(groups.dropna().unique())
    shuffled = unique.sample(frac=1.0, random_state=seed)
    return shuffled.to_numpy()


def group_split_by_column(
    df: pd.DataFrame, group_col: str, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows so all rows of a group land entirely in train or test.

    WHY: random row splits leak area/city information; grouping by postcode
    or city tests the model on unseen locations.
    """
    groups = _shuffled_groups(df[group_col], seed)
    n_test = max(1, int(round(len(groups) * test_size)))
    test_groups = set(groups[:n_test])
    train_groups = set(groups[n_test:])

    if test_groups & train_groups:
        raise AssertionError("Group overlap between train and test")

    mask_test = df[group_col].isin(test_groups)
    train_df = df.loc[~mask_test].copy()
    test_df = df.loc[mask_test].copy()

    if len(test_df) == 0 or len(train_df) == 0:
        raise ValueError("One split side is empty; check group column")

    return train_df, test_df


def split_by_postcode(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group split by geo_plz (unseen postcode areas).

    WHY: locked spec split (a): unseen areas test.
    """
    return group_split_by_column(df, "geo_plz", config.TEST_SIZE, config.RANDOM_SEED)


def split_by_city(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group split by regio2 (strict: unseen cities -> other_city).

    WHY: locked spec split (b): unseen cities test; combined with the encoder
    this forces test cities into city_other_city.
    """
    return group_split_by_column(df, "regio2", config.TEST_SIZE, config.RANDOM_SEED)


def split_forward_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on Sep18+May19+Oct19, test on Feb20.

    WHY: locked spec split (c): forward-in-time test checks temporal drift.
    """
    mask_test = df[config.SNAPSHOT_COL] == "Feb20"
    train_df = df.loc[~mask_test].copy()
    test_df = df.loc[mask_test].copy()
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError("Forward time split produced an empty side")
    return train_df, test_df


# ---------------------------------------------------------------------------
# 5-fold GroupKFold (from scratch, deterministic)
# ---------------------------------------------------------------------------

def group_kfold_indices(
    df: pd.DataFrame,
    group_col: str,
    n_splits: int = config.N_FOLDS,
    seed: int = config.RANDOM_SEED,
):
    """Yield (fold, train_idx, val_idx) with no group overlap per fold.

    WHY: locked spec requires 5-fold GroupKFold, never random row splits.
    Implementing it directly makes the group logic transparent.
    """
    groups = _shuffled_groups(df[group_col], seed)
    if len(groups) < n_splits:
        raise ValueError("Not enough unique groups for requested folds")

    folds = np.array_split(groups, n_splits)
    for fold_idx in range(n_splits):
        val_groups = set(folds[fold_idx])
        train_groups = set(groups) - val_groups

        if val_groups & train_groups:
            raise AssertionError("GroupKFold overlap")

        val_mask = df[group_col].isin(val_groups).to_numpy()
        train_idx = np.flatnonzero(~val_mask)
        val_idx = np.flatnonzero(val_mask)
        yield fold_idx, train_idx, val_idx


# ---------------------------------------------------------------------------
# Stage 2 report + smoke test
# ---------------------------------------------------------------------------

def save_stage2_report(report_lines: list[str]) -> None:
    """Write the Stage 2 summary to reports/stage2_summary.txt.

    WHY: the report documents vocabulary size, dummies and split sizes for the
    viva/README audit trail.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS_DIR / "stage2_summary.txt"
    path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"[save] {path}")


if __name__ == "__main__":
    lines: list[str] = []

    df = load_cleaned()
    df = add_log_target_and_size(df)
    lines.append(f"cleaned rows={len(df)} cols={df.shape[1]}")

    # --- Split (a): postcode group ---
    tr_post, te_post = split_by_postcode(df)
    enc_post = FeatureEncoder().fit(tr_post)
    X_tr_post = enc_post.transform(tr_post)
    X_te_post = enc_post.transform(te_post)
    assert_no_leakage(X_tr_post)
    assert_no_leakage(X_te_post)
    assert set(tr_post["geo_plz"]).isdisjoint(set(te_post["geo_plz"]))

    # --- Split (b): city group ---
    tr_city, te_city = split_by_city(df)
    enc_city = FeatureEncoder().fit(tr_city)
    X_tr_city = enc_city.transform(tr_city)
    X_te_city = enc_city.transform(te_city)
    assert_no_leakage(X_tr_city)
    assert_no_leakage(X_te_city)
    assert set(tr_city["regio2"]).isdisjoint(set(te_city["regio2"]))

    # --- Split (c): forward time ---
    tr_time, te_time = split_forward_time(df)
    enc_time = FeatureEncoder().fit(tr_time)
    X_tr_time = enc_time.transform(tr_time)
    X_te_time = enc_time.transform(te_time)
    assert_no_leakage(X_tr_time)
    assert_no_leakage(X_te_time)
    assert set(tr_time[config.SNAPSHOT_COL]) == {"Sep18", "May19", "Oct19"}
    assert set(te_time[config.SNAPSHOT_COL]) == {"Feb20"}

    # --- GroupKFold check on postcode split train ---
    fold_sizes = []
    for fold, tr_idx, val_idx in group_kfold_indices(
        tr_post, "geo_plz", config.N_FOLDS, config.RANDOM_SEED
    ):
        assert len(set(tr_idx) & set(val_idx)) == 0
        fold_sizes.append((fold, len(tr_idx), len(val_idx)))

    # Log target sanity: exp(log) recovers baseRent
    assert np.allclose(np.exp(df["log_baseRent"]), df[config.TARGET_COL])

    lines.append(f"postcode split: train={len(tr_post)} test={len(te_post)}")
    lines.append(f"city split:     train={len(tr_city)} test={len(te_city)}")
    lines.append(f"time split:     train={len(tr_time)} test={len(te_time)}")
    lines.append(
        f"top_cities (>= {config.TOP_CITY_MIN_TRAIN_ROWS} train rows): "
        f"{len(enc_post.top_cities_)}"
    )
    lines.append(f"states: {len(enc_post.states_)}")
    lines.append(f"feature columns: {len(enc_post.feature_columns_)}")
    lines.append(f"missing indicators: {enc_post.missing_indicator_cols_}")
    lines.append(f"GroupKFold folds: {fold_sizes}")

    for line in lines:
        print("[stage2]", line)
    save_stage2_report(lines)
    print("[test] all Stage 2 assertions passed")