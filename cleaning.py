# cleaning.py
# WHY: cleaning is a separate stage because every threshold must be visible
# and every removed row must be counted. Silent dropping hides data bugs.

import pandas as pd

import config
from locator import find_dataset


# ---------------------------------------------------------------------------
# Loading + type guards
# ---------------------------------------------------------------------------

def _validate_columns(df: pd.DataFrame) -> None:
    """Fail loudly if any column used by cleaning rules is missing.

    WHY: a renamed or missing column would otherwise cause a confusing error
    later or silently disable a rule.
    """
    required = (
        {config.TARGET_COL, "livingSpace", "noRooms", config.SNAPSHOT_COL}
        | set(config.DEDUP_KEY_COLS)
    )
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")


def load_raw() -> pd.DataFrame:
    """Load the raw CSV and coerce cleaning columns to numeric.

    WHY: the cleaning report must see the raw junk first, so no row filtering
    happens here. We print any non-numeric values converted to NaN so a
    number-format problem (e.g. German "1.200,50") is visible immediately.
    """
    path = find_dataset()
    df = pd.read_csv(path, low_memory=False)
    print(f"[load] {path}  shape={df.shape}")

    _validate_columns(df)

    # WHY: coerce the three cleaning columns explicitly. errors="coerce"
    # turns unparseable values into NaN, and we report the count so this
    # conversion is never silent.
    for col in (config.TARGET_COL, "livingSpace", "noRooms"):
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        if after_na > before_na:
            print(
                f"[load] WARNING: {after_na - before_na} non-numeric "
                f"{col} values converted to NaN"
            )

    print("[load] key dtypes:")
    print(
        df[[config.TARGET_COL, "livingSpace", "noRooms",
            config.SNAPSHOT_COL]].dtypes
    )
    return df


# ---------------------------------------------------------------------------
# Report helper
# ---------------------------------------------------------------------------

def _report_rule(name: str, before: int, after: int,
                 report: list[dict]) -> None:
    """Record one rule's before/after row counts and print the delta.

    WHY: this is the audit trail. Every rule must show how many rows it
    removed so no filtering happens silently.
    """
    removed = before - after
    report.append({
        "rule": name,
        "before": before,
        "after": after,
        "removed": removed,
    })
    print(f"[clean] {name:<24} removed={removed:>7}  kept={after:>7}")


# ---------------------------------------------------------------------------
# Individual cleaning rules
# ---------------------------------------------------------------------------

def clean_rent(df: pd.DataFrame, report: list[dict]) -> pd.DataFrame:
    """Drop rows with baseRent outside the configured sanity bounds.

    WHY: catches 0-euro, negative, or absurdly high rents while keeping
    normal expensive flats inside the bound.
    """
    before = len(df)
    mask = df[config.TARGET_COL].between(config.RENT_MIN, config.RENT_MAX)
    df = df.loc[mask].copy()
    _report_rule("baseRent range", before, len(df), report)
    return df


def clean_living_space(df: pd.DataFrame, report: list[dict]) -> pd.DataFrame:
    """Drop rows with livingSpace outside the configured sanity bounds.

    WHY: removes 0 m2 and corrupt 111,111 m2 rows. Must run before
    rent-per-m2 because that rule divides by livingSpace.
    """
    before = len(df)
    mask = df["livingSpace"].between(
        config.LIVING_SPACE_MIN, config.LIVING_SPACE_MAX
    )
    df = df.loc[mask].copy()
    _report_rule("livingSpace range", before, len(df), report)
    return df


def clean_rent_per_m2(df: pd.DataFrame, report: list[dict]) -> pd.DataFrame:
    """Drop rows whose rent per m2 is outside the configured sanity bounds.

    WHY: a row can pass rent and size bounds individually and still be
    absurd (e.g. 10 m2 for 10,000 euro). NOTE: rent_per_m2 is a local
    calculation only; it is never added as a feature because it is derived
    from the target.
    """
    before = len(df)
    rent_per_m2 = df[config.TARGET_COL] / df["livingSpace"]
    mask = rent_per_m2.between(
        config.RENT_PER_M2_MIN, config.RENT_PER_M2_MAX
    )
    df = df.loc[mask].copy()
    _report_rule("rent per m2 range", before, len(df), report)

    # WHY: print the surviving min/max so we can see whether the configured
    # bounds are binding (data hugs the edge) or comfortably non-binding.
    kept_rpm2 = df[config.TARGET_COL] / df["livingSpace"]
    print(
        f"[clean] rent/m2 after filter: min={kept_rpm2.min():.2f}, "
        f"max={kept_rpm2.max():.2f} "
        f"(bounds={config.RENT_PER_M2_MIN}-{config.RENT_PER_M2_MAX})"
    )
    return df


def clean_rooms(df: pd.DataFrame, report: list[dict]) -> pd.DataFrame:
    """Drop rows with missing or implausible noRooms.

    WHY: noRooms is a model feature; 0-room or 20-room values are corrupt or
    not comparable. NOTE: yearConstructed is intentionally NOT cleaned here
    (handled at Stage 2 with NaN + missing indicator).
    """
    before = len(df)
    mask = df["noRooms"].notna() & df["noRooms"].between(
        config.ROOMS_MIN, config.ROOMS_MAX
    )
    df = df.loc[mask].copy()
    _report_rule("noRooms sanity", before, len(df), report)
    return df


# ---------------------------------------------------------------------------
# Near-duplicate removal
# ---------------------------------------------------------------------------

def _snapshot_rank(df: pd.DataFrame) -> pd.Series:
    """Map snapshot date labels to chronological integer ranks.

    WHY: alphabetical order ('May19' < 'Sep18') is not chronological order.
    An unknown snapshot label raises immediately.
    """
    labels = df[config.SNAPSHOT_COL]
    unknown = set(labels.dropna().unique()) - set(config.SNAPSHOT_ORDER)
    if unknown:
        raise ValueError(f"Unknown snapshot labels: {unknown}")
    return labels.map(config.SNAPSHOT_ORDER)


def remove_near_duplicates(df: pd.DataFrame,
                           report: list[dict]) -> pd.DataFrame:
    """Keep only the earliest snapshot copy of each near-duplicate listing.

    WHY: the same listing can appear in multiple snapshots. Duplicates
    inflate counts and can cause train/test leakage across time.
    Dedup requires street AND houseNumber to be present; rows missing an
    address are kept as-is because NaN keys would falsely match unrelated
    flats.
    """
    before = len(df)

    has_address = df["street"].notna() & df["houseNumber"].notna()
    skipped_no_address = int((~has_address).sum())

    # Sort chronologically so keep="first" keeps the earliest snapshot.
    rank = _snapshot_rank(df)
    with_address = df.loc[has_address].assign(_snap_rank=rank)
    with_address = with_address.sort_values(
        "_snap_rank", kind="stable"
    ).drop(columns="_snap_rank")

    deduped = with_address.drop_duplicates(
        subset=config.DEDUP_KEY_COLS, keep="first"
    )

    no_address = df.loc[~has_address]
    df = pd.concat([deduped, no_address], ignore_index=True)

    print(
        f"[clean] near-duplicates: {skipped_no_address} rows without "
        f"street/houseNumber kept as-is (not deduplicated)"
    )
    _report_rule("near-duplicates", before, len(df), report)
    return df


# ---------------------------------------------------------------------------
# Pipeline entry point + report writer
# ---------------------------------------------------------------------------

def run_cleaning() -> tuple[pd.DataFrame, list[dict]]:
    """Run all cleaning rules in order and return (cleaned_df, report).

    WHY: one entry point makes the pipeline reproducible and lets the smoke
    test assert on the result. Order matters: livingSpace must be cleaned
    before rent-per-m2.
    """
    report: list[dict] = []
    df = load_raw()

    df = clean_rent(df, report)
    df = clean_living_space(df, report)
    df = clean_rent_per_m2(df, report)
    df = clean_rooms(df, report)
    df = remove_near_duplicates(df, report)

    df = df.reset_index(drop=True)
    print(f"[clean] final shape={df.shape}")
    return df, report


def save_report(report: list[dict], cleaned: pd.DataFrame) -> None:
    """Save removal report as CSV and a plain-text summary.

    WHY: the report must remain inspectable after the terminal scrollback
    is gone.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_df = pd.DataFrame(report)
    out_csv = config.REPORTS_DIR / "cleaning_report.csv"
    report_df.to_csv(out_csv, index=False)

    out_txt = config.REPORTS_DIR / "cleaning_summary.txt"
    with out_txt.open("w", encoding="utf-8") as f:
        f.write(f"Final shape: {cleaned.shape}\n\n")
        f.write(report_df.to_string(index=False))
        f.write("\n")

    print(f"[save] {out_csv}")
    print(f"[save] {out_txt}")


# ---------------------------------------------------------------------------
# Stage 1 smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cleaned, report = run_cleaning()
    save_report(report, cleaned)

    # 1. No rent outside configured bounds remains.
    assert cleaned[config.TARGET_COL].min() >= config.RENT_MIN
    assert cleaned[config.TARGET_COL].max() <= config.RENT_MAX

    # 2. No livingSpace outside configured bounds remains.
    assert cleaned["livingSpace"].min() >= config.LIVING_SPACE_MIN
    assert cleaned["livingSpace"].max() <= config.LIVING_SPACE_MAX

    # 3. Every snapshot label is a known one from config.SNAPSHOT_ORDER.
    assert set(cleaned[config.SNAPSHOT_COL].dropna().unique()) <= set(
        config.SNAPSHOT_ORDER
    )

    # 4. Report has exactly one entry per rule (5 rules).
    assert len(report) == 5

    print("[test] all Stage 1 assertions passed")