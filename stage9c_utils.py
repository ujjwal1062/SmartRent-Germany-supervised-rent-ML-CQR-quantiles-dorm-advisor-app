# stage9c_utils.py
# WHY: Stage 9c loaders (reject placeholder/source-less rows) + saving rule
# and filtering helpers for the university-first app.

import numpy as np
import pandas as pd

import config


def _has_valid_source(df: pd.DataFrame) -> pd.Series:
    if "source_url" not in df.columns:
        return pd.Series(False, index=df.index)
    s = df["source_url"].astype(str).str.strip()
    return s.ne("") & ~s.str.lower().isin(["nan", "none", "example_replace_me"])


def load_universities(path=config.UNIVERSITIES_CSV) -> pd.DataFrame:
    """Load universities.csv, dropping placeholder rows."""
    if not path.exists():
        return pd.DataFrame(columns=[
            "university", "city", "state", "regio1", "regio2",
            "studierendenwerk", "official_portal_url", "address", "lat", "lon",
            "semester_fee_text", "semester_fee_source_url", "semester_fee_note",
        ])
    df = pd.read_csv(path, dtype=str).fillna("")
    mask = df["university"].astype(str).str.strip().str.lower() != "example_replace_me"
    mask &= df["university"].astype(str).str.strip().ne("")
    return df.loc[mask].reset_index(drop=True)


def load_sourced_csv(path, required_cols: list[str]) -> pd.DataFrame:
    """Load dorms/transport/commuter_options, rejecting rows without source_url."""
    if not path.exists():
        return pd.DataFrame(columns=required_cols)
    df = pd.read_csv(path, dtype=str).fillna("")
    for c in required_cols:
        if c not in df.columns:
            df[c] = ""
    # drop placeholder university/city and rows without source_url
    if "university" in df.columns:
        df = df[df["university"].astype(str).str.strip().str.lower() != "example_replace_me"].copy()
    if "city" in df.columns:
        df = df[df["city"].astype(str).str.strip().str.lower() != "example_replace_me"].copy()
    valid = _has_valid_source(df)
    rejected = int((~valid).sum())
    if rejected > 0:
        print(f"[loader] {path.name}: rejected {rejected} row(s) without source_url")
    df = df.loc[valid].copy()
    return df.reset_index(drop=True)


def load_dorms(path=config.DORMS_CSV) -> pd.DataFrame:
    cols = [
        "university", "dorm_name", "room_type", "rent_eur_min", "rent_eur_max",
        "furnished", "includes_utilities", "includes_internet",
        "bike_storage", "parking", "wait_time_months",
        "application_opens", "apply_url", "source_url", "date_accessed",
    ]
    return load_sourced_csv(path, cols)


def load_transport(path=config.TRANSPORT_CSV) -> pd.DataFrame:
    cols = [
        "university", "ticket_name", "price_eur_per_semester",
        "included_in_semester_fee", "coverage_area", "source_url", "date_accessed",
    ]
    return load_sourced_csv(path, cols)


def load_commuter_options(path=config.COMMUTER_OPTIONS_CSV) -> pd.DataFrame:
    cols = [
        "university", "place", "regio2", "regio3",
        "travel_minutes", "ticket_covers", "source_url", "date_accessed",
    ]
    return load_sourced_csv(path, cols)


def wait_time_warning(wait_value) -> bool:
    """True if wait_time_months is unknown or >= 6."""
    if wait_value is None:
        return True
    s = str(wait_value).strip().lower()
    if s in ("", "nan", "none", "unknown"):
        return True
    try:
        return float(s) >= 6.0
    except Exception:
        return True


def estimate_saving_rule(
    campus_q10: float,
    campus_q50: float,
    campus_q90: float,
    outer_q10: float,
    outer_q50: float,
    outer_q90: float,
    campus_transport_monthly: float,
    outer_transport_monthly: float,
) -> dict:
    """Say 'estimated saving' only if calibrated ranges overlap < 50%.

    WHY: Claude's Stage 9c rule. Overlap ratio = overlap_len / min(width1, width2).
    If overlap < 0.5 and outer q50 + transport < campus q50 + transport:
    return estimated saving. Otherwise ranges overlap, saving unclear.
    """
    lo = max(float(campus_q10), float(outer_q10))
    hi = min(float(campus_q90), float(outer_q90))
    overlap = max(0.0, hi - lo)

    w1 = max(0.0, float(campus_q90) - float(campus_q10))
    w2 = max(0.0, float(outer_q90) - float(outer_q10))
    min_w = min(w1, w2)
    overlap_ratio = (overlap / min_w) if min_w > 0 else 1.0

    campus_total = float(campus_q50) + (float(campus_transport_monthly) if np.isfinite(campus_transport_monthly) else 0.0)
    outer_total = float(outer_q50) + (float(outer_transport_monthly) if np.isfinite(outer_transport_monthly) else 0.0)
    diff = campus_total - outer_total

    if overlap_ratio < 0.5 and diff > 0:
        return {
            "status": "estimated_saving",
            "estimated_saving_eur": round(diff, 0),
            "overlap_ratio": round(overlap_ratio, 3),
            "text": f"estimated saving ~{diff:,.0f} EUR/month",
        }
    return {
        "status": "unclear",
        "estimated_saving_eur": None,
        "overlap_ratio": round(overlap_ratio, 3),
        "text": "ranges overlap, saving unclear",
    }