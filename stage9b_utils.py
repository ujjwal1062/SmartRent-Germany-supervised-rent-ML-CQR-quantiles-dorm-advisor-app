# stage9b_utils.py
# WHY: pure helpers for Stage 9b/9c: CQR order, market factor, city flags,
# budget status, cheap warning, and description keyword tags (no scraping).

import re
import numpy as np


def safe_cat_name(text: str) -> str:
    return str(text).replace(" ", "_").replace("-", "_").replace("/", "_")


def apply_cqr_and_scale(q10_snap, q50_snap, q90_snap, delta_lo, delta_hi, factor):
    """Apply CQR deltas in snapshot euros FIRST, sort, THEN scale."""
    if np.ndim(q10_snap) == 0:
        lo = float(q10_snap) - float(delta_lo)
        mid = float(q50_snap)
        hi = float(q90_snap) + float(delta_hi)
        lo, mid, hi = sorted([lo, mid, hi])
        return lo * factor, mid * factor, hi * factor

    q10_arr = np.asarray(q10_snap, dtype=float)
    q50_arr = np.asarray(q50_snap, dtype=float)
    q90_arr = np.asarray(q90_snap, dtype=float)
    stacked = np.column_stack([q10_arr - float(delta_lo), q50_arr, q90_arr + float(delta_hi)])
    stacked.sort(axis=1)
    scaled = stacked * float(factor)
    return scaled[:, 0], scaled[:, 1], scaled[:, 2]


def estimate_market_factor(actuals, preds, m, prior):
    """Shrunk median(actual / predicted_q50) and MAD."""
    actuals = np.asarray(actuals, dtype=float)
    preds = np.asarray(preds, dtype=float)
    valid = np.isfinite(actuals) & np.isfinite(preds) & (preds > 0)
    ratios = actuals[valid] / preds[valid]
    if len(ratios) == 0:
        return float(prior), float("nan")
    med = float(np.median(ratios))
    k = len(ratios)
    factor = (k * med + float(m) * float(prior)) / (k + float(m))
    mad = float(np.median(np.abs(ratios - med)))
    return float(factor), mad


def city_size_flag(cleaned_rows: int) -> str:
    if cleaned_rows < 100:
        return "insufficient data"
    if cleaned_rows < 300:
        return "low confidence"
    return "normal"


def studio_sample_flag(studio_rows: int) -> str:
    if studio_rows < 100:
        return "low studio-sample confidence"
    return "normal"


def budget_status(total_eur: float, budget_eur: float) -> str:
    if total_eur <= budget_eur:
        return "within"
    if total_eur <= budget_eur * 1.15:
        return "tight"
    return "over"


def cheap_listing_warning(actual_cold_rent: float, q10_calibrated_snapshot: float, scenario_low: float) -> bool:
    threshold = 0.75 * float(q10_calibrated_snapshot) * float(scenario_low)
    return bool(float(actual_cold_rent) < threshold)


def parse_description_keywords(text: str) -> dict:
    """Rule-based keyword extractor for student housing features.

    WHY: dataset has no separate shared-bath/private-kitchen/bike/supermarket
    columns, and we do not scrape. If a student pastes a listing description,
    we detect common German/English keywords locally.
    """
    if not text or str(text).strip() == "":
        return {}
    low = str(text).lower()

    def has_any(words: list[str]) -> bool:
        return any(w in low for w in words)

    return {
        "is_wg": has_any(["wg-zimmer", "wg zimmer", "wohngemeinschaft", "wg "]),
        "private_bath": has_any(["eigenes bad", "badezimmer", "du \\/ wc", "duschbad", "eigenes wc"]),
        "shared_bath": has_any(["gemeinschaftsbad", "shared bathroom", "bad mitbenutzung", "bad zur mitbenutzung"]),
        "kitchen_in_flat": has_any(["einbauküche", "kochnische", "küche", "kitchenette", "pantry"]),
        "shared_kitchen": has_any(["gemeinschaftsküche", "shared kitchen"]),
        "furnished": has_any(["möbliert", "möblierte", "furnished"]),
        "balcony": has_any(["balkon", "terrasse", "loggia", "balcony"]),
        "bike": has_any(["fahrrad", "fahrradkeller", "bike", "bicycle"]),
        "parking": has_any(["parkplatz", "tiefgarage", "stellplatz", "car park", "parking"]),
        "supermarket_near": has_any(["supermarkt", "edeka", "rewe", "aldi", "lidl", "netto", "penny", "supermarket"]),
        "internet_included": has_any(["wlan", "internet inkl", "internet included", "dsl", "glasfaser", "highspeed"]),
        "utilities_included": has_any(["nebenkosten inkl", "warmmiete", "alles inkl", "pauschal", "utilities included"]),
    }