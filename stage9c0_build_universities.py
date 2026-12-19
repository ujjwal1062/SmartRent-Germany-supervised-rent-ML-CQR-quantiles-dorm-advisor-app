# stage9c0_build_universities.py
# WHY: Stage 9c-0 builds universities.csv from Ujjwal's old dashboard data
# (QS 60 universities + messy master universities CSV) for the 8 target
# universities, maps states to regio1 in cleaned_immo.csv, creates CSV
# templates for dorms/transport/commuter_options, and optional OSM geocoding.

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return " ".join(str(s).replace("\u00a0", " ").strip().lower().split())


def find_raw_file(prefix: str, allowed_suffixes=(".xlsx", ".xls", ".csv")) -> Path:
    """Find a file in OLD_DASHBOARD_RAW_DIR starting with prefix."""
    raw_dir = Path(config.OLD_DASHBOARD_RAW_DIR)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Old dashboard raw dir not found: {raw_dir}")

    candidates = []
    for p in raw_dir.iterdir():
        if not p.is_file():
            continue
        if p.name.lower().startswith(prefix.lower()):
            if p.suffix.lower() in allowed_suffixes:
                candidates.append(p)
    if not candidates:
        listing = "\n".join(f"  - {p.name}" for p in raw_dir.iterdir() if p.is_file())
        raise FileNotFoundError(
            f"No file starting with {prefix!r} in {raw_dir}. Files:\n{listing}"
        )
    # prefer exact xlsx/csv? if multiple same stem (csv & xlsx), pick csv first? both read.
    candidates.sort(key=lambda p: (0 if p.suffix.lower() == ".csv" else 1, len(p.name)))
    return candidates[0]


# ---------------------------------------------------------------------------
# Canonical university names + target matching
# ---------------------------------------------------------------------------

# WHY: QS and master data write university names differently. Map aliases to
# one canonical display name for Ujjwal's 8 targets. Matching is normalized
# lower-case substring/equality; unmatched names are printed.
CANONICAL_TARGETS = [
    {
        "canonical": "Saarland University",
        "city": "Saarbrücken",
        "regio2": "Stadtverband_Saarbrücken_Kreis",
        "patterns": [
            "saarland university", "universität des saarlandes",
            "universitaet des saarlandes", "saarland university (universität des saarlandes)",
        ],
    },
    {
        "canonical": "RPTU Kaiserslautern-Landau",
        "city": "Kaiserslautern",
        "regio2": "Kaiserslautern",
        "patterns": [
            "rptu", "rptu kaiserslautern-landau", "kaiserslautern",
            "university of kaiserslautern", "technische universität kaiserslautern",
        ],
    },
    {
        "canonical": "TU Darmstadt",
        "city": "Darmstadt",
        "regio2": "Darmstadt",
        "patterns": [
            "tu darmstadt", "technical university of darmstadt",
            "technische universität darmstadt", "technische universitaet darmstadt",
        ],
    },
    {
        "canonical": "RWTH Aachen University",
        "city": "Aachen",
        "regio2": "Aachen",
        "patterns": ["rwth", "rwth aachen", "rwth aachen university"],
    },
    {
        "canonical": "TU Berlin",
        "city": "Berlin",
        "regio2": "Berlin",
        "patterns": ["tu berlin", "technical university of berlin", "technische universität berlin"],
    },
    {
        "canonical": "Universität Bremen",
        "city": "Bremen",
        "regio2": "Bremen",
        "patterns": ["universität bremen", "university of bremen", "universitaet bremen"],
    },
    {
        "canonical": "TUHH Hamburg",
        "city": "Hamburg",
        "regio2": "Hamburg",
        "patterns": [
            "tuhh", "hamburg university of technology", "technische universität hamburg",
            "technical university of hamburg",
        ],
    },
    {
        "canonical": "Ulm University",
        "city": "Ulm",
        "regio2": "Ulm",
        "patterns": ["ulm university", "universität ulm", "university of ulm", "universitaet ulm"],
    },
]


def match_target(university_name: str):
    n = _norm(university_name)
    if not n:
        return None
    for t in CANONICAL_TARGETS:
        for pat in t["patterns"]:
            if _norm(pat) in n or n == _norm(pat):
                return t
    return None


# ---------------------------------------------------------------------------
# State mapping to regio1 from cleaned_immo.csv
# ---------------------------------------------------------------------------

def build_state_to_regio1(cleaned_df: pd.DataFrame) -> dict:
    """Map English/QS state names to actual regio1 values in cleaned data."""
    real_regio1 = sorted(cleaned_df["regio1"].dropna().astype(str).unique().tolist())
    real_norm_to_actual = {_norm(r).replace("_", " "): r for r in real_regio1}

    english_map = {
        "saarland": "Saarland",
        "rhineland-palatinate": "Rheinland_Pfalz",
        "rhineland palatinate": "Rheinland_Pfalz",
        "rheinland-pfalz": "Rheinland_Pfalz",
        "hesse": "Hessen",
        "hessen": "Hessen",
        "north rhine-westphalia": "Nordrhein_Westfalen",
        "north-rhine westphalia": "Nordrhein_Westfalen",
        "north-rhine-westphalia": "Nordrhein_Westfalen",
        "nrw": "Nordrhein_Westfalen",
        "nordrhein-westfalen": "Nordrhein_Westfalen",
        "berlin": "Berlin",
        "hamburg": "Hamburg",
        "bremen": "Bremen",
        "baden-württemberg": "Baden_Württemberg",
        "baden-wuerttemberg": "Baden_Württemberg",
        "baden württemberg": "Baden_Württemberg",
        "bavaria": "Bayern",
        "bayern": "Bayern",
        "lower saxony": "Niedersachsen",
        "niedersachsen": "Niedersachsen",
        "saxony": "Sachsen",
        "sachsen": "Sachsen",
        "saxony-anhalt": "Sachsen_Anhalt",
        "sachsen-anhalt": "Sachsen_Anhalt",
        "schleswig-holstein": "Schleswig_Holstein",
        "brandenburg": "Brandenburg",
        "thuringia": "Thüringen",
        "thüringen": "Thüringen",
        "mecklenburg-western pomerania": "Mecklenburg_Vorpommern",
        "mecklenburg-vorpommern": "Mecklenburg_Vorpommern",
    }

    mapping = {}
    unmatched = set()
    for eng, target in english_map.items():
        # check exact actual first
        if target in real_regio1:
            mapping[eng] = target
        else:
            # try normalized match ignoring underscores
            tn = _norm(target).replace("_", " ")
            if tn in real_norm_to_actual:
                mapping[eng] = real_norm_to_actual[tn]
            else:
                unmatched.add((eng, target))

    print("\n[state-map] actual regio1 values in cleaned data:")
    print("  ", real_regio1)
    if unmatched:
        print("[state-map] WARNING: unmatched English->regio1 mappings:")
        for u in sorted(unmatched):
            print("  ", u)
    else:
        print("[state-map] all English state names mapped to real regio1 values")
    return mapping


# ---------------------------------------------------------------------------
# Reading QS and master files
# ---------------------------------------------------------------------------

def read_qs_file() -> pd.DataFrame:
    path = find_raw_file("Germany_QS_2027_60_Universities_Dataset")
    print(f"[9c0] QS file: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        xls = pd.ExcelFile(path)
        sheet = "60_Universities" if "60_Universities" in xls.sheet_names else xls.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_master_file() -> pd.DataFrame:
    path = find_raw_file("German_Universities_All_Datasets_Master")
    print(f"[9c0] Master file: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    else:
        df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


# ---------------------------------------------------------------------------
# Build universities.csv for 8 targets
# ---------------------------------------------------------------------------

def build_universities(
    cleaned_df: pd.DataFrame,
    qs_df: pd.DataFrame,
    master_df: pd.DataFrame,
    geocode: bool = False,
) -> pd.DataFrame:
    state_map = build_state_to_regio1(cleaned_df)

    # Prepare master minimal view
    m_uni = pick_col(master_df, ["university"])
    m_city = pick_col(master_df, ["city"])
    m_state = pick_col(master_df, ["state"])
    fee_cols = [
        "semester_fee_winter_2026_27_eur", "semester_fee_WS_2026_27_eur",
        "semester_fee_WS_2026_27", "semester_contribution",
        "semester_contribution_Winter_2026_27", "semester_contribution_WS_2026_27",
        "semester_contribution_2026_27_eur", "semester_fee", "semester_fee_ws_2026_27",
    ]
    fee_source_cols = [
        "official_semester_fee_source", "official_fees_url", "official_fee_source",
        "fees_source_url", "fees_source", "official_costs", "official_cost_source",
    ]

    # Build lookup rows from master per canonical target
    master_targets = {t["canonical"]: [] for t in CANONICAL_TARGETS}
    unmatched_master_names = set()
    if m_uni:
        for _, row in master_df.iterrows():
            uname = row.get(m_uni)
            if pd.isna(uname):
                continue
            matched = match_target(str(uname))
            if matched:
                master_targets[matched["canonical"]].append(row)
            else:
                unmatched_master_names.add(str(uname))

    qs_targets = {}
    unmatched_qs_names = set()
    q_uni = pick_col(qs_df, ["University", "university"])
    q_city = pick_col(qs_df, ["City", "city"])
    q_state = pick_col(qs_df, ["State", "state"])
    if q_uni:
        for _, row in qs_df.iterrows():
            uname = row.get(q_uni)
            if pd.isna(uname):
                continue
            matched = match_target(str(uname))
            if matched:
                qs_targets[matched["canonical"]] = row
            else:
                unmatched_qs_names.add(str(uname))

    out_rows = []
    for t in CANONICAL_TARGETS:
        canonical = t["canonical"]
        qs_row = qs_targets.get(canonical)
        m_rows = master_targets.get(canonical, [])

        city = t["city"]
        state_eng = ""
        if qs_row is not None:
            if q_city and pd.notna(qs_row.get(q_city)):
                city = str(qs_row.get(q_city)).strip() or city
            if q_state and pd.notna(qs_row.get(q_state)):
                state_eng = str(qs_row.get(q_state)).strip()
        if not state_eng and m_rows:
            if m_state:
                for r in m_rows:
                    v = r.get(m_state)
                    if pd.notna(v) and str(v).strip():
                        state_eng = str(v).strip()
                        break
        if not state_eng and m_rows and m_city:
            for r in m_rows:
                v = r.get(m_city)
                if pd.notna(v) and str(v).strip():
                    city = str(v).strip() or city
                    break

        regio1 = state_map.get(state_eng.lower(), "")
        if not regio1:
            regio1 = state_map.get(_norm(state_eng), "")

        # semester fee text/url from master if present
        fee_text = ""
        fee_url = ""
        for r in m_rows:
            for fc in fee_cols:
                col = pick_col(master_df, [fc])
                if col:
                    v = r.get(col)
                    if pd.notna(v) and str(v).strip():
                        fee_text = str(v).strip()
                        break
            for sc in fee_source_cols:
                col = pick_col(master_df, [sc])
                if col:
                    v = r.get(col)
                    if pd.notna(v) and str(v).strip():
                        fee_url = str(v).strip()
                        break
            if fee_text or fee_url:
                break

        out_rows.append({
            "university": canonical,
            "city": city,
            "state": state_eng,
            "regio1": regio1,
            "regio2": t["regio2"],
            "studierendenwerk": "",
            "official_portal_url": "",
            "address": "",
            "lat": "",
            "lon": "",
            "semester_fee_text": fee_text,
            "semester_fee_source_url": fee_url,
            "semester_fee_note": "check official page: may or may not include a semester ticket",
        })

    uni_df = pd.DataFrame(out_rows)

    if geocode:
        _geocode_missing(uni_df)

    out_csv = config.UNIVERSITIES_CSV
    _ensure_dir(out_csv.parent)
    uni_df.to_csv(out_csv, index=False)
    print(f"\n[9c0] wrote {out_csv} rows={len(uni_df)}")

    # report empty cells per column
    print("\n[9c0] empty cells per column in universities.csv:")
    for col in uni_df.columns:
        empty = int((uni_df[col].isna() | (uni_df[col].astype(str).str.strip() == "")).sum())
        print(f"  {col:<26} {empty}")

    if unmatched_qs_names:
        print(f"\n[9c0] QS names not matched to 8 targets ({len(unmatched_qs_names)}):")
        for name in sorted(unmatched_qs_names)[:15]:
            print("  -", name)
    if unmatched_master_names:
        print(f"\n[9c0] Master names not matched to 8 targets ({len(unmatched_master_names)}):")
        for name in sorted(unmatched_master_names)[:15]:
            print("  -", name)

    return uni_df


# ---------------------------------------------------------------------------
# Optional geocoding (Nominatim, 1 req/sec, cached)
# ---------------------------------------------------------------------------

def _geocode_missing(uni_df: pd.DataFrame) -> None:
    cache_path = config.GEOCODE_CACHE_JSON
    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    print("\n[geocode] using OpenStreetMap Nominatim (attribution: (c) OpenStreetMap contributors)")
    last_call = 0.0
    for idx, row in uni_df.iterrows():
        lat = row.get("lat")
        lon = row.get("lon")
        if str(lat).strip() != "" and str(lon).strip() != "":
            continue
        query_parts = [str(row.get("university", "")), str(row.get("city", "")), "Germany"]
        q = ", ".join(p for p in query_parts if p.strip())
        if q in cache:
            res = cache[q]
        else:
            now = time.time()
            wait = max(0.0, 1.0 - (now - last_call))
            if wait > 0:
                time.sleep(wait)
            url = "https://nominatim.openstreetmap.org/search"
            params = {"q": q, "format": "json", "limit": 1}
            headers = {"User-Agent": config.USER_AGENT}
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=config.REQUEST_TIMEOUT)
                last_call = time.time()
                res = resp.json() if resp.status_code == 200 and resp.text.strip() else []
            except Exception as exc:
                print(f"[geocode] failed for {q}: {exc}")
                res = []
            cache[q] = res
        if res:
            uni_df.at[idx, "lat"] = res[0].get("lat", "")
            uni_df.at[idx, "lon"] = res[0].get("lon", "")

    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"[geocode] cached results in {cache_path}")
    print("[geocode] attribution: Geocoding: (c) OpenStreetMap contributors")


# ---------------------------------------------------------------------------
# CSV templates for Stage 9c
# ---------------------------------------------------------------------------

def ensure_stage9c_templates() -> None:
    _ensure_dir(config.EXTERNAL_DIR)

    templates = {
        config.DORMS_CSV: {
            "columns": [
                "university", "dorm_name", "room_type", "rent_eur_min", "rent_eur_max",
                "furnished", "includes_utilities", "includes_internet",
                "bike_storage", "parking", "wait_time_months",
                "application_opens", "apply_url", "source_url", "date_accessed",
            ],
            "placeholder": {
                "university": "EXAMPLE_REPLACE_ME",
                "dorm_name": "EXAMPLE",
                "room_type": "single_room_shared_flat",
                "rent_eur_min": "",
                "rent_eur_max": "",
                "furnished": "unknown",
                "includes_utilities": "unknown",
                "includes_internet": "unknown",
                "bike_storage": "unknown",
                "parking": "unknown",
                "wait_time_months": "unknown",
                "application_opens": "",
                "apply_url": "",
                "source_url": "",
                "date_accessed": _now_iso(),
            },
        },
        config.TRANSPORT_CSV: {
            "columns": [
                "university", "ticket_name", "price_eur_per_semester",
                "included_in_semester_fee", "coverage_area", "source_url", "date_accessed",
            ],
            "placeholder": {
                "university": "EXAMPLE_REPLACE_ME",
                "ticket_name": "Semesterticket",
                "price_eur_per_semester": "",
                "included_in_semester_fee": "unknown",
                "coverage_area": "unknown",
                "source_url": "",
                "date_accessed": _now_iso(),
            },
        },
        config.COMMUTER_OPTIONS_CSV: {
            "columns": [
                "university", "place", "regio2", "regio3",
                "travel_minutes", "ticket_covers", "source_url", "date_accessed",
            ],
            "placeholder": {
                "university": "EXAMPLE_REPLACE_ME",
                "place": "EXAMPLE",
                "regio2": "",
                "regio3": "",
                "travel_minutes": "",
                "ticket_covers": "unknown",
                "source_url": "",
                "date_accessed": _now_iso(),
            },
        },
    }

    for path, spec in templates.items():
        if path.exists():
            print(f"[template] exists, not overwriting: {path}")
            continue
        df = pd.DataFrame([spec["placeholder"]], columns=spec["columns"])
        df.to_csv(path, index=False)
        print(f"[template] created: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(geocode: bool = False) -> None:
    cleaned_path = config.PROJECT_ROOT / "data_processed" / "cleaned_immo.csv"
    if not cleaned_path.exists():
        raise FileNotFoundError(f"Missing {cleaned_path}. Run cleaning.py / features.py first.")
    cleaned_df = pd.read_csv(cleaned_path, low_memory=False)
    print(f"[9c0] loaded cleaned_immo.csv shape={cleaned_df.shape}")

    qs_df = read_qs_file()
    master_df = read_master_file()
    print(f"[9c0] QS shape={qs_df.shape}, master shape={master_df.shape}")

    build_universities(cleaned_df, qs_df, master_df, geocode=geocode)
    ensure_stage9c_templates()
    print("\n[test] Stage 9c-0 finished successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geocode", action="store_true", help="Fill lat/lon using Nominatim (slow, cached).")
    args = parser.parse_args()
    main(geocode=args.geocode)