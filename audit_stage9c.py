# audit_stage9c.py
# WHY: read-only completeness & accuracy audit of Stage 9c university/dorm data
# before final UI/demo. Prints per-university coverage and flags missing rent/regio2/portal.

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config


def main():
    unis = pd.read_csv(config.UNIVERSITIES_60_CSV, dtype=str).fillna("")
    off = pd.read_csv(config.OFFICIAL_DORMS_CSV, dtype=str).fillna("") if config.OFFICIAL_DORMS_CSV.exists() else pd.DataFrame()
    osm = pd.read_csv(config.OSM_DORMS_CSV, dtype=str).fillna("") if config.OSM_DORMS_CSV.exists() else pd.DataFrame()
    lookup = json.loads(Path(config.CITY_LOOKUP_JSON).read_text(encoding="utf-8")) if config.CITY_LOOKUP_JSON.exists() else {}

    print(f"=== COUNTS ===")
    print(f"universities_60 rows: {len(unis)} (expected 60)")
    print(f"dorms_official rows:  {len(off)}")
    print(f"osm_dorms rows:       {len(osm)}")
    print(f"city_lookup cities:   {len(lookup)}")

    print("\n=== REGIO2 / CITY MATCH CHECK ===")
    empty_regio2 = unis[unis["regio2"].astype(str).str.strip() == ""]
    print(f"universities with empty regio2: {len(empty_regio2)}")
    if not empty_regio2.empty:
        print(empty_regio2[["university", "city", "state"]].to_string(index=False))

    # specifically verify known tricky mappings
    for pat in ["Giessen", "Gießen", "Freiberg", "Saarbrücken", "Kaiserslautern", "Darmstadt", "München", "Munich"]:
        sub = unis[unis["university"].astype(str).str.contains(pat, case=False, na=False) | unis["city"].astype(str).str.contains(pat, case=False, na=False)]
        if not sub.empty:
            print(f"\n[match check {pat}]")
            print(sub[["university", "city", "regio2", "dorms_found_5km"]].to_string(index=False))

    # check regio2 actually exists in city_lookup
    missing_in_lookup = []
    for _, r in unis.iterrows():
        r2 = str(r.get("regio2", "")).strip()
        if r2 and r2 not in lookup:
            missing_in_lookup.append((r["university"], r["city"], r2))
    print(f"\nuniversities whose regio2 is NOT in city_lookup.json: {len(missing_in_lookup)}")
    for x in missing_in_lookup[:20]:
        print("  ", x)

    print("\n=== FETCH STATUS (dorms_official.csv) ===")
    if not off.empty and "fetch_status" in off.columns:
        print(off["fetch_status"].value_counts(dropna=False).to_string())
    else:
        print("dorms_official.csv missing or no fetch_status column")

    print("\n=== PER-UNIVERSITY COVERAGE ===")
    off_counts = off["university"].value_counts().to_dict() if not off.empty else {}
    osm_counts = osm["university"].value_counts().to_dict() if not osm.empty and "university" in osm.columns else {}
    off_city_counts = {}
    if not off.empty and "city" in off.columns:
        for c, g in off.groupby("city"):
            off_city_counts[str(c).strip().lower()] = len(g)
    osm_city_counts = {}
    if not osm.empty and "city" in osm.columns:
        for c, g in osm.groupby("city"):
            osm_city_counts[str(c).strip().lower()] = len(g)

    parsed_universities = set(off[off["fetch_status"] == "parsed"]["university"]) if (not off.empty and "fetch_status" in off.columns) else set()

    report_rows = []
    for _, r in unis.iterrows():
        uni = str(r["university"])
        city = str(r["city"])
        c_low = city.strip().lower()
        n_off = int(off_counts.get(uni, 0)) or int(off_city_counts.get(c_low, 0))
        n_osm = int(osm_counts.get(uni, 0)) or int(osm_city_counts.get(c_low, 0))
        is_parsed = uni in parsed_universities
        sub_off = off[off["university"] == uni] if not off.empty else pd.DataFrame()
        has_rent = False
        if not sub_off.empty and "rent_eur_min" in sub_off.columns:
            rmin = pd.to_numeric(sub_off["rent_eur_min"], errors="coerce").dropna()
            has_rent = len(rmin) > 0
        has_generic_portal = False
        if not sub_off.empty and "source_url" in sub_off.columns:
            has_generic_portal = sub_off["source_url"].astype(str).str.contains("studentenwerke.de/de/karte").any()

        if is_parsed and has_rent and n_osm > 0:
            tier = "A (parsed names + rent + OSM)"
        elif is_parsed and has_rent:
            tier = "B (parsed names + rent, no OSM)"
        elif is_parsed:
            tier = "C (parsed names, rent missing)"
        elif n_osm > 0:
            tier = "D (OSM only + portal fallback)"
        else:
            tier = "E (portal fallback only - needs manual check)"

        report_rows.append({
            "tier": tier,
            "university": uni,
            "city": city,
            "regio2": r.get("regio2", ""),
            "official_rows": n_off,
            "osm_rows": n_osm,
            "has_rent": has_rent,
            "generic_portal_fallback": has_generic_portal,
        })

    rep = pd.DataFrame(report_rows).sort_values(["tier", "university"])
    out_csv = config.REPORTS_DIR / "stage9c_audit_report.csv"
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out_csv, index=False)
    print(f"\n[save] {out_csv}")
    print("\n=== TIER SUMMARY ===")
    print(rep["tier"].value_counts().to_string())
    print("\n=== UNIVERSITIES IN TIER D/E (need attention) ===")
    bad = rep[rep["tier"].str.startswith(("D", "E"))]
    print(bad[["tier", "university", "city", "regio2", "official_rows", "osm_rows", "generic_portal_fallback"]].to_string(index=False))

    # Check portal exact match from config
    print("\n=== APP PORTAL LOOKUP CHECK ===")
    unmatched_portal = []
    for _, r in unis.iterrows():
        uni = str(r["university"])
        if uni not in config.STUDENTENWERK_PORTALS:
            matched = False
            uni_norm = uni.lower()
            for k in config.STUDENTENWERK_PORTALS:
                if k.lower() in uni_norm or uni_norm in k.lower():
                    matched = True
                    break
            if not matched:
                unmatched_portal.append(uni)
    print(f"universities with no matching portal in STUDENTENWERK_PORTALS: {len(unmatched_portal)}")
    for u in unmatched_portal[:20]:
        print("  -", u)


if __name__ == "__main__":
    main()