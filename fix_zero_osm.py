# fix_zero_osm.py
# WHY: Fast one-time Overpass fetch for universities with 0 OSM rows
# Uses 2.5 km city-center radius and 30s timeout; updates universities_60.csv + osm_dorms.csv.

import json
import time
from pathlib import Path

import pandas as pd
import requests

import config

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def fetch(query: str):
    for url in OVERPASS_ENDPOINTS:
        try:
            r = requests.post(url, data={"data": query}, headers={"User-Agent": config.USER_AGENT}, timeout=30)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                return r.json()
        except Exception:
            continue
    return None


def main():
    unis = pd.read_csv(config.UNIVERSITIES_60_CSV, dtype=str).fillna("")
    osm_path = config.OSM_DORMS_CSV
    existing_osm = pd.read_csv(osm_path, dtype=str).fillna("") if osm_path.exists() else pd.DataFrame()
    existing_rows = existing_osm.to_dict("records") if not existing_osm.empty else []

    zero_unis = unis[
        (pd.to_numeric(unis["dorms_found_5km"], errors="coerce").fillna(0) == 0)
        | (pd.to_numeric(unis["supermarkets_nearby"], errors="coerce").fillna(0) == 0)
    ].copy()
    print(f"[zero-osm] universities with 0 OSM or 0 facilities: {len(zero_unis)}")

    seen_cities = set()
    new_dorms = []
    for idx, row in zero_unis.head(15).iterrows():
        city = str(row.get("city", "")).strip()
        key = city.lower()
        if not city or key in seen_cities:
            continue
        seen_cities.add(key)
        try:
            lat = float(row.get("lat", "")) if str(row.get("lat", "")).strip() not in ("", "nan") else None
            lon = float(row.get("lon", "")) if str(row.get("lon", "")).strip() not in ("", "nan") else None
        except Exception:
            lat, lon = None, None
        if lat is None or lon is None:
            continue
        print(f"[overpass] {city} ({lat:.3f},{lon:.3f})...", flush=True)
        query = f"""
        [out:json][timeout:25];
        (
          nwr["amenity"="student_accommodation"](around:3000,{lat},{lon});
          nwr["building"="dormitory"](around:3000,{lat},{lon});
          nwr["shop"="supermarket"](around:1500,{lat},{lon});
          nwr["amenity"="bicycle_parking"](around:1500,{lat},{lon});
        );
        out center tags;
        """
        data = fetch(query)
        if not data:
            print(f"[warn] timeout for {city}; skipped")
            continue
        supermarkets = bike = dorms = 0
        for el in data.get("elements", []):
            tags = el.get("tags", {})
            if tags.get("shop") == "supermarket":
                supermarkets += 1
            elif tags.get("amenity") == "bicycle_parking":
                bike += 1
            elif tags.get("amenity") == "student_accommodation" or tags.get("building") == "dormitory":
                dorms += 1
                dlat = el.get("lat") or (el.get("center", {}).get("lat") if "center" in el else None)
                dlon = el.get("lon") or (el.get("center", {}).get("lon") if "center" in el else None)
                if dlat and dlon:
                    new_dorms.append({
                        "university": str(row.get("university", "")),
                        "city": city,
                        "dorm_name": tags.get("name") or "OSM Student Dormitory",
                        "dorm_type": "student_dorm",
                        "lat": dlat,
                        "lon": dlon,
                        "distance_km": "",
                        "walking_min_est": "",
                        "operator": tags.get("operator", ""),
                        "source_url": f"https://www.openstreetmap.org/?mlat={dlat}&mlon={dlon}#map=17/{dlat}/{dlon}",
                        "date_accessed": "2026-12-19",
                    })
        for j in zero_unis[zero_unis["city"].str.lower() == key].index:
            unis.at[j, "supermarkets_nearby"] = str(max(int(str(unis.at[j, "supermarkets_nearby"] or 0)), supermarkets))
            unis.at[j, "bike_parking_nearby"] = str(max(int(str(unis.at[j, "bike_parking_nearby"] or 0)), bike))
            unis.at[j, "dorms_found_5km"] = str(max(int(str(unis.at[j, "dorms_found_5km"] or 0)), dorms))
        time.sleep(1.2)

    unis.to_csv(config.UNIVERSITIES_60_CSV, index=False, encoding="utf-8")
    if new_dorms:
        pd.concat([existing_osm, pd.DataFrame(new_dorms)], ignore_index=True).drop_duplicates(
            subset=["university", "dorm_name", "lat", "lon"]
        ).to_csv(config.OSM_DORMS_CSV, index=False, encoding="utf-8")
    print(f"[save] universities_60.csv + osm_dorms.csv updated (new OSM dorms: {len(new_dorms)})")


if __name__ == "__main__":
    main()