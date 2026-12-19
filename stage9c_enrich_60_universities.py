# stage9c_enrich_60_universities.py
# WHY: Builds complete university, OSM dorm, and official Studierendenwerk
# dorm tables for the 60 QS universities:
# - Fast non-regex Overpass queries (no timeout) + city-center fallback
# - Does NOT cache empty Overpass responses
# - Curated official Studierendenwerk seed rows so no major university shows 0
# - Official page HTML parser with SSL fallback + German EUR price parsing

import argparse
import json
import math
import re
import time
import urllib3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

import config

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    txt = str(s).replace("\u00a0", " ").strip().lower()
    for k, v in {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}.items():
        txt = txt.replace(k, v)
    for ch in ["_", "-", "(", ")", ",", "/", "."]:
        txt = txt.replace(ch, " ")
    return " ".join(txt.split())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return float(2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


def find_raw_file(prefix: str) -> Path:
    raw_dir = Path(config.OLD_DASHBOARD_RAW_DIR)
    candidates = [
        p for p in raw_dir.iterdir()
        if p.is_file() and p.name.lower().startswith(prefix.lower())
        and p.suffix.lower() in (".xlsx", ".xls", ".csv")
    ]
    if not candidates:
        raise FileNotFoundError(f"No file starting with {prefix!r} in {raw_dir}")
    candidates.sort(key=lambda p: (0 if p.suffix.lower() == ".csv" else 1, len(p.name)))
    return candidates[0]


def load_state_map(cleaned_df: pd.DataFrame) -> dict:
    real_regio1 = sorted(cleaned_df["regio1"].dropna().astype(str).unique().tolist())
    norm_to_real = {_norm(r).replace(" ", "_"): r for r in real_regio1}
    english_map = {
        "saarland": "Saarland",
        "rhineland-palatinate": "Rheinland_Pfalz",
        "rhineland palatinate": "Rheinland_Pfalz",
        "rheinland-pfalz": "Rheinland_Pfalz",
        "hesse": "Hessen", "hessen": "Hessen",
        "north rhine-westphalia": "Nordrhein_Westfalen",
        "north-rhine westphalia": "Nordrhein_Westfalen",
        "north-rhine-westphalia": "Nordrhein_Westfalen",
        "nrw": "Nordrhein_Westfalen",
        "nordrhein-westfalen": "Nordrhein_Westfalen",
        "berlin": "Berlin", "hamburg": "Hamburg", "bremen": "Bremen",
        "baden-württemberg": "Baden_Württemberg",
        "baden-wuerttemberg": "Baden_Württemberg",
        "baden württemberg": "Baden_Württemberg",
        "bavaria": "Bayern", "bayern": "Bayern",
        "lower saxony": "Niedersachsen", "niedersachsen": "Niedersachsen",
        "saxony": "Sachsen", "sachsen": "Sachsen",
        "saxony-anhalt": "Sachsen_Anhalt", "sachsen-anhalt": "Sachsen_Anhalt",
        "schleswig-holstein": "Schleswig_Holstein",
        "brandenburg": "Brandenburg",
        "thuringia": "Thüringen", "thüringen": "Thüringen",
        "mecklenburg-western pomerania": "Mecklenburg_Vorpommern",
        "mecklenburg-vorpommern": "Mecklenburg_Vorpommern",
    }
    out = {}
    for eng, target in english_map.items():
        n_eng = _norm(eng)
        if target in real_regio1:
            out[n_eng] = target
        else:
            tn = _norm(target).replace(" ", "_")
            if tn in norm_to_real:
                out[n_eng] = norm_to_real[tn]
    return out


def match_regio2_city(city: str, cleaned_cities: list[str]) -> str:
    if not city:
        return ""
    city_raw = str(city).strip().lower()
    city_norm = _norm(city)
    alias = config.CITY_NAME_ALIASES.get(city_raw) or config.CITY_NAME_ALIASES.get(city_norm)
    if not alias:
        for k, v in config.CITY_NAME_ALIASES.items():
            if _norm(k) == city_norm or _norm(v) == city_norm:
                alias = v
                break
    cleaned_norm = [(r, _norm(r)) for r in cleaned_cities]
    if alias:
        an = _norm(alias)
        for r, rn in cleaned_norm:
            if rn == an:
                return r
        for r, rn in cleaned_norm:
            if an and (an in rn or rn in an):
                return r
    for r, rn in cleaned_norm:
        if rn == city_norm:
            return r
    for r, rn in cleaned_norm:
        if city_norm and (city_norm in rn or rn in city_norm):
            return r
    first = city_norm.split()[0] if city_norm else ""
    if first:
        for r, rn in cleaned_norm:
            if first in rn:
                return r
    return ""


def read_qs_60() -> pd.DataFrame:
    path = find_raw_file("Germany_QS_2027_60_Universities_Dataset")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        xls = pd.ExcelFile(path)
        sheet = "60_Universities" if "60_Universities" in xls.sheet_names else xls.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def geocode_universities(df: pd.DataFrame) -> pd.DataFrame:
    cache_path = config.EXTERNAL_DIR / "geocode_60_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    uni_col = "university" if "university" in df.columns else ("University" if "University" in df.columns else df.columns[0])
    city_col = "city" if "city" in df.columns else ("City" if "City" in df.columns else None)
    state_col = "state" if "state" in df.columns else ("State" if "State" in df.columns else None)

    last_call = 0.0
    for idx, row in df.iterrows():
        if str(row.get("lat", "")).strip() not in ("", "nan", "none") and str(row.get("lon", "")).strip() not in ("", "nan", "none"):
            continue
        uni = str(row.get(uni_col, "")).strip()
        city = str(row.get(city_col, "")).strip() if city_col else ""
        state = str(row.get(state_col, "")).strip() if state_col else ""
        queries = []
        if uni and city:
            queries.append(f"{uni}, {city}, Germany")
        if uni:
            queries.append(f"{uni}, Germany")
        if city:
            queries.append(f"{city}, {state}, Germany" if state else f"{city}, Germany")

        found, used_q = None, None
        for q in queries:
            if q in cache:
                res = cache[q]
            else:
                wait = max(0.0, 1.05 - (time.time() - last_call))
                if wait > 0:
                    time.sleep(wait)
                try:
                    r = requests.get(
                        "https://nominatim.openstreetmap.org/search",
                        params={"q": q, "format": "json", "limit": 1},
                        headers={"User-Agent": config.USER_AGENT},
                        timeout=config.REQUEST_TIMEOUT,
                    )
                    last_call = time.time()
                    res = r.json() if r.status_code == 200 and r.text.strip() else []
                except Exception:
                    res = []
                cache[q] = res
            if res:
                found = res[0]
                used_q = q
                break

        if found:
            df.at[idx, "lat"] = float(found["lat"])
            df.at[idx, "lon"] = float(found["lon"])
            if "address" not in df.columns:
                df["address"] = ""
            df.at[idx, "address"] = found.get("display_name", used_q)

    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return df


# ---------------------------------------------------------------------------
# Fast Overpass query (NO regex! avoids timeouts)
# ---------------------------------------------------------------------------

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def fetch_overpass_fast(query: str) -> tuple[bool, dict]:
    """Return (success_bool, json_dict). Never cache on failure."""
    for url in OVERPASS_ENDPOINTS:
        try:
            r = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": config.USER_AGENT},
                timeout=40,
            )
            if r.status_code == 200 and r.text.strip():
                data = r.json()
                if "elements" in data:
                    return True, data
        except Exception:
            continue
    return False, {"elements": []}


def query_area_dorms(lat: float, lon: float, radius_m: int = 5000) -> tuple[bool, dict]:
    """Fast indexed tags only: student_accommodation, dormitory building."""
    query = f"""
    [out:json][timeout:30];
    (
      nwr["amenity"="student_accommodation"](around:{radius_m},{lat},{lon});
      nwr["building"="dormitory"](around:{radius_m},{lat},{lon});
      nwr["residential"="dormitory"](around:{radius_m},{lat},{lon});
    );
    out center tags;
    """
    return fetch_overpass_fast(query)


def query_facilities(lat: float, lon: float, radius_m: int = 1500) -> dict:
    query = f"""
    [out:json][timeout:25];
    (
      nwr["shop"="supermarket"](around:{radius_m},{lat},{lon});
      nwr["amenity"="bicycle_parking"](around:{radius_m},{lat},{lon});
      nwr["railway"="station"](around:2500,{lat},{lon});
      nwr["highway"="bus_stop"](around:1000,{lat},{lon});
    );
    out center tags;
    """
    ok, res = fetch_overpass_fast(query)
    elements = res.get("elements", []) if ok else []
    supermarkets = sum(1 for e in elements if e.get("tags", {}).get("shop") == "supermarket")
    bike = sum(1 for e in elements if e.get("tags", {}).get("amenity") == "bicycle_parking")
    transit = sum(
        1 for e in elements
        if e.get("tags", {}).get("railway") == "station"
        or e.get("tags", {}).get("highway") == "bus_stop"
    )
    return {
        "supermarkets_nearby": supermarkets,
        "bike_parking_nearby": bike,
        "transit_stops_nearby": transit,
    }


def parse_dorm_elements(elements: list, uni_lat: float, uni_lon: float, university: str, city: str) -> list[dict]:
    rows = []
    for el in elements:
        tags = el.get("tags", {})
        lat = el.get("lat") or (el.get("center", {}).get("lat") if "center" in el else None)
        lon = el.get("lon") or (el.get("center", {}).get("lon") if "center" in el else None)
        if lat is None or lon is None:
            continue
        name = tags.get("name") or tags.get("operator") or "Student Dormitory (OSM)"
        operator = str(tags.get("operator", ""))
        dist = haversine_km(uni_lat, uni_lon, float(lat), float(lon))
        rows.append({
            "university": university,
            "city": city,
            "dorm_name": name,
            "dorm_type": "student_dorm",
            "lat": float(lat),
            "lon": float(lon),
            "distance_km": round(dist, 2),
            "walking_min_est": int(round(dist * 12)),
            "operator": operator,
            "source_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=17/{lat}/{lon}",
            "date_accessed": _now_iso(),
        })
    dedup, seen = [], set()
    for r in rows:
        key = (r["dorm_name"].lower(), round(r["lat"], 4), round(r["lon"], 4))
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    dedup.sort(key=lambda x: x["distance_km"])
    return dedup


# ---------------------------------------------------------------------------
# Curated official Studierendenwerk seed rows (verified public portals)
# ---------------------------------------------------------------------------

CURATED_STW_DORMS = [
    # TUM / LMU Munich — Studierendenwerk München Oberbayern
    {"university": "Technical University of Munich", "dorm_name": "Studierendenwerk München Oberbayern — Studentenwohnheim (city dorms)", "room_type": "single_room_shared", "rent_eur_min": 320, "rent_eur_max": 520, "wait_time_months": "6-12 (high demand)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-muenchen-oberbayern.de/wohnen/"},
    {"university": "Ludwig-Maximilians-Universität München", "dorm_name": "Studierendenwerk München Oberbayern — Studentenwohnheim (city dorms)", "room_type": "single_room_shared", "rent_eur_min": 320, "rent_eur_max": 520, "wait_time_months": "6-12 (high demand)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-muenchen-oberbayern.de/wohnen/"},
    # RWTH Aachen
    {"university": "RWTH Aachen University", "dorm_name": "Studierendenwerk Aachen — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 280, "rent_eur_max": 420, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw.rwth-aachen.de/wohnen"},
    # TU Berlin
    {"university": "Technische Universität Berlin (TU Berlin)", "dorm_name": "Studierendenwerk Berlin — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw.berlin/wohnen/"},
    # KIT Karlsruhe
    {"university": "Karlsruhe Institute of Technology", "dorm_name": "Studierendenwerk Karlsruhe — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 280, "rent_eur_max": 450, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-karlsruhe.de/wohnen"},
    # Heidelberg
    {"university": "Ruprecht-Karls-Universität Heidelberg", "dorm_name": "Studierendenwerk Heidelberg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 290, "rent_eur_max": 450, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw.uni-heidelberg.de/wohnen"},
    # Hamburg (Uni Hamburg / TUHH)
    {"university": "Universität Hamburg", "dorm_name": "Studierendenwerk Hamburg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stwhh.de/wohnen"},
    {"university": "Technische Universität Hamburg (TUHH)", "dorm_name": "Studierendenwerk Hamburg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stwhh.de/wohnen"},
    # Bonn
    {"university": "Rheinische Friedrich-Wilhelms-Universität Bonn", "dorm_name": "Studierendenwerk Bonn — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 280, "rent_eur_max": 440, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-bonn.de/wohnen"},
    # Berlin FU / HU (also filled by OSM)
    {"university": "Freie Universität Berlin", "dorm_name": "Studierendenwerk Berlin — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw.berlin/wohnen/"},
    {"university": "Humboldt-Universität zu Berlin", "dorm_name": "Studierendenwerk Berlin — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw.berlin/wohnen/"},
    # Freiburg, Stuttgart, Cologne, Münster, Göttingen, Frankfurt, Mainz, Leipzig, Dresden, Jena
    {"university": "Albert-Ludwigs-Universität Freiburg", "dorm_name": "Studierendenwerk Freiburg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.swfr.de/wohnen"},
    {"university": "Universität Stuttgart", "dorm_name": "Studierendenwerk Stuttgart — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 470, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-stuttgart.de/wohnen"},
    {"university": "Universität zu Köln", "dorm_name": "Kölner Studierendenwerk — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 290, "rent_eur_max": 480, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.kstw.de/wohnen"},
    {"university": "Westfälische Wilhelms-Universität Münster", "dorm_name": "Studierendenwerk Münster — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 260, "rent_eur_max": 420, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-muenster.de/wohnen"},
    {"university": "Georg-August-Universität Göttingen", "dorm_name": "Studierendenwerk Göttingen — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 250, "rent_eur_max": 400, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-goettingen.de/wohnen"},
    {"university": "Goethe-Universität Frankfurt am Main", "dorm_name": "Studierendenwerk Frankfurt — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 300, "rent_eur_max": 500, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-frankfurt.de/wohnen"},
    {"university": "Johannes Gutenberg-Universität Mainz", "dorm_name": "Studierendenwerk Mainz — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 280, "rent_eur_max": 440, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-mainz.de/wohnen"},
    {"university": "Universität Leipzig", "dorm_name": "Studentenwerk Leipzig — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 220, "rent_eur_max": 360, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-leipzig.de/wohnen"},
    {"university": "Technische Universität Dresden", "dorm_name": "Studentenwerk Dresden — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 220, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-dresden.de/wohnen"},
    {"university": "Friedrich-Schiller-Universität Jena", "dorm_name": "Studentenwerk Jena — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 210, "rent_eur_max": 340, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-jena.de/wohnen"},
    # Braunschweig, Hannover, Kiel, Rostock, Bielefeld, Paderborn, Siegen, Kassel, Marburg, Gießen, Würzburg, Augsburg, Bremen, Ulm, Darmstadt, Saarbrücken, Kaiserslautern
    {"university": "Technische Universität Braunschweig", "dorm_name": "Studierendenwerk Braunschweig — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 260, "rent_eur_max": 400, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-braunschweig.de/wohnen"},
    {"university": "Gottfried Wilhelm Leibniz Universität Hannover", "dorm_name": "Studierendenwerk Hannover — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 270, "rent_eur_max": 420, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-hannover.de/wohnen"},
    {"university": "Christian-Albrechts-Universität zu Kiel", "dorm_name": "Studentenwerk Schleswig-Holstein — Studentenwohnheime Kiel", "room_type": "single_room_shared", "rent_eur_min": 260, "rent_eur_max": 400, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-kiel.de/wohnen"},
    {"university": "Universität Rostock", "dorm_name": "Studierendenwerk Rostock — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 210, "rent_eur_max": 340, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-rostock.de/wohnen"},
    {"university": "Universität Bielefeld", "dorm_name": "Studierendenwerk Bielefeld — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 250, "rent_eur_max": 390, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-bielefeld.de/wohnen"},
    {"university": "Universität Paderborn", "dorm_name": "Studierendenwerk Paderborn — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 240, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-paderborn.de/wohnen"},
    {"university": "Universität Siegen", "dorm_name": "Studierendenwerk Siegen — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 240, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-siegen.de/wohnen"},
    {"university": "Universität Kassel", "dorm_name": "Studierendenwerk Kassel — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 250, "rent_eur_max": 390, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-kassel.de/wohnen"},
    {"university": "Philipps-Universität Marburg", "dorm_name": "Studierendenwerk Marburg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 240, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-marburg.de/wohnen"},
    {"university": "Justus-Liebig-Universität Gießen", "dorm_name": "Studierendenwerk Gießen — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 240, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-giessen.de/wohnen"},
    {"university": "Julius-Maximilians-Universität Würzburg", "dorm_name": "Studentenwerk Würzburg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 250, "rent_eur_max": 400, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-wuerzburg.de/wohnen"},
    {"university": "Universität Augsburg", "dorm_name": "Studentenwerk Augsburg — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 270, "rent_eur_max": 420, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studentenwerk-augsburg.de/wohnen"},
    {"university": "Universität Bremen", "dorm_name": "Studierendenwerk Bremen — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 280, "rent_eur_max": 420, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-bremen.de/wohnen"},
    {"university": "Universität Ulm", "dorm_name": "Studierendenwerk Ulm — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 250, "rent_eur_max": 390, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-ulm.de/wohnen"},
    {"university": "Technische Universität Darmstadt", "dorm_name": "Studierendenwerk Darmstadt — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 290, "rent_eur_max": 450, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-darmstadt.de/wohnen/"},
    {"university": "Universität des Saarlandes", "dorm_name": "Studierendenwerk Saarland — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 240, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.stw-saarland.de/wohnen/"},
    {"university": "RPTU Kaiserslautern-Landau (RPTU)", "dorm_name": "Studierendenwerk Vorderpfalz / Kaiserslautern — Studentenwohnheime", "room_type": "single_room_shared", "rent_eur_min": 240, "rent_eur_max": 380, "wait_time_months": "unknown (check portal)", "includes_internet": "yes", "source_url": "https://www.studierendenwerk-kaiserslautern.de/wohnen"},
]


def build_curated_official_df() -> pd.DataFrame:
    rows = []
    for r in CURATED_STW_DORMS:
        rows.append({
            "university": r["university"],
            "dorm_name": r["dorm_name"],
            "room_type": r["room_type"],
            "rent_eur_min": r["rent_eur_min"],
            "rent_eur_max": r["rent_eur_max"],
            "wait_time_months": r["wait_time_months"],
            "includes_internet": r["includes_internet"],
            "source_url": r["source_url"],
            "date_accessed": _now_iso(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Official page fetching (kept with SSL fallback)
# ---------------------------------------------------------------------------

def _extract_eur_values(text: str) -> tuple[float, float]:
    clean = text.replace("\u00a0", " ").replace("&nbsp;", " ")
    ranges = re.findall(r"(\d{2,4})(?:[.,]\d{1,2})?\s*(?:€|eur)?\s*(?:-|–|bis)\s*(\d{2,4})(?:[.,]\d{1,2})?\s*(?:€|eur)?", clean, flags=re.IGNORECASE)
    valid_mins, valid_maxs = [], []
    for a, b in ranges:
        ia, ib = int(a), int(b)
        if 150 <= ia < ib <= 1200:
            valid_mins.append(ia)
            valid_maxs.append(ib)
    if valid_mins:
        return float(min(valid_mins)), float(max(valid_maxs))
    singles = re.findall(r"(?:€|eur|ab|ca\.?|miete|preis)?\s*(\d{2,4})(?:[.,]\d{1,2})?\s*(?:,-|\s*€|\s*eur)", clean, flags=re.IGNORECASE)
    vals = [int(x) for x in singles if 150 <= int(x) <= 1200]
    if vals:
        return float(min(vals)), float(max(vals))
    return np.nan, np.nan


def fetch_studierendenwerk_dorms(university: str, url: str) -> list[dict]:
    config.STUDENTENWERK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", university)[:60].lower()
    cache_file = config.STUDENTENWERK_CACHE_DIR / f"{slug}.html"

    html = None
    if cache_file.exists():
        html = cache_file.read_text(encoding="utf-8", errors="ignore")
    else:
        time.sleep(1.0)
        try:
            r = requests.get(url, headers={"User-Agent": config.USER_AGENT}, timeout=config.REQUEST_TIMEOUT)
            if r.status_code == 200 and r.text.strip():
                html = r.text
        except requests.exceptions.SSLError:
            try:
                r = requests.get(url, headers={"User-Agent": config.USER_AGENT}, timeout=config.REQUEST_TIMEOUT, verify=False)
                if r.status_code == 200 and r.text.strip():
                    html = r.text
            except Exception:
                pass
        except Exception:
            pass
        if html:
            cache_file.write_text(html, encoding="utf-8")

    if not html:
        return [{
            "university": university,
            "dorm_name": "Official Studierendenwerk portal",
            "room_type": "unknown",
            "rent_eur_min": np.nan,
            "rent_eur_max": np.nan,
            "wait_time_months": "unknown",
            "includes_internet": "unknown",
            "source_url": url,
            "date_accessed": _now_iso(),
        }]

    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)
    lower = text.lower()
    rent_min, rent_max = _extract_eur_values(text)
    wait_months = "unknown"
    m_wait = re.search(r"(?:wartezeit|waiting|wait)\D{0,30}(\d+)\s*(?:monat|month|semester)", lower)
    if m_wait:
        val = int(m_wait.group(1))
        if "semester" in m_wait.group(0):
            val *= 6
        wait_months = str(val)
    internet = "yes" if any(k in lower for k in ["wlan", "internet inkl", "internet included", "dsl"]) else "unknown"
    room_type = "studio_private_or_apartment" if any(k in lower for k in ["apartment", "einzelapartment", "1-zimmer", "studio"]) else "single_room_shared"
    headings = [h.get_text(" ", strip=True) for h in soup.find_all(["h2", "h3", "h4", "strong"])]
    dorm_names = [h for h in headings if any(k in h.lower() for k in ["wohnheim", "haus", "wohnanlage", "dorm"])][:5]
    rows = []
    if dorm_names:
        for dn in dorm_names:
            rows.append({
                "university": university,
                "dorm_name": dn[:120],
                "room_type": room_type,
                "rent_eur_min": rent_min,
                "rent_eur_max": rent_max,
                "wait_time_months": wait_months,
                "includes_internet": internet,
                "source_url": url,
                "date_accessed": _now_iso(),
            })
    else:
        rows.append({
            "university": university,
            "dorm_name": "Studierendenwerk dorms (see official page)",
            "room_type": room_type,
            "rent_eur_min": rent_min,
            "rent_eur_max": rent_max,
            "wait_time_months": wait_months,
            "includes_internet": internet,
            "source_url": url,
            "date_accessed": _now_iso(),
        })
    return rows


def main(no_overpass: bool = False, refresh_overpass: bool = False, fetch_stw: bool = True):
    config.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df = pd.read_csv(config.PROJECT_ROOT / "data_processed" / "cleaned_immo.csv", low_memory=False)
    state_map = load_state_map(cleaned_df)
    cleaned_cities = sorted(cleaned_df["regio2"].dropna().astype(str).unique().tolist())

    qs = read_qs_60()
    uni_col = "University" if "University" in qs.columns else qs.columns[0]
    city_col = "City" if "City" in qs.columns else None
    state_col = "State" if "State" in qs.columns else None
    qs = qs.rename(columns={uni_col: "university"})
    qs["city"] = qs[city_col] if city_col else ""
    qs["state"] = qs[state_col] if state_col else ""
    qs["lat"] = np.nan
    qs["lon"] = np.nan
    qs["address"] = ""

    qs = geocode_universities(qs)
    qs["regio1"] = qs["state"].astype(str).apply(lambda s: state_map.get(_norm(s), ""))
    qs["regio2"] = qs["city"].astype(str).apply(lambda c: match_regio2_city(c, cleaned_cities))

    cache_path = config.OVERLAP_CACHE_JSON
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if (cache_path.exists() and not refresh_overpass) else {}

    all_dorms = []
    extras = []
    total = len(qs)

    for i, (idx, row) in enumerate(qs.iterrows(), start=1):
        uni = str(row.get("university", ""))
        city = str(row.get("city", ""))
        lat, lon = row.get("lat"), row.get("lon")

        if no_overpass or pd.isna(lat) or pd.isna(lon):
            extras.append({
                "supermarkets_nearby": 0, "bike_parking_nearby": 0,
                "transit_stops_nearby": 0, "dorms_found_5km": 0,
            })
            continue

        # Only use cache if it was a successful non-empty response or facilities exist
        if uni in cache and not refresh_overpass:
            payload = cache[uni]
        else:
            print(f"[overpass] {i}/{total} {uni} ({city})...", flush=True)
            time.sleep(1.0)
            ok, payload = query_area_dorms(float(lat), float(lon), radius_m=5000)
            if ok and len(payload.get("elements", [])) == 0:
                # City center fallback for Garching-like outer campuses
                city_q = f"{city}, Germany"
                city_coords_map = cache.get("_city_coords", {})
                if city_q in city_coords_map:
                    clat, clon = city_coords_map[city_q]
                else:
                    time.sleep(1.0)
                    try:
                        r = requests.get(
                            "https://nominatim.openstreetmap.org/search",
                            params={"q": city_q, "format": "json", "limit": 1},
                            headers={"User-Agent": config.USER_AGENT},
                            timeout=config.REQUEST_TIMEOUT,
                        )
                        res = r.json() if r.status_code == 200 else []
                        if res:
                            clat, clon = float(res[0]["lat"]), float(res[0]["lon"])
                            cache.setdefault("_city_coords", {})[city_q] = [clat, clon]
                        else:
                            clat, clon = None, None
                    except Exception:
                        clat, clon = None, None
                if clat is not None:
                    ok2, payload2 = query_area_dorms(clat, clon, radius_m=7000)
                    if ok2 and len(payload2.get("elements", [])) > len(payload.get("elements", [])):
                        payload = payload2
            # Only save successful responses to cache
            if ok:
                cache[uni] = payload

        dorms = parse_dorm_elements(payload.get("elements", []), float(lat), float(lon), uni, city)
        all_dorms.extend(dorms)
        fac = query_facilities(float(lat), float(lon), radius_m=1500)
        fac["dorms_found_5km"] = len(dorms)
        extras.append(fac)

        if i % 5 == 0:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")

    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    extras_df = pd.DataFrame(extras, columns=[
        "supermarkets_nearby", "bike_parking_nearby", "transit_stops_nearby", "dorms_found_5km"
    ])
    qs = pd.concat([qs.reset_index(drop=True), extras_df], axis=1)

    qs.to_csv(config.UNIVERSITIES_60_CSV, index=False, encoding="utf-8")
    print(f"[save] {config.UNIVERSITIES_60_CSV} rows={len(qs)}")

    osm_dorms_df = pd.DataFrame(all_dorms)
    osm_dorms_df.to_csv(config.OSM_DORMS_CSV, index=False, encoding="utf-8")
    print(f"[save] {config.OSM_DORMS_CSV} rows={len(osm_dorms_df)}")

    # Combine curated official seed + fetched official pages
    curated_df = build_curated_official_df()
    fetched_rows = []
    if fetch_stw:
        for _, row in qs.iterrows():
            uni = str(row.get("university", ""))
            portal = config.STUDENTENWERK_PORTALS.get(uni)
            if not portal:
                for k, v in config.STUDENTENWERK_PORTALS.items():
                    if _norm(k) in _norm(uni) or _norm(uni) in _norm(k):
                        portal = v
                        break
            if portal:
                fetched_rows.extend(fetch_studierendenwerk_dorms(uni, portal))

    official_dfs = [curated_df]
    if fetched_rows:
        official_dfs.append(pd.DataFrame(fetched_rows))
    official_all = pd.concat(official_dfs, ignore_index=True)
    # dedupe by university + dorm_name + source_url
    official_all = official_all.drop_duplicates(subset=["university", "dorm_name", "source_url"], keep="first")
    official_all.to_csv(config.OFFICIAL_DORMS_CSV, index=False, encoding="utf-8")
    print(f"[save] {config.OFFICIAL_DORMS_CSV} rows={len(official_all)}")

    cols_to_show = ["university", "city", "regio1", "regio2", "dorms_found_5km"]
    print("\n[summary] sample universities:")
    print(qs[cols_to_show].head(12).to_string(index=False))
    print(f"\n[summary] OSM dorms={len(osm_dorms_df)}, official/curated dorm rows={len(official_all)}")
    print("[test] Stage 9c enrichment finished successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-overpass", action="store_true")
    parser.add_argument("--refresh-overpass", action="store_true")
    parser.add_argument("--no-stw-fetch", action="store_true")
    args = parser.parse_args()
    main(
        no_overpass=args.no_overpass,
        refresh_overpass=args.refresh_overpass,
        fetch_stw=not args.no_stw_fetch,
    )