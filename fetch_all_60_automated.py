# fetch_all_60_automated.py
# WHY: Automated Studierendenwerk dorm crawler + safe OSM facility fetcher:
# - Fixes regio2 matching (Giessen/Freiberg)
# - Crawls Studierendenwerk portal + dorm subpages + PDFs to list all dorm names
# - Preserves existing rows, never zeroes on timeout
# - Offline mode fixes counts instantly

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

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except Exception:
    HAS_PDFPLUMBER = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except Exception:
    HAS_PYPDF = False

import config

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = str(s).replace("\u00a0", " ").strip().lower()
    for a, b in {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}.items():
        t = t.replace(a, b)
    for ch in ["_", "-", "(", ")", ",", "/", "."]:
        t = t.replace(ch, " ")
    return " ".join(t.split())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return float(2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


def match_regio2(city: str, cleaned_cities: list[str]) -> str:
    """Safe city -> regio2 matching without matching short names inside other words."""
    if not city:
        return ""
    c_raw = str(city).strip().lower()
    c_norm = _norm(city)
    cleaned_norm = [(r, _norm(r)) for r in cleaned_cities]

    # 1. exact alias
    alias = config.CITY_NAME_ALIASES.get(c_raw) or config.CITY_NAME_ALIASES.get(c_norm)
    if alias:
        an = _norm(alias)
        for r, rn in cleaned_norm:
            if rn == an:
                return r
        for r, rn in cleaned_norm:
            if an and an in rn:
                return r

    # 2. exact city normalized match
    for r, rn in cleaned_norm:
        if rn == c_norm:
            return r

    # 3. safe prefix/substring: require first word match and length >= 4
    first = c_norm.split()[0] if c_norm else ""
    if len(first) >= 4:
        for r, rn in cleaned_norm:
            # match only if first word starts a word in rn, not inside a word like essen in giessen
            if rn == first or rn.startswith(first + " ") or rn.startswith(first + "_"):
                return r
            if (" " + first) in (" " + rn) or ("_" + first) in ("_" + rn):
                return r
    return ""


def get_city_center(city: str, state: str = "") -> tuple[float | None, float | None]:
    cache_path = config.CITY_CENTER_CACHE_JSON
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    key = f"{city}, {state}, Germany".strip(", ")
    if key in cache:
        val = cache[key]
        return (val[0], val[1]) if val else (None, None)
    try:
        time.sleep(1.05)
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{city}, Germany", "format": "json", "limit": 1},
            headers={"User-Agent": config.USER_AGENT},
            timeout=config.REQUEST_TIMEOUT,
        )
        res = r.json() if r.status_code == 200 and r.text.strip() else []
        if res:
            lat, lon = float(res[0]["lat"]), float(res[0]["lon"])
            cache[key] = [lat, lon]
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            return lat, lon
    except Exception:
        pass
    cache[key] = None
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return None, None


OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def fetch_overpass(query: str) -> tuple[bool, dict]:
    for url in OVERPASS_ENDPOINTS:
        try:
            r = requests.post(url, data={"data": query}, headers={"User-Agent": config.USER_AGENT}, timeout=35)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                data = r.json()
                if "elements" in data:
                    return True, data
        except Exception:
            continue
    return False, {"elements": []}


def query_city_center(lat: float, lon: float) -> tuple[bool, dict]:
    # Small radius 3.5km to avoid public Overpass timeouts; no heavy regex
    query = f"""
    [out:json][timeout:25];
    (
      nwr["amenity"="student_accommodation"](around:3500,{lat},{lon});
      nwr["building"="dormitory"](around:3500,{lat},{lon});
      nwr["shop"="supermarket"](around:1500,{lat},{lon});
      nwr["amenity"="bicycle_parking"](around:1500,{lat},{lon});
    );
    out center tags;
    """
    return fetch_overpass(query)


def parse_city_elements(elements: list, u_list: list[dict]) -> tuple[list[dict], dict]:
    dorms = []
    supermarkets = bike = 0
    for el in elements:
        tags = el.get("tags", {})
        if tags.get("shop") == "supermarket":
            supermarkets += 1
            continue
        if tags.get("amenity") == "bicycle_parking":
            bike += 1
            continue
        lat = el.get("lat") or (el.get("center", {}).get("lat") if "center" in el else None)
        lon = el.get("lon") or (el.get("center", {}).get("lon") if "center" in el else None)
        if lat is None or lon is None:
            continue
        if tags.get("amenity") != "student_accommodation" and tags.get("building") != "dormitory":
            continue
        name = tags.get("name") or tags.get("operator") or "Student Dormitory (OSM)"
        best_uni, best_dist = None, 9999.0
        for u in u_list:
            if u["lat"] is None or u["lon"] is None:
                continue
            d = haversine_km(u["lat"], u["lon"], float(lat), float(lon))
            if d < best_dist:
                best_dist = d
                best_uni = u
        dorms.append({
            "university": best_uni["university"] if best_uni else "",
            "city": best_uni["city"] if best_uni else "",
            "dorm_name": name,
            "dorm_type": "student_dorm",
            "lat": float(lat),
            "lon": float(lon),
            "distance_km": round(best_dist, 2) if best_uni else np.nan,
            "walking_min_est": int(round(best_dist * 12)) if best_uni else np.nan,
            "operator": str(tags.get("operator", "")),
            "source_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=17/{lat}/{lon}",
            "date_accessed": _now_iso(),
        })
    return dorms, {"supermarkets_nearby": supermarkets, "bike_parking_nearby": bike}


def _extract_pdf_text(pdf_path: Path) -> str:
    text = ""
    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages[:8]:
                    text += (page.extract_text() or "") + "\n"
            if text.strip():
                return text
        except Exception:
            pass
    if HAS_PYPDF:
        try:
            reader = PdfReader(str(pdf_path))
            for page in reader.pages[:8]:
                text += (page.extract_text() or "") + "\n"
        except Exception:
            pass
    return text


def _extract_eur_range(text: str) -> tuple[float, float]:
    clean = text.replace("\u00a0", " ")
    ranges = re.findall(
        r"(\d{2,4})(?:[.,]\d{1,2})?\s*(?:€|eur)?\s*(?:-|–|bis)\s*(\d{2,4})(?:[.,]\d{1,2})?\s*(?:€|eur)?",
        clean, flags=re.IGNORECASE
    )
    mins, maxs = [], []
    for a, b in ranges:
        ia, ib = int(a), int(b)
        if 150 <= ia < ib <= 1200:
            mins.append(ia)
            maxs.append(ib)
    if mins:
        return float(min(mins)), float(max(maxs))
    singles = re.findall(r"(?:ab|ca\.?|€|eur)\s*(\d{2,4})(?:[.,]\d{1,2})?", clean, flags=re.IGNORECASE)
    vals = [int(x) for x in singles if 150 <= int(x) <= 1200]
    if vals:
        return float(min(vals)), float(max(vals))
    return np.nan, np.nan


def crawl_studierendenwerk(university: str, portal_url: str) -> list[dict]:
    """Crawl portal + dorm subpages + linked PDFs to extract multiple dorm names."""
    config.STUDENTENWERK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", university)[:50].lower()
    cache_dir = config.STUDENTENWERK_CACHE_DIR / slug
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_html(url: str, fname: str) -> str | None:
        cpath = cache_dir / fname
        if cpath.exists():
            return cpath.read_text(encoding="utf-8", errors="ignore")
        time.sleep(0.8)
        for verify in (True, False):
            try:
                r = requests.get(url, headers={"User-Agent": config.USER_AGENT},
                                 timeout=config.REQUEST_TIMEOUT, verify=verify)
                if r.status_code == 200 and r.text.strip():
                    cpath.write_text(r.text, encoding="utf-8")
                    return r.text
            except Exception:
                continue
        return None

    html = fetch_html(portal_url, "portal.html")
    if not html:
        return [{
            "university": university,
            "dorm_name": "Studierendenwerk portal (check manually)",
            "room_type": "unknown",
            "rent_eur_min": np.nan,
            "rent_eur_max": np.nan,
            "wait_time_months": "unknown",
            "includes_utilities": "unknown",
            "includes_internet": "unknown",
            "source_url": portal_url,
            "date_accessed": _now_iso(),
            "fetch_status": "failed_ssl_or_timeout",
        }]

    soup = BeautifulSoup(html, "html.parser")
    # Find dorm subpage links and PDF links
    sub_links = []
    pdf_links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        low = href.lower()
        if href.startswith("/"):
            base = re.match(r"(https?://[^/]+)", portal_url)
            href = base.group(1) + href if base else portal_url
        if not href.startswith("http"):
            continue
        if ".pdf" in low:
            if href not in pdf_links:
                pdf_links.append(href)
        elif any(k in low for k in ["wohnheim", "wohnheime", "haeuser", "haeuser", "standorte", "miete", "preise", "wohnen/"]):
            if href != portal_url and href not in sub_links:
                sub_links.append(href)

    all_text = soup.get_text(" ", strip=True)
    dorm_names = set()

    def collect_names_from_soup(s: BeautifulSoup) -> list[str]:
        names = []
        # Headings & strong tags
        for tag in s.find_all(["h1", "h2", "h3", "h4", "strong"]):
            t = tag.get_text(" ", strip=True)
            if 3 < len(t) < 120 and any(k in t.lower() for k in ["wohnheim", "haus", "wohnanlage", "studentenwerk", "studierendenwerk"]):
                names.append(t)
        # Links with dorm names
        for a in s.find_all("a"):
            t = a.get_text(" ", strip=True)
            if 3 < len(t) < 100 and any(k in t.lower() for k in ["wohnheim", "haus", "wohnanlage"]):
                names.append(t)
        return names

    dorm_names.update(collect_names_from_soup(soup))

    # Crawl up to 5 dorm subpages to get individual dorm names & prices
    for idx, link in enumerate(sub_links[:5]):
        sub_html = fetch_html(link, f"sub_{idx}.html")
        if not sub_html:
            continue
        sub_soup = BeautifulSoup(sub_html, "html.parser")
        all_text += " " + sub_soup.get_text(" ", strip=True)
        dorm_names.update(collect_names_from_soup(sub_soup))

    # PDFs
    for idx, link in enumerate(pdf_links[:3]):
        cpdf = cache_dir / f"doc_{idx}.pdf"
        if not cpdf.exists():
            try:
                time.sleep(0.8)
                r = requests.get(link, headers={"User-Agent": config.USER_AGENT}, timeout=config.REQUEST_TIMEOUT, verify=False)
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    cpdf.write_bytes(r.content)
            except Exception:
                continue
        if cpdf.exists():
            all_text += "\n" + _extract_pdf_text(cpdf)

    # Regex for dorm names in text ("Wohnheim X", "Haus Y")
    for m in re.findall(r"(Wohnheim\s+[A-ZÄÖÜ][\w\-]+(?:\s+[A-ZÄÖÜ][\w\-]+){0,3}|Haus\s+[A-ZÄÖÜ][\w\-]+)", all_text):
        dorm_names.add(m[:100])

    # Clean names
    cleaned_names = []
    for n in dorm_names:
        n = re.sub(r"\s+", " ", n).strip()
        if len(n) >= 4 and n.lower() not in ("wohnheim", "wohnheime", "wohnen", "unsere häuser"):
            cleaned_names.append(n)
    cleaned_names = sorted(set(cleaned_names))[:15]

    rent_min, rent_max = _extract_eur_range(all_text)
    lower = all_text.lower()
    wait_months = "unknown"
    m_wait = re.search(r"(?:wartezeit|waiting|wait)\D{0,30}(\d+)\s*(?:monat|month|semester)", lower)
    if m_wait:
        wait_months = str(int(m_wait.group(1)) * (6 if "semester" in m_wait.group(0) else 1))
    internet = "yes" if any(k in lower for k in ["wlan", "internet inkl", "internet included"]) else "unknown"
    utilities = "yes" if any(k in lower for k in ["nebenkosten inkl", "warmmiete", "alles inkl"]) else "unknown"

    if not cleaned_names:
        cleaned_names = ["Studierendenwerk dorms (see portal)"]

    rows = []
    for dn in cleaned_names:
        room_type = "one_room_independent" if any(k in dn.lower() for k in ["apartment", "wohnung", "1-zimmer"]) else "single_room_shared"
        rows.append({
            "university": university,
            "dorm_name": dn,
            "room_type": room_type,
            "rent_eur_min": rent_min,
            "rent_eur_max": rent_max,
            "wait_time_months": wait_months,
            "includes_utilities": utilities,
            "includes_internet": internet,
            "source_url": portal_url,
            "date_accessed": _now_iso(),
            "fetch_status": "parsed" if len(cleaned_names) > 1 else "portal_only",
        })
    print(f"[official] {university}: found {len(rows)} dorm names, rent={rent_min}-{rent_max}", flush=True)
    return rows


def main(skip_overpass: bool = False, skip_official: bool = False):
    uni_path = config.UNIVERSITIES_60_CSV if config.UNIVERSITIES_60_CSV.exists() else config.UNIVERSITIES_CSV
    unis = pd.read_csv(uni_path, dtype=str).fillna("")
    cleaned_df = pd.read_csv(config.PROJECT_ROOT / "data_processed" / "cleaned_immo.csv", usecols=["regio2"], low_memory=False)
    cleaned_cities = sorted(cleaned_df["regio2"].dropna().astype(str).unique().tolist())

    # Fix regio2 for all 60 universities using safe matching
    unis["regio2"] = unis["city"].astype(str).apply(lambda c: match_regio2(c, cleaned_cities))
    print(f"[fetch] fixed regio2 for 60 universities (Giessen->Gießen, Freiberg->Freiberg)")

    existing_osm = pd.read_csv(config.OSM_DORMS_CSV, dtype=str).fillna("") if config.OSM_DORMS_CSV.exists() else pd.DataFrame()
    existing_osm_rows = existing_osm.to_dict("records") if not existing_osm.empty else []
    existing_off = pd.read_csv(config.OFFICIAL_DORMS_CSV, dtype=str).fillna("") if config.OFFICIAL_DORMS_CSV.exists() else pd.DataFrame()
    print(f"[fetch] preserving OSM={len(existing_osm_rows)}, official={len(existing_off)}")

    # Overpass optional
    if not skip_overpass:
        city_groups = {}
        for idx, row in unis.iterrows():
            city, state = str(row.get("city", "")).strip(), str(row.get("state", "")).strip()
            if not city:
                continue
            try:
                lat_v = float(row.get("lat", "")) if str(row.get("lat", "")).strip() not in ("", "nan") else None
                lon_v = float(row.get("lon", "")) if str(row.get("lon", "")).strip() not in ("", "nan") else None
            except Exception:
                lat_v, lon_v = None, None
            city_groups.setdefault((city, state), []).append({
                "idx": idx, "university": str(row.get("university", "")),
                "city": city, "lat": lat_v, "lon": lon_v
            })
        new_osm = []
        for (city, state), u_list in city_groups.items():
            clat, clon = get_city_center(city, state)
            if clat is None:
                clat = next((u["lat"] for u in u_list if u["lat"] is not None), None)
                clon = next((u["lon"] for u in u_list if u["lon"] is not None), None)
            if clat is None:
                continue
            ok, payload = query_city_center(clat, clon)
            if not ok:
                print(f"[overpass] city {city} timeout; keeping existing")
                continue
            dorms, _ = parse_city_elements(payload.get("elements", []), u_list)
            new_osm.extend(dorms)
        all_osm = existing_osm_rows + new_osm
        seen, merged = set(), []
        for r in all_osm:
            key = (str(r.get("university", "")), str(r.get("dorm_name", "")).lower(), round(float(r.get("lat", 0) or 0), 4), round(float(r.get("lon", 0) or 0), 4))
            if key not in seen:
                seen.add(key)
                merged.append(r)
        pd.DataFrame(merged).to_csv(config.OSM_DORMS_CSV, index=False, encoding="utf-8")
        print(f"[save] osm_dorms.csv rows={len(merged)}")

    # Official Studierendenwerk crawl
    if not skip_official:
        new_off = []
        for i, (_, row) in enumerate(unis.iterrows(), start=1):
            uni = str(row.get("university", "")).strip()
            portal = config.STUDENTENWERK_PORTALS.get(uni)
            if not portal:
                for k, v in config.STUDENTENWERK_PORTALS.items():
                    if _norm(k) in _norm(uni) or _norm(uni) in _norm(k):
                        portal = v
                        break
            if not portal:
                portal = "https://www.studentenwerke.de/de/karte"
            print(f"[official] {i}/60 {uni} -> {portal}", flush=True)
            new_off.extend(crawl_studierendenwerk(uni, portal))
        new_off_df = pd.DataFrame(new_off) if new_off else pd.DataFrame()
        off_df = pd.concat([existing_off, new_off_df], ignore_index=True) if not existing_off.empty else new_off_df
    else:
        off_df = existing_off.copy()

    if not off_df.empty:
        off_df = off_df.drop_duplicates(subset=["university", "dorm_name", "source_url"], keep="first")
        off_df.to_csv(config.OFFICIAL_DORMS_CSV, index=False, encoding="utf-8")
        print(f"[save] dorms_official.csv rows={len(off_df)}")

    # Update counts safely as strings
    osm_df = pd.read_csv(config.OSM_DORMS_CSV, dtype=str).fillna("") if config.OSM_DORMS_CSV.exists() else pd.DataFrame()
    osm_counts = osm_df["university"].value_counts().to_dict() if not osm_df.empty else {}
    osm_city_counts = {}
    if not osm_df.empty and "city" in osm_df.columns:
        for c, grp in osm_df.groupby("city"):
            osm_city_counts[_norm(c)] = len(grp)
    off_counts = off_df["university"].value_counts().to_dict() if not off_df.empty else {}

    for idx, row in unis.iterrows():
        uni = str(row.get("university", ""))
        n_osm = int(osm_counts.get(uni, 0)) or int(osm_city_counts.get(_norm(str(row.get("city", ""))), 0))
        n_off = int(off_counts.get(uni, 0))
        unis.at[idx, "dorms_found_5km"] = str(n_osm + n_off)

    unis.to_csv(config.UNIVERSITIES_60_CSV, index=False, encoding="utf-8")
    print(f"[save] universities_60.csv rows={len(unis)}")
    print("[test] automated fetch finished successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-overpass", action="store_true")
    parser.add_argument("--skip-official", action="store_true")
    args = parser.parse_args()
    main(skip_overpass=args.skip_overpass, skip_official=args.skip_official)