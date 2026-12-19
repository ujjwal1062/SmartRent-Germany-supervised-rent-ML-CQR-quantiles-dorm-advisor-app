# clean_geocode_dorms.py
# WHY: Fixes:
# - Rejects "Wohnheim-Portal", "Sanierung", "abge...", gallery/nav garbage
# - Extracts real house name from parentheses: "WH Derfflingerstraße (Haus Unger)" -> "Haus Unger"
# - Deduplicates so Haus Unger appears once (preferring row with rent/address)
# - Keeps street-named dorms (e.g. Schwerzstraße, Im Chaussee 1-9)

import argparse
import html as html_lib
import json
import math
import re
import time
import urllib3
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def _norm(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = str(s).replace("\u00a0", " ").strip().lower()
    for a, b in {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}.items():
        t = t.replace(a, b)
    for ch in ["_", "-", "(", ")", ",", "/", ".", ":"]:
        t = t.replace(ch, " ")
    return " ".join(t.split())


REJECT_SUBSTRINGS = [
    "hausordnung", "privathaushalte", "inhaltsseite", "studierendenclubs",
    "nachhaltigkeit", "miete im", "wohnheimleben", "tipps für", "tipps fuer",
    "sauberes zuhause", "wohnen beim", "beratung", "bewerber", "online-bewerbung",
    "wohnheim-bewerber", "wohnheimvermietung", "wohnheim-tausch", "nachmieter",
    "richtlinie", "verlängerung", "verlaengerung", "aufnahme- und", "aufnahme und",
    "wohnanlagen", "weitere infos", "mehr infos", "mehr erfahren", "hier klicken",
    "kontakt", "impressum", "datenschutz", "satzung", "faq", "häufige fragen",
    "haeufige fragen", "öffnungszeiten", "oeffnungszeiten", "beiträge", "beitraege",
    "finanzierung", "spenden", "presse", "pressemitteilung", "stellenangebote",
    "karriere", "jobs", "gremien", "alumni", "aktuelles", "veranstaltungen",
    "mensa", "cafeteria", "über uns", "ueber uns", "dein zuhause", "aör", "©",
    "wie lange", "wann muss", "muss ich", "warten?", "bewerben", "schachfeld",
    "bespielbar", "notruf", "hausmeister", "leben im", "wohnberechtigung",
    "wohnangebote", "wohnungsangebote", "tausch", "bilder", "fotos", "galerie",
    "lageplan", "anfahrt", "impressionen", "rundgang", "mietpreise", "preise",
    "königs wusterhausen", "wohnheim wörterbuch", "wohnheim-wörterbuch",
    "energieausweis", "sanierung", "abgeschlossen", "abge", "baumaßnahme",
    "baustelle", "fertigstellung", "modernisierung",
    "wohnheim-portal", "wohnheim portal", "wohnheim-übersicht", "wohnheimübersicht",
    "portal", "übersicht", "uebersicht",
]

GENERIC_EXACT = {
    "wohnheime", "wohnheim", "wohnheimleben", "wohnen", "wohnanlage",
    "wohnanlagen", "haus wohnanlage", "studentenwohnheim", "haus", "heim",
    "zimmer", "wohnungen", "apartments", "wohnen beim studierendenwerk",
    "wohnheim-bewerberinnen-beratung", "= miete im studentenwohnheim",
    "inhaltsseite nachhaltigkeit in den wohnheimen",
    "inhaltsseite studierendenclubs in den wohnheimen",
    "inhaltsseite unsere studentenwohnheime",
    "bilder zur wohnanlage", "wohnheim-portal", "portal",
}


def is_plausible_dorm(name: str) -> bool:
    low = name.lower().strip()
    if re.search(r"-(haus|heim|wohnheim|wohnanlage|block|turm|hof|villa)\b", low):
        return True
    if re.search(r"(^|[^a-zA-ZÄÖÜäöüß])(haus|heim|wohnheim|wohnanlage|wohnblock|wohnturm|residence|dorm|kolleg|stift|campus|wohnung|apartment)([^a-zA-ZÄÖÜäöüß]|$)", low):
        return True
    if re.search(r"(straße|str\.?|weg|allee|platz|damm|ring|gasse|ufer|chaussee|tal|graben|berg|feld|kamp|steig|pfad)\b", low):
        return True
    if re.match(r"^(im|am|an der|auf der|zum|zur)\s+[a-zA-ZÄÖÜäöüß]", low):
        return True
    return False


def clean_dorm_name_and_address(raw: str) -> tuple[str | None, str]:
    if not raw:
        return None, ""
    s = str(raw).replace("\u00a0", " ").strip()
    s = re.sub(r"\s*(Weitere Infos|Mehr Infos|Infos|Details|mehr erfahren)\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^Details zum Wohnheim\s+", "", s, flags=re.IGNORECASE)

    low = s.lower()
    if "?" in s or "©" in s:
        return None, ""
    if low.strip() in GENERIC_EXACT:
        return None, ""
    for bad in REJECT_SUBSTRINGS:
        if bad in low:
            return None, ""
    if re.search(r"^\d+\s+(wohnanlagen|häuser|wohnheime)", low):
        return None, ""

    # Extract address hint if postcode in string
    address_hint = ""
    m_post = re.search(r"\b(\d{5})\s+([A-Za-zÄÖÜäöüß\-]+)", s)
    if m_post:
        postcode, city_part = m_post.group(1), m_post.group(2)
        before = s[:m_post.start()].strip()
        m_street = re.search(
            r"([A-Za-zÄÖÜäöüß\.\-]+(?:straße|str\.?|weg|allee|platz|damm|ring|gasse|ufer|chaussee)\s*\d+[A-Za-z\-]*(?:\s*(?:und|&)\s*\d+[A-Za-z\-]*)?)\s*$",
            before, flags=re.IGNORECASE
        )
        if m_street:
            street = m_street.group(1).strip()
            address_hint = f"{street}, {postcode} {city_part}"
            s = before[:m_street.start()].strip()
        else:
            address_hint = f"{postcode} {city_part}"
            s = before.strip()

    # If name contains "(Haus X)" or "(Wohnheim X)", extract inner name as clean name
    m_paren = re.search(r"\(([^)]*(?:haus|heim|wohnheim|wohnanlage)[^)]*)\)", s, flags=re.IGNORECASE)
    if m_paren:
        s = m_paren.group(1).strip()

    s = re.sub(r"^(Wohnanlage|Wohnheim|Studentenwohnheim|WH)\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\s+", " ", s).strip(" -–|,.")
    if not s or len(s) < 3 or len(s) > 80 or len(s.split()) > 7:
        return None, address_hint
    if s.lower() in GENERIC_EXACT:
        return None, address_hint
    if not is_plausible_dorm(s):
        return None, address_hint
    return s, address_hint


def find_address_in_cache(university: str, dorm_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", university)[:50].lower()
    cache_dir = config.STUDENTENWERK_CACHE_DIR / slug
    if not cache_dir.exists():
        return ""
    name_low = dorm_name.lower()
    for html_path in list(cache_dir.glob("*.html"))[:6]:
        try:
            raw = html_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        text = html_lib.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"\s+", " ", text)
        low = text.lower()
        idx = low.find(name_low)
        if idx == -1:
            first = name_low.split("-")[0]
            if len(first) >= 6:
                idx = low.find(first)
        if idx == -1:
            continue
        window = text[idx: idx + 90]
        m = re.search(
            r"([A-ZÄÖÜ][a-zäöüß\.\-]+(?:straße|str\.?|weg|allee|platz|damm|ring|gasse|ufer|chaussee)\s+\d+[A-Za-z\-]*)[\s,]+(\d{5})\s+([A-ZÄÖÜ][a-zäöüß\-]+)",
            window, flags=re.IGNORECASE
        )
        if m:
            return f"{m.group(1).strip()}, {m.group(2)} {m.group(3).strip()}"
    return ""


def main(geocode_limit: int = 0):
    if not config.OFFICIAL_DORMS_CSV.exists():
        raise FileNotFoundError(f"Missing {config.OFFICIAL_DORMS_CSV}")
    dorms = pd.read_csv(config.OFFICIAL_DORMS_CSV, dtype=str).fillna("")
    unis = pd.read_csv(config.UNIVERSITIES_60_CSV, dtype=str).fillna("")
    uni_info = {str(r.get("university", "")).strip(): str(r.get("city", "")).strip() for _, r in unis.iterrows()}

    best_by_key = {}
    removed = 0
    for _, r in dorms.iterrows():
        clean_name, addr_hint = clean_dorm_name_and_address(str(r.get("dorm_name", "")))
        if not clean_name:
            removed += 1
            continue
        uni = str(r.get("university", "")).strip()
        city = str(r.get("city", "")).strip() or uni_info.get(uni, "")
        if not addr_hint:
            addr_hint = find_address_in_cache(uni, clean_name)
        key = (uni.lower(), clean_name.lower())
        row = r.to_dict()
        row["dorm_name"] = clean_name
        row["city"] = city
        row["address_hint"] = addr_hint

        def has_rent(d):
            try:
                return np.isfinite(float(d.get("rent_eur_min", ""))) and np.isfinite(float(d.get("rent_eur_max", "")))
            except Exception:
                return False

        existing = best_by_key.get(key)
        if existing is None:
            best_by_key[key] = row
        else:
            # Prefer row with official numeric rent, then with address_hint
            if has_rent(row) and not has_rent(existing):
                best_by_key[key] = row
            elif has_rent(row) == has_rent(existing):
                if not existing.get("address_hint") and addr_hint:
                    best_by_key[key] = row

    out_df = pd.DataFrame(list(best_by_key.values()))
    out_df.to_csv(config.OFFICIAL_DORMS_CSV, index=False, encoding="utf-8")
    print(f"[clean] removed garbage rows: {removed}, kept unique cleaned dorms: {len(out_df)}")

    for label in ["Berlin", "Tübingen", "Augsburg"]:
        sub = out_df[out_df["university"].astype(str).str.contains(label, case=False, na=False)]
        if not sub.empty:
            print(f"\n[check] {label} sample rows:")
            cols = [c for c in ["dorm_name", "address_hint", "rent_eur_min", "rent_eur_max"] if c in sub.columns]
            print(sub[cols].head(12).to_string(index=False))
    print(f"[save] {config.OFFICIAL_DORMS_CSV} rows={len(out_df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geocode", type=int, default=0)
    args = parser.parse_args()
    main(geocode_limit=args.geocode)