# collect_external.py
# WHY: collect the two external inputs the project needs (Eurostat rent/CPI
# index and WG-Gesucht public student-rent figures) without scraping listing
# pages. Only the Eurostat API and the two WG-Gesucht press URLs are touched.

import argparse
import json
import re
import time
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

import config


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: Path) -> None:
    """Create a directory if missing. WHY: every save target uses this so a
    missing folder never causes a confusing FileNotFoundError."""
    path.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO string. WHY: every saved
    table records when it was accessed."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sleep_between_requests() -> None:
    """Sleep for the configured delay. WHY: WG-Gesucht is a third-party site;
    one request per page with a delay is the polite minimum."""
    time.sleep(config.REQUEST_DELAY_SECONDS)


# ---------------------------------------------------------------------------
# Eurostat (official JSON-stat API)
# ---------------------------------------------------------------------------

def eurostat_url(coicop_code: str) -> str:
    """Build the exact Eurostat API URL for one filtered series.

    WHY: printing the URL makes the data provenance auditable in the README.
    The filter is deliberately narrow (one country, one COICOP code, monthly,
    one unit) so the response is a single time series.
    """
    base = (
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
        f"{config.EUROSTAT_DATASET}"
    )
    params = {
        "format": "JSON",
        "lang": "EN",
        "freq": config.EUROSTAT_FREQ_MONTHLY,
        "unit": config.EUROSTAT_UNIT_INDEX_2015,
        "geo": config.EUROSTAT_GEO_DE,
        config.EUROSTAT_COICOP_DIM: coicop_code,
    }
    # requests would encode this; we build the string by hand only so the
    # printed URL is the exact one called.
    query = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{base}?{query}"


def _fetch_json(url: str, cache_path: Path, refresh: bool) -> dict | None:
    """Return parsed JSON from cache or network; None on any failure.

    WHY: without --refresh a cached raw JSON file is reused, so a re-run never
    re-downloads a file that already exists. All network and parsing errors
    are caught here so one failed source does not crash the whole script.
    """
    if cache_path.exists() and not refresh:
        print(f"[eurostat] cache hit: {cache_path}")
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"[eurostat] cached JSON is malformed: {exc}")
            return None

    print(f"[eurostat] GET {url}")
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": config.USER_AGENT},
            timeout=config.REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"[eurostat] request failed: {exc}")
        return None

    if resp.status_code != 200:
        print(f"[eurostat] non-200 status: {resp.status_code}")
        return None
    if not resp.text.strip():
        print("[eurostat] empty response")
        return None

    try:
        payload = resp.json()
    except json.JSONDecodeError as exc:
        print(f"[eurostat] malformed JSON: {exc}")
        return None

    _ensure_dir(cache_path.parent)
    cache_path.write_text(resp.text, encoding="utf-8")
    return payload


def _jsonstat_to_dataframe(payload: dict) -> pd.DataFrame:
    """Flatten a JSON-stat 2.0 dataset into one row per observation.

    WHY: the response is a multidimensional cube; flattening it to columns
    (dimension names + value) makes the tidy CSV trivial to build. The flat
    index uses the last dimension as the fastest-varying one, so strides are
    computed from the end.
    """
    ids = payload["id"]
    sizes = payload["size"]
    dims = payload["dimension"]
    values = payload["value"]

    categories = []
    for dim_id in ids:
        index_map = dims[dim_id]["category"]["index"]
        # sort codes by their JSON-stat position to get the correct order
        categories.append(sorted(index_map, key=index_map.get))

    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    rows = []
    for flat_str, val in values.items():
        flat = int(flat_str)
        row = {}
        remainder = flat
        for i, dim_id in enumerate(ids):
            position = remainder // strides[i]
            remainder = remainder % strides[i]
            row[dim_id] = categories[i][position]
        row["value"] = val
        rows.append(row)
    return pd.DataFrame(rows)


def _normalise_month(label: str) -> str:
    """Convert a Eurostat time label to YYYY-MM.

    WHY: different Eurostat releases use "2015-01" or "2015M01"; the project
    wants one consistent month format.
    """
    label = str(label).strip()
    match = re.match(r"^(\d{4})[-M](\d{2})$", label)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    if re.match(r"^\d{4}-\d{2}$", label):
        return label
    raise ValueError(f"Cannot normalise month label: {label!r}")


def collect_eurostat_series(name: str, coicop_code: str,
                            out_csv: Path, refresh: bool) -> pd.DataFrame | None:
    """Download, flatten and save one Eurostat HICP series.

    WHY: rent and overall CPI are collected by the same function so the two
    tables are guaranteed to have the same shape. Returns the tidy frame or
    None if the source failed.
    """
    url = eurostat_url(coicop_code)
    print(f"[eurostat] {name}: {url}")

    raw_path = config.EXTERNAL_RAW_DIR / f"{name}.json"
    payload = _fetch_json(url, raw_path, refresh)
    if payload is None:
        return None

    flat = _jsonstat_to_dataframe(payload)

    # The time dimension is named "time"; its category labels are human
    # readable months. Map codes -> labels before normalising.
    time_labels = payload["dimension"]["time"]["category"].get("label", {})
    flat["month"] = flat["time"].map(
        lambda code: _normalise_month(time_labels.get(code, code))
    )
    tidy = (
        flat[["month", "value"]]
        .rename(columns={"value": "index_value"})
        .sort_values("month")
        .reset_index(drop=True)
    )

    # Provenance columns are added to every saved table, per the rules.
    tidy["source_url"] = url
    tidy["date_accessed"] = _now_iso()

    _ensure_dir(out_csv.parent)
    tidy.to_csv(out_csv, index=False)
    print(f"[eurostat] saved {out_csv}  rows={len(tidy)}  "
          f"range={tidy['month'].min()}..{tidy['month'].max()}")
    return tidy


def build_calibration_table(rent_df: pd.DataFrame) -> pd.DataFrame:
    """Compute latest-index / snapshot-index ratios for the four snapshots.

    WHY: this is the only bridge between the 2018-2020 listing data and today.
    The ratio is a scenario factor, not a precise forecast.
    """
    rent_df = rent_df.sort_values("month")
    latest_month = rent_df["month"].iloc[-1]
    latest_value = float(
        rent_df.loc[rent_df["month"] == latest_month, "index_value"].iloc[0]
    )

    rows = []
    for label, month in config.SNAPSHOT_TO_MONTH.items():
        match = rent_df[rent_df["month"] == month]
        if match.empty:
            raise ValueError(
                f"Snapshot month {month} ({label}) not found in rent index"
            )
        snapshot_value = float(match["index_value"].iloc[0])
        rows.append({
            "snapshot_label": label,
            "snapshot_month": month,
            "index_value": snapshot_value,
            "latest_month": latest_month,
            "latest_index_value": latest_value,
            "ratio": latest_value / snapshot_value,
        })

    table = pd.DataFrame(rows)
    table["source_url"] = (
        "Eurostat " + config.EUROSTAT_DATASET + " " + config.EUROSTAT_COICOP_RENT
    )
    table["date_accessed"] = _now_iso()

    out_csv = config.EXTERNAL_DIR / "calibration_ratios.csv"
    _ensure_dir(out_csv.parent)
    table.to_csv(out_csv, index=False)
    print("[calib] calibration ratios:")
    print(table.to_string(index=False))
    print(f"[calib] latest month used: {latest_month}")
    return table


# ---------------------------------------------------------------------------
# WG-Gesucht public press pages
# ---------------------------------------------------------------------------

def robots_allows(url: str) -> bool:
    """Check robots.txt before fetching a WG-Gesucht page.

    WHY: the rule says skip a disallowed URL and print it. We fetch
    robots.txt with requests (so our User-Agent is sent) and parse it with
    the stdlib parser. On any failure we proceed cautiously and say so.
    """
    parser = urllib.robotparser.RobotFileParser()
    try:
        resp = requests.get(
            config.WG_GESUCHT_ROBOTS_URL,
            headers={"User-Agent": config.USER_AGENT},
            timeout=config.REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"[robots] could not fetch robots.txt: {exc}; proceeding")
        return True

    if resp.status_code != 200:
        print(f"[robots] robots.txt status {resp.status_code}; proceeding")
        return True

    parser.parse(resp.text.splitlines())
    allowed = parser.can_fetch(config.USER_AGENT, url)
    if not allowed:
        print(f"[robots] skipping disallowed URL: {url}")
    return allowed


def fetch_wg_html(url: str, cache_path: Path, refresh: bool) -> str | None:
    """Return HTML from cache or network; None on failure.

    WHY: same cache rule as Eurostat. The HTML is cached so pandas.read_html
    can be re-run without hitting the site again.
    """
    if cache_path.exists() and not refresh:
        print(f"[wg] cache hit: {cache_path}")
        return cache_path.read_text(encoding="utf-8")

    print(f"[wg] GET {url}")
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": config.USER_AGENT},
            timeout=config.REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"[wg] request failed: {exc}")
        return None

    if resp.status_code != 200:
        print(f"[wg] non-200 status: {resp.status_code}")
        return None
    if not resp.text.strip():
        print("[wg] empty response")
        return None

    _ensure_dir(cache_path.parent)
    cache_path.write_text(resp.text, encoding="utf-8")
    return resp.text


def extract_overview_links(html: str) -> list[str]:
    """Return links on a page that point to the student-housing overview.

    WHY: the task says list them and let the user choose; no crawling. A
    regex is enough because we only need href values, not a full DOM.
    """
    hrefs = re.findall(r'href="([^"]*student-housing-costs[^"]*)"', html)
    seen = set()
    out = []
    for href in hrefs:
        if href not in seen:
            seen.add(href)
            out.append(href)
    return out


def parse_wg_tables(html: str, source_url: str) -> pd.DataFrame | None:
    """Try to read HTML tables and tag each row with provenance.

    WHY: the data may be a chart or image, not a table. If read_html finds
    nothing we print the required message and return None rather than crash.
    """
    try:
        tables = pd.read_html(html)
    except ValueError:
        # pandas raises ValueError when no <table> is present.
        print(f"No table found on {source_url}, enter figures by hand")
        return None
    except ImportError as exc:
        print(f"[wg] pandas.read_html unavailable ({exc}); "
              f"no table parsed for {source_url}")
        return None

    if not tables:
        print(f"No table found on {source_url}, enter figures by hand")
        return None

    parts = []
    for index, table in enumerate(tables):
        table = table.copy()
        table["table_index"] = index
        table["source_url"] = source_url
        table["date_accessed"] = _now_iso()
        parts.append(table)
    return pd.concat(parts, ignore_index=True, sort=False)


def collect_wg_gesucht(refresh: bool) -> pd.DataFrame | None:
    """Check robots, fetch each page, parse tables, save one combined CSV.

    WHY: one function keeps the polite-fetch order (robots check, then page,
    then sleep) in one place.
    """
    frames = []
    for url in config.WG_GESUCHT_URLS:
        if not robots_allows(url):
            continue

        # A stable cache filename derived from the URL's last path segment.
        slug = url.rstrip("/").split("/")[-1]
        cache_path = config.EXTERNAL_RAW_DIR / f"wg_gesucht_{slug}.html"
        html = fetch_wg_html(url, cache_path, refresh)
        if html is None:
            continue

        links = extract_overview_links(html)
        if links:
            print(f"[wg] overview links found on {url}:")
            for link in links:
                print(f"      {link}")

        table_df = parse_wg_tables(html, url)
        if table_df is not None:
            frames.append(table_df)

        _sleep_between_requests()

    if not frames:
        print("[wg] no tables collected; no WG CSV written")
        return None

    combined = pd.concat(frames, ignore_index=True, sort=False)
    out_csv = config.EXTERNAL_DIR / "wg_gesucht_student_rents.csv"
    _ensure_dir(out_csv.parent)
    combined.to_csv(out_csv, index=False)
    print(f"[wg] saved {out_csv}  rows={len(combined)}")
    return combined


# ---------------------------------------------------------------------------
# Manual template
# ---------------------------------------------------------------------------

def ensure_manual_template(path: Path) -> None:
    """Create the manual CSV with one example row if it does not exist.

    WHY: we must not overwrite a file the user has already filled in. The
    example row makes the required columns obvious.
    """
    if path.exists():
        print(f"[manual] template exists, not overwriting: {path}")
        return

    template = pd.DataFrame([{
        "city": "EXAMPLE_REPLACE_ME",
        "semester": "WS2026/27",
        "avg_room_rent_eur": "",
        "includes_utilities": "",
        "source_name": "",
        "source_url": "",
        "date_accessed": _now_iso(),
    }])
    _ensure_dir(path.parent)
    template.to_csv(path, index=False)
    print(f"[manual] created template: {path}")


def validate_manual_rents(path: Path) -> bool:
    """Refuse to pass if the manual table has placeholders or empty sources.

    WHY: the manual table feeds the app; a silent placeholder would show up
    as a fake city. Return True only when all checks pass.
    """
    if not path.exists():
        print(f"[manual] file missing: {path}")
        return False

    df = pd.read_csv(path)
    problems = []

    if (df["city"] == "EXAMPLE_REPLACE_ME").any():
        problems.append("EXAMPLE_REPLACE_ME row still present")
    if df["source_url"].isna().any() or (
        df["source_url"].astype(str).str.strip() == ""
    ).any():
        problems.append("empty source_url")
    try:
        pd.to_numeric(df["avg_room_rent_eur"], errors="raise")
    except Exception:
        problems.append("avg_room_rent_eur is not numeric")

    if problems:
        print("[manual] validation FAILED: " + "; ".join(problems))
        return False
    print("[manual] validation passed")
    return True


# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------

def summarise_csv(path: Path) -> None:
    """Print name, rows, columns, and any date range for one saved CSV.

    WHY: the task requires a final printed summary so the user can see what
    was produced without opening every file.
    """
    if not path.exists():
        return
    df = pd.read_csv(path)
    print(f"[summary] {path.name}: rows={len(df)}, cols={list(df.columns)}")
    for col in ("month", "snapshot_month", "latest_month", "date_accessed"):
        if col in df.columns:
            values = pd.to_datetime(df[col], errors="coerce").dropna()
            if not values.empty:
                print(f"          {col}: {values.min()} -> {values.max()}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(refresh: bool) -> None:
    """Run all Stage 0B collection steps in order.

    WHY: one entry point makes the pipeline reproducible and makes the
    --refresh flag apply uniformly to every cached source.
    """
    _ensure_dir(config.EXTERNAL_DIR)
    _ensure_dir(config.EXTERNAL_RAW_DIR)

    # Task A: Eurostat rent index and overall CPI.
    rent_csv = config.EXTERNAL_DIR / "eurostat_rent_index_de.csv"
    cpi_csv = config.EXTERNAL_DIR / "eurostat_cpi_overall_de.csv"

    rent_df = collect_eurostat_series(
        "eurostat_rent_index_de",
        config.EUROSTAT_COICOP_RENT,
        rent_csv,
        refresh,
    )
    collect_eurostat_series(
        "eurostat_cpi_overall_de",
        config.EUROSTAT_COICOP_CPI,
        cpi_csv,
        refresh,
    )

    if rent_df is not None:
        build_calibration_table(rent_df)

    # Task B: WG-Gesucht public report pages.
    collect_wg_gesucht(refresh)

    # Task C: manual entry template, always ensured, never overwritten.
    manual_path = config.EXTERNAL_DIR / "city_student_rents_manual.csv"
    ensure_manual_template(manual_path)
    validate_manual_rents(manual_path)

    # Final summary of every file that should exist.
    print("\n[summary] saved files:")
    for path in (
        rent_csv,
        cpi_csv,
        config.EXTERNAL_DIR / "calibration_ratios.csv",
        config.EXTERNAL_DIR / "wg_gesucht_student_rents.csv",
        manual_path,
    ):
        summarise_csv(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect Eurostat and WG-Gesucht external data."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore cached files and re-download everything.",
    )
    args = parser.parse_args()
    main(args.refresh)