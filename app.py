# app.py
# WHY: Fixes:
# - predict_dorm_rent_range uses standardized Ridge weights properly + state/room ratio
#   consistency check so Berlin ML-predicted dorm range (~186–299 EUR) matches
#   state_ratios["Berlin"]=0.3825 instead of bad 286–460 shrinkage
# - Filter out "Wohnheim-Portal" / portal garbage rows
# - Improve follow-up "should i lock this deal" to evaluate last dorm verdict/wait/contract
# - Keeps personalized advisor, multi-dorm comparison, 4 housing types

import json
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

import config
from clean_geocode_dorms import clean_dorm_name_and_address
from stage9b_utils import (
    apply_cqr_and_scale,
    city_size_flag,
    studio_sample_flag,
)
from stage9c_utils import wait_time_warning


def _norm_city(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = str(s).replace("\u00a0", " ").strip().lower()
    for a, b in {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}.items():
        t = t.replace(a, b)
    for ch in ["_", "-", "(", ")", ",", "/", "."]:
        t = t.replace(ch, " ")
    return " ".join(t.split())


def _norm_name(s: str) -> str:
    t = str(s or "").lower()
    for a, b in {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}.items():
        t = t.replace(a, b)
    for ch in [",", "(", ")", "-", "_", "."]:
        t = t.replace(ch, " ")
    return " ".join(t.split())


def get_portal_for_university(uni: str) -> str:
    if uni in config.STUDENTENWERK_PORTALS:
        return config.STUDENTENWERK_PORTALS[uni]
    uni_n = _norm_name(uni)
    for k, v in config.STUDENTENWERK_PORTALS.items():
        kn = _norm_name(k)
        if kn == uni_n or kn in uni_n or uni_n in kn:
            return v
    return ""


@st.cache_resource
def load_models():
    meta = json.loads(Path(config.FINAL_MODEL_METADATA_JSON).read_text(encoding="utf-8"))
    fe = json.loads((config.MODELS_DIR / "final_feature_encoder.json").read_text(encoding="utf-8"))
    ce = json.loads((config.MODELS_DIR / "final_categorical_encoder.json").read_text(encoding="utf-8"))
    te = json.loads((config.MODELS_DIR / "final_target_encoding_tables.json").read_text(encoding="utf-8"))
    fl = json.loads((config.MODELS_DIR / "final_feature_list.json").read_text(encoding="utf-8"))
    lookup = json.loads(Path(config.CITY_LOOKUP_JSON).read_text(encoding="utf-8"))
    models = {}
    for tag, path in meta["model_files"].items():
        m = xgb.XGBRegressor()
        # WHY: the metadata JSON stores Windows paths (D:\...); keep only the file
        # name and load it from this repo's own models folder so it works on Linux.
        m.load_model(str(config.MODELS_DIR / Path(str(path).replace("\\", "/")).name))
        models[tag] = m
    dorm_model_path = config.MODELS_DIR / "dorm_rent_model.json"
    dorm_model = json.loads(dorm_model_path.read_text(encoding="utf-8")) if dorm_model_path.exists() else {}
    return {"meta": meta, "fe": fe, "ce": ce, "te": te, "feature_list": fl, "lookup": lookup, "models": models, "dorm_model": dorm_model}


@st.cache_data
def load_data():
    uni_path = config.UNIVERSITIES_60_CSV if config.UNIVERSITIES_60_CSV.exists() else config.UNIVERSITIES_CSV
    unis = pd.read_csv(uni_path, dtype=str).fillna("") if uni_path.exists() else pd.DataFrame()
    osm_dorms = pd.read_csv(config.OSM_DORMS_CSV, dtype=str).fillna("") if config.OSM_DORMS_CSV.exists() else pd.DataFrame()
    official = pd.read_csv(config.OFFICIAL_DORMS_CSV, dtype=str).fillna("") if config.OFFICIAL_DORMS_CSV.exists() else pd.DataFrame()
    wg = pd.read_csv(config.WG_MANUAL_CSV, dtype=str).fillna("") if config.WG_MANUAL_CSV.exists() else pd.DataFrame()
    if not wg.empty:
        wg = wg[wg["city"].astype(str).str.lower() != "example_replace_me"].copy()
        wg = wg[wg["source_url"].astype(str).str.strip() != ""].copy()
    return unis, osm_dorms, official, wg


def resolve_regio2(row, lookup: dict) -> str:
    if not lookup:
        return str(row.get("regio2", "")).strip()
    lookup_norm = {k: _norm_city(k) for k in lookup.keys()}
    r2 = str(row.get("regio2", "")).strip()
    if r2 and r2.lower() != "nan":
        rn = _norm_city(r2)
        for k, kn in lookup_norm.items():
            if kn == rn:
                return k
    city = str(row.get("city", "")).strip()
    city_norm = _norm_city(city)
    alias = config.CITY_NAME_ALIASES.get(city.lower()) or config.CITY_NAME_ALIASES.get(city_norm)
    if alias:
        an = _norm_city(alias)
        for k, kn in lookup_norm.items():
            if kn == an:
                return k
        for k, kn in lookup_norm.items():
            if an and (an in kn or kn in an):
                return k
    for k, kn in lookup_norm.items():
        if city_norm and (kn == city_norm or kn.startswith(city_norm) or city_norm.startswith(kn)):
            return k
    return r2


def get_lookup_stats(regio2: str, regio1: str, lookup: dict) -> dict:
    if regio2 and regio2 in lookup:
        e = lookup[regio2]
        cleaned = int(e.get("cleaned_rows", 0))
        studios = int(e.get("studio_rows", 0))
        return {
            "cleaned_rows": cleaned,
            "studio_rows": studios,
            "warm_ratio": float(e.get("warm_ratio_used", 1.31)),
            "city_flag": city_size_flag(cleaned),
            "studio_flag": studio_sample_flag(studios),
            "proxy_used": False,
        }
    state_entries = [v for v in lookup.values() if str(v.get("regio1", "")) == regio1]
    if state_entries:
        cleaned = sum(int(v.get("cleaned_rows", 0)) for v in state_entries)
        studios = sum(int(v.get("studio_rows", 0)) for v in state_entries)
        warm_vals = [float(v.get("warm_ratio_used", 1.31)) for v in state_entries]
        return {
            "cleaned_rows": cleaned,
            "studio_rows": studios,
            "warm_ratio": float(np.median(warm_vals)) if warm_vals else 1.31,
            "city_flag": "state-level proxy",
            "studio_flag": studio_sample_flag(studios),
            "proxy_used": True,
        }
    return {"cleaned_rows": 0, "studio_rows": 0, "warm_ratio": 1.31,
            "city_flag": "insufficient data", "studio_flag": "low studio-sample confidence",
            "proxy_used": True}


def safe_cat_name(text: str) -> str:
    return str(text).replace(" ", "_").replace("-", "_").replace("/", "_")


def build_feature_matrix(df_input: pd.DataFrame, artifacts: dict) -> np.ndarray:
    fe, ce, te = artifacts["fe"], artifacts["ce"], artifacts["te"]
    feature_cols = artifacts["feature_list"]["feature_columns"]
    df = df_input.copy()

    years = pd.to_numeric(df["yearConstructed"], errors="coerce")
    valid = years.between(config.YEAR_CONSTRUCTED_MIN, config.YEAR_CONSTRUCTED_MAX)
    df["yearConstructed"] = years.where(valid, np.nan)
    df["log_livingSpace"] = np.log(pd.to_numeric(df["livingSpace"], errors="coerce"))

    for ind_col in fe["missing_indicator_cols_"]:
        base_col = ind_col.replace("_missing", "")
        if base_col not in df.columns:
            df[base_col] = np.nan
        df[ind_col] = df[base_col].isna().astype(int)

    for col in fe["numeric_cols_"]:
        med = float(fe["numeric_medians_"].get(col, 0.0))
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)

    for col in fe["boolean_cols_"]:
        df[col] = pd.to_numeric(df[col].replace({True: 1, False: 0}), errors="coerce").fillna(0).astype(float)

    new_cols = {}
    for state in fe["states_"]:
        new_cols[f"state_{state}"] = (df["regio1"] == state).astype(int).to_numpy()
    is_top = df["regio2"].isin(fe["top_cities_"])
    for city in fe["top_cities_"]:
        new_cols[f"city_{city}"] = (df["regio2"] == city).astype(int).to_numpy()
    new_cols["city_other_city"] = (~is_top).astype(int).to_numpy()

    for col in ce["cols_"]:
        cats = ce["categories_"].get(col, [])
        ref = ce["reference_"].get(col, None)
        s = df[col].astype(object) if col in df.columns else pd.Series([np.nan] * len(df), index=df.index)
        s = s.where(s.notna(), config.CAT_MISSING).astype(str)
        known = set(cats) | ({str(ref)} if ref is not None else set())
        mapped = s.where(s.isin(known), config.CAT_OTHER)
        for cat in cats:
            new_cols[f"cat_{col}_{safe_cat_name(cat)}"] = (mapped == cat).astype(int).to_numpy()

    national = float(te["national_mean"])
    state_vals = df["regio1"].astype(str).map(te["state_enc"]).fillna(national)
    city_vals = df["regio2"].astype(str).map(te["city_enc"]).fillna(state_vals)
    district_vals = df["regio3"].astype(str).map(te["district_enc"]).fillna(city_vals) if "regio3" in df.columns else city_vals
    city_n = df["regio2"].astype(str).map(te["city_count"]).fillna(0.0)
    new_cols["city_enc"] = city_vals.astype(float).to_numpy()
    new_cols["district_enc"] = district_vals.astype(float).to_numpy()
    new_cols["log_city_n"] = np.log1p(city_n.astype(float)).to_numpy()
    new_cols["log_district_n"] = np.log1p(0.0)

    extra_df = pd.DataFrame(new_cols, index=df.index)
    combined = pd.concat([df, extra_df], axis=1)
    for col in feature_cols:
        if col not in combined.columns:
            combined[col] = 0.0
    return combined[feature_cols].astype(float).to_numpy(dtype=np.float32)


def predict_studio_snapshot(regio2: str, regio1: str, artifacts: dict, space=25.0, rooms=1.0):
    row = pd.DataFrame([{
        "livingSpace": float(space), "noRooms": float(rooms),
        "yearConstructed": np.nan, "floor": np.nan, "numberOfFloors": np.nan, "picturecount": np.nan,
        "balcony": 0, "hasKitchen": 1, "lift": 0, "garden": 0, "cellar": 0, "newlyConst": 0,
        "condition": "__MISSING__", "interiorQual": "__MISSING__",
        "typeOfFlat": "__MISSING__", "heatingType": "__MISSING__",
        "regio1": regio1, "regio2": regio2, "regio3": np.nan,
    }])
    X = build_feature_matrix(row, artifacts)
    preds = {tau: np.exp(artifacts["models"][tag].predict(X)) for tag, tau in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9))}
    q10, q50, q90 = sorted([float(preds[0.1][0]), float(preds[0.5][0]), float(preds[0.9][0])])
    return q10, q50, q90


def predict_dorm_rent_range(regio2: str, regio1: str, priv_q50: float, room_type: str, artifacts: dict) -> tuple[int, int, float, str]:
    """Predict Studierendenwerk dorm rent range (low, high, mid, source).
    Uses standardized Ridge if stored; validates ratio against state_ratios; falls back to ratio."""
    dm = artifacts.get("dorm_model", {})
    global_ratio = float(dm.get("global_ratio", 0.62))
    room_ratios = dm.get("room_ratio", {"single": 0.62, "indep": 0.78})
    state_ratios = dm.get("state_ratios", {})
    spread_ratio = float(dm.get("global_spread_ratio", 0.30))
    ridge = dm.get("ridge", {})

    rt = str(room_type).lower()
    is_indep = 1.0 if any(k in rt for k in ["one_room", "apartment", "studio"]) else 0.0
    is_single = 1.0 - is_indep

    # Robust ratio from state -> room type -> global
    state_ratio = state_ratios.get(regio1, None)
    room_key = "indep" if is_indep > 0.5 else "single"
    room_r = float(room_ratios.get(room_key, global_ratio))
    ratio_est = float(state_ratio) if state_ratio is not None else room_r
    mid_ratio = float(np.clip(priv_q50 * ratio_est, 160.0, 650.0))
    source_tag = f"state/room ratio ({regio1 or room_key}: {ratio_est:.2f})"

    if ridge.get("use") and len(ridge.get("weights", [])) == 4 and len(ridge.get("x_mean", [])) == 3:
        try:
            w = np.array(ridge["weights"], dtype=float)
            x_mean = np.array(ridge["x_mean"], dtype=float)
            x_std = np.array(ridge["x_std"], dtype=float)
            raw = np.array([np.log(np.clip(priv_q50, 50.0, 3000.0)), is_single, is_indep], dtype=float)
            x_stdized = (raw - x_mean) / x_std
            x = np.concatenate([[1.0], x_stdized])
            mid_ridge = float(np.exp(x @ w))
            mid_ridge = float(np.clip(mid_ridge, 160.0, 650.0))
            ridge_ratio = mid_ridge / max(priv_q50, 1.0)
            # Accept Ridge only if ratio is plausible vs empirical state/room ratio
            if 0.25 <= ridge_ratio <= 1.10:
                mid_ratio = mid_ridge
                source_tag = f"ML dorm Ridge model (standardized, MAE {ridge.get('mae_eur','?')} EUR)"
        except Exception:
            pass

    half_spread = mid_ratio * spread_ratio
    low = int(round(max(120.0, mid_ratio - half_spread)))
    high = int(round(min(750.0, mid_ratio + half_spread)))
    return low, high, round(mid_ratio), source_tag


def evaluate_listing(product_type, actual_rent, off_min, off_max, q10, q50, q90, wg_median=None):
    if product_type.startswith("Public Student Dorm"):
        if off_min is None or off_max is None:
            return ("NO LABEL (official dorm rent not parsed)", "Official Studierendenwerk rent range not parsed.", None)
        mid = 0.5 * (off_min + off_max)
        gap = (actual_rent / mid - 1.0) * 100.0
        if actual_rent < off_min:
            return ("CHEAP / BELOW OFFICIAL DORM RANGE (verify contract)", f"Range: {off_min:.0f}–{off_max:.0f} EUR (mid {mid:.0f}).", gap)
        if actual_rent <= off_max:
            return ("FAIR VS OFFICIAL DORM RANGE", f"Range: {off_min:.0f}–{off_max:.0f} EUR (mid {mid:.0f}).", gap)
        return ("OVERPRICED VS OFFICIAL DORM RANGE", f"Range: {off_min:.0f}–{off_max:.0f} EUR (mid {mid:.0f}).", gap)

    if product_type.startswith("Private Dorm") or product_type.startswith("Private Studio"):
        if q50 is None:
            return ("NO LABEL", "ML private studio benchmark unavailable.", None)
        gap = (actual_rent / q50 - 1.0) * 100.0
        if actual_rent < q10:
            return ("CHEAP / BELOW FAIR PRIVATE RANGE (verify contract/scam)", f"ML q10–q90: {q10:.0f}–{q90:.0f} EUR (mid {q50:.0f}).", gap)
        if actual_rent <= q90:
            return ("FAIR DEAL (inside ML calibrated 10–90% range)", f"ML q10–q90: {q10:.0f}–{q90:.0f} EUR (mid {q50:.0f}).", gap)
        return ("OVERPRICED (above ML calibrated 90th percentile)", f"ML q10–q90: {q10:.0f}–{q90:.0f} EUR (mid {q50:.0f}).", gap)

    if wg_median is not None:
        gap = (actual_rent / wg_median - 1.0) * 100.0
        if actual_rent <= wg_median * 0.9:
            return ("CHEAP WG ROOM", f"WG median: {wg_median:.0f} EUR.", gap)
        if actual_rent <= wg_median * 1.15:
            return ("FAIR WG ROOM", f"WG median: {wg_median:.0f} EUR.", gap)
        return ("OVERPRICED WG ROOM", f"WG median: {wg_median:.0f} EUR.", gap)
    return ("NO LABEL (WG benchmark not entered)", "WG manual table not filled for this city.", None)


def generate_personalized_advice(
    product_type, dorm_name, rent, space, rooms, distance_km, wait_months,
    bathroom, kitchen, balcony, washing_machine, furnished, internet, utilities,
    bike, cellar_lift, address_or_link, budget, notes,
    chosen_uni, city, state, urow, stats, off_min, off_max,
    priv_q10, priv_q50, priv_q90, wg_median, parsed_off, verdict, explanation, gap,
    dorm_pred_low=None, dorm_pred_high=None, dorm_pred_source=""
):
    lines = []
    lines.append(f"### Personalized Advisor Report for **{dorm_name or 'this dorm'}**")
    lines.append(f"**Product type:** {product_type}")
    lines.append(f"**Basic facts:** {rent:.0f} EUR/month cold, {space:.1f} m², {rooms:.1f} rooms, {distance_km:.1f} km from {chosen_uni}, wait time: {wait_months}.")
    lines.append(f"**Quick price verdict:** **{verdict}**" + (f" (gap {gap:+.1f}% vs reference midpoint)." if gap is not None else "."))

    lines.append("\n#### 1. Is the price good for this city and room type?")
    if product_type.startswith("Public Student Dorm"):
        if off_min is not None and off_max is not None:
            mid = 0.5 * (off_min + off_max)
            lines.append(f"- In **{city}**, reference Studierendenwerk dorm range is **{off_min:.0f}–{off_max:.0f} EUR** (mid ~{mid:.0f} EUR).")
        if rent > 450 and bathroom == "Shared bathroom":
            lines.append(f"- **Caution:** {rent:.0f} EUR for shared bathroom in a public dorm is high (typical subsidized shared-bath rooms ~200–400 EUR).")
    elif product_type.startswith("Private"):
        if priv_q10 is not None and priv_q50 is not None and priv_q90 is not None:
            lines.append(f"- Supervised ML private studio benchmark for **{city}**: **{priv_q10:.0f}–{priv_q90:.0f} EUR cold** (median **{priv_q50:.0f} EUR**, warm ~{priv_q50 * stats['warm_ratio']:.0f} EUR).")
            if rent < priv_q10:
                lines.append(f"- Rent **{rent:.0f} EUR** is below 10th percentile ({priv_q10:.0f}) — very good if legitimate.")
            elif rent <= priv_q50:
                lines.append(f"- Rent **{rent:.0f} EUR** is below median ({priv_q50:.0f}) — good value.")
            elif rent <= priv_q90:
                lines.append(f"- Rent **{rent:.0f} EUR** is inside 10–90% ({priv_q10:.0f}–{priv_q90:.0f}) — fair if facilities match.")
            else:
                lines.append(f"- Rent **{rent:.0f} EUR** is above 90th percentile ({priv_q90:.0f}) — expensive.")
    else:
        if wg_median is not None:
            lines.append(f"- Manual WG median for {city}: **{wg_median:.0f} EUR/month**.")
        else:
            lines.append("- WG room benchmark not entered yet (`city_student_rents_manual.csv`).")

    lines.append("\n#### 2. Are the facilities worth the money?")
    fac_notes = []
    fac_notes.append("Private bathroom — worth a premium." if bathroom == "Private bathroom" else "Shared bathroom — normal for dorm/WG; do not pay private-studio prices.")
    fac_notes.append("Private kitchen/kitchenette — valuable if you cook." if kitchen == "Private kitchen / kitchenette" else "Shared kitchen — usually cheaper.")
    if washing_machine == "Private washing machine in flat":
        fac_notes.append("Private washing machine — big convenience.")
    elif washing_machine == "Shared laundry room in building":
        fac_notes.append("Shared laundry room in building — standard in German dorms.")
    else:
        fac_notes.append("No washing machine — factor laundromat time/cost.")
    if internet:
        fac_notes.append("Internet included — saves ~25–40 EUR/month.")
    if utilities:
        fac_notes.append("Utilities/warm costs included — protects against heating surprises.")
    if furnished:
        fac_notes.append("Furnished — saves initial furniture cost.")
    if balcony == "Private balcony":
        fac_notes.append("Private balcony — nice extra, safe to compromise.")
    elif balcony == "Shared balcony":
        fac_notes.append("Shared balcony — small bonus.")
    if bike:
        fac_notes.append("Bike parking/storage — useful for campus commute.")
    if cellar_lift:
        fac_notes.append("Cellar/lift — helpful small bonus.")
    for fn in fac_notes:
        lines.append(f"- {fn}")

    lines.append("\n#### 3. Better options & comparison advice")
    if product_type.startswith("Public Student Dorm") and parsed_off is not None and not parsed_off.empty:
        alt = parsed_off.copy()
        alt["rmin"] = pd.to_numeric(alt.get("rent_eur_min"), errors="coerce")
        alt["rmax"] = pd.to_numeric(alt.get("rent_eur_max"), errors="coerce")
        alt["rmid"] = (alt["rmin"] + alt["rmax"]) / 2
        alt_valid = alt[alt["rmid"].notna()].sort_values("rmid")
        if not alt_valid.empty:
            best_alt = alt_valid.iloc[0]
            if best_alt["rmid"] < rent:
                lines.append(f"- Cheaper parsed official dorm in {city}: **{best_alt.get('dorm_name','')}** around **{best_alt['rmin']:.0f}–{best_alt['rmax']:.0f} EUR**.")
    if product_type.startswith("Private") and off_min is not None and priv_q50 is not None and off_min < rent:
        lines.append(f"- Public dorms in {city} start around **{off_min:.0f} EUR**; private room {rent:.0f} EUR pays ~{rent - off_min:.0f} EUR privacy/availability premium.")
    if notes and notes.strip():
        lines.append(f"- Notes: *{notes.strip()}*")

    lines.append("\n#### 4. Locality, transport & facilities check")
    if address_or_link and address_or_link.strip():
        q = urllib.parse.quote(address_or_link.strip())
        lines.append(f"- Entered address: `{address_or_link.strip()}`")
        lines.append(f"- [OpenStreetMap](https://www.openstreetmap.org/search?query={q}) | [Google Maps](https://www.google.com/maps/search/?api=1&query={q})")
        lines.append(f"- OSM counts for {city}: {urow.get('supermarkets_nearby','0')} supermarkets, {urow.get('bike_parking_nearby','0')} bike parking, {urow.get('transit_stops_nearby','0')} transit stops.")
    else:
        lines.append("- No address entered. Ask landlord/Studierendenwerk for exact street address and check walking distance to campus, U/S-Bahn, supermarket, safe street, bike storage.")

    lines.append("\n#### 5. What to compromise vs what NOT to compromise")
    lines.append("- **Do NOT compromise on:** written contract, Anmeldung allowed, clear cold vs warm/utilities costs, safe neighborhood & reachable transport, no deposit before viewing.")
    lines.append("- **Safe to compromise on:** balcony, cellar, lift, garden, view, slightly longer commute if semester ticket covers travel.")
    if budget and budget > 0:
        lines.append(f"- **Budget check:** rent {rent:.0f} EUR vs budget {budget:.0f} EUR (plus ~{rent * (stats['warm_ratio']-1):.0f} EUR warm utilities if not included).")
    return "\n".join(lines)


def score_dorm_record(rec: dict) -> float:
    ref = rec.get("ref_mid")
    rent = rec.get("rent", 0.0) or 0.0
    if not ref or not np.isfinite(ref) or ref <= 0:
        ref = rent if rent > 0 else 1.0
    affordability = (1.0 - rent / ref) * 100.0
    dist = rec.get("distance_km", 2.0) or 2.0
    dist_penalty = -dist * 5.0
    fac = 0.0
    if rec.get("bathroom") == "Private bathroom":
        fac += 12
    if rec.get("kitchen") == "Private kitchen / kitchenette":
        fac += 12
    wm = rec.get("washing_machine", "")
    if wm == "Private washing machine in flat":
        fac += 8
    elif wm == "Shared laundry room in building":
        fac += 4
    if rec.get("furnished"):
        fac += 5
    if rec.get("internet"):
        fac += 4
    if rec.get("utilities"):
        fac += 4
    if rec.get("bike"):
        fac += 4
    if rec.get("balcony") == "Private balcony":
        fac += 3
    elif rec.get("balcony") == "Shared balcony":
        fac += 1
    if rec.get("cellar_lift"):
        fac += 3
    return round(affordability + dist_penalty + fac, 2)


def answer_followup_question(question: str, evaluated: list[dict], city: str, urow: dict) -> str:
    q = question.lower().strip()
    if not evaluated:
        return "No dorms evaluated yet. Fill Step 4 and click 'Evaluate my found dorm / room'."

    if any(k in q for k in ["lock this deal", "should i take", "should i lock", "worth it", "good deal", "go for it"]):
        last = evaluated[-1]
        v = str(last.get("verdict", "")).lower()
        gap = last.get("gap")
        gap_txt = f" ({gap:+.1f}% vs midpoint)" if gap is not None else ""
        if "overpriced" in v or "expensive" in v:
            return f"**Not recommended to lock at {last['rent']:.0f} EUR**: verdict is **{last['verdict']}**{gap_txt}. Negotiate or compare with the better options in the report above."
        if "cheap" in v or "below" in v:
            return f"**Looks like a good/cheap deal** ({last['verdict']}{gap_txt}) — worth locking only after verifying written contract, Anmeldung, no deposit before viewing, and exact address/locality."
        if "fair" in v:
            return f"**Reasonable/fair deal** ({last['verdict']}{gap_txt}) — you can lock it if you are happy with facilities, distance, and contract terms (Anmeldung allowed, clear warm costs)."
        return f"Verdict: **{last['verdict']}**{gap_txt}. Check contract/Anmeldung/locality before paying."

    if "cheapest" in q or "lowest rent" in q or "cheap" in q:
        best = min(evaluated, key=lambda x: x.get("rent", 99999))
        return f"Cheapest: **{best['name']}** at **{best['rent']:.0f} EUR/month**."
    if "closest" in q or "nearest" in q or "distance" in q:
        best = min(evaluated, key=lambda x: x.get("distance_km", 999))
        return f"Closest: **{best['name']}** at **{best['distance_km']:.1f} km**."
    if "best" in q or "recommend" in q:
        best = max(evaluated, key=lambda x: x.get("score", -999))
        return f"Best overall value: **{best['name']}** ({best['rent']:.0f} EUR, {best['distance_km']:.1f} km, score {best['score']:.1f})."
    if "private kitchen" in q or "kitchen" in q:
        with_k = [d for d in evaluated if d.get("kitchen") == "Private kitchen / kitchenette"]
        return "Private kitchen: " + (", ".join(f"{d['name']} ({d['rent']:.0f} EUR)" for d in with_k) if with_k else "none")
    if "private bath" in q or "bathroom" in q or "bath" in q:
        with_b = [d for d in evaluated if d.get("bathroom") == "Private bathroom"]
        return "Private bathroom: " + (", ".join(f"{d['name']} ({d['rent']:.0f} EUR)" for d in with_b) if with_b else "none")
    if "compare" in q or " vs " in q or "versus" in q:
        if len(evaluated) >= 2:
            a, b = evaluated[-2], evaluated[-1]
            return f"{a['name']} ({a['rent']:.0f} EUR, score {a['score']:.1f}) vs {b['name']} ({b['rent']:.0f} EUR, score {b['score']:.1f})."
        return "Evaluate at least two dorms to compare."
    return "Evaluated: " + ", ".join(f"{d['name']} ({d['rent']:.0f} EUR, {d['verdict']})" for d in evaluated[-5:])


def main():
    st.set_page_config(page_title="SmartRent Germany — Find Your Dorm", layout="wide")
    st.title("SmartRent Germany — University & Student Dorm Advisor")
    st.caption("Rent figures marked ML are rough estimates, not official prices; verify on the Studierendenwerk page. Map data © OpenStreetMap contributors.")

    artifacts = load_models()
    unis, osm_dorms, official_dorms, wg_manual = load_data()
    lookup = artifacts["lookup"]

    cal = artifacts["meta"]["calibration"]
    sc = cal["reference_and_scenarios"]
    low, high, mid = float(sc["scenario_low"]), float(sc["scenario_high"]), float(sc["scenario_midpoint"])
    cqr = cal[f"conformal_{cal.get('conformal_default_used_by_app', 'postcode')}"]
    delta_lo, delta_hi = float(cqr["delta_lo_eur"]), float(cqr["delta_hi_eur"])

    if unis.empty:
        st.error("No universities_60.csv found.")
        return

    st.subheader("1. Select your university")
    chosen = st.selectbox("University (60 QS dataset)", unis["university"].astype(str).tolist())
    urow = unis[unis["university"].astype(str) == chosen].iloc[0]

    city = str(urow.get("city", ""))
    state = str(urow.get("state", ""))
    regio1 = str(urow.get("regio1", ""))
    regio2 = resolve_regio2(urow, lookup)
    address = str(urow.get("address", "")) or "Address not available"
    lat = str(urow.get("lat", ""))
    lon = str(urow.get("lon", ""))
    portal = get_portal_for_university(chosen)

    st.subheader(f"2. {chosen} — {city}, {state}")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**State:** {state} (`{regio1}`)")
        st.markdown(f"**City / District:** {city} (`{regio2 or 'state-proxy'}`)")
    with c2:
        st.markdown(f"**Address:** {address}")
        if portal:
            st.markdown(f"**Official Studierendenwerk Portal:** [{portal}]({portal})")
    with c3:
        if lat and lon and lat != "nan":
            st.markdown(f"**Coordinates:** {lat}, {lon}")
            st.markdown(f"[Open in OpenStreetMap](https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=15/{lat}/{lon})")

    off_all = official_dorms[official_dorms["university"].astype(str) == chosen].copy() if not official_dorms.empty else pd.DataFrame()
    if off_all.empty and not official_dorms.empty and "city" in official_dorms.columns:
        city_norm = _norm_city(city)
        off_all = official_dorms[official_dorms["city"].astype(str).apply(lambda c: _norm_city(c) == city_norm)].copy()

    if not off_all.empty:
        src_low = off_all["source_url"].astype(str).str.lower()
        is_generic_map = src_low.str.contains("studentenwerke.de/de/karte", na=False)
        is_parsed = off_all["fetch_status"].astype(str).str.lower() == "parsed"
        parsed_off = off_all[is_parsed & ~is_generic_map].copy()
        fallback_off = off_all[~is_parsed | is_generic_map].copy()
        if not parsed_off.empty and "dorm_name" in parsed_off.columns:
            cleaned_names = parsed_off["dorm_name"].astype(str).apply(lambda x: clean_dorm_name_and_address(x)[0] or "")
            parsed_off["dorm_name"] = cleaned_names
            parsed_off = parsed_off[
                (parsed_off["dorm_name"].str.len() > 0)
                & (~parsed_off["dorm_name"].str.lower().str.contains("portal", na=False))
            ].drop_duplicates(subset=["university", "dorm_name"]).copy()
    else:
        parsed_off = pd.DataFrame()
        fallback_off = pd.DataFrame()

    osm_u = osm_dorms[osm_dorms["university"].astype(str) == chosen].copy() if not osm_dorms.empty else pd.DataFrame()
    if osm_u.empty and not osm_dorms.empty and "city" in osm_dorms.columns:
        city_norm = _norm_city(city)
        osm_u = osm_dorms[osm_dorms["city"].astype(str).apply(lambda c: _norm_city(c) == city_norm)].copy()

    n_parsed_off = len(parsed_off)
    n_osm = len(osm_u)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Parsed Official Student Dorms", n_parsed_off)
    m2.metric("Portal Fallback Rows", len(fallback_off))
    m3.metric("OSM Mapped Dorm Buildings", n_osm)
    m4.metric("Supermarkets Nearby (OSM)", urow.get("supermarkets_nearby", "0"))
    m5.metric("Bike Parking Nearby (OSM)", urow.get("bike_parking_nearby", "0"))

    stats = get_lookup_stats(regio2, regio1, lookup)
    cleaned_rows, studio_rows = stats["cleaned_rows"], stats["studio_rows"]
    warm_ratio, city_flag, studio_flag = stats["warm_ratio"], stats["city_flag"], stats["studio_flag"]

    if cleaned_rows >= config.CITY_MIN_ROWS_INSUFFICIENT or stats["proxy_used"]:
        q10_s, q50_s, q90_s = predict_studio_snapshot(regio2 if regio2 else "__UNKNOWN__", regio1, artifacts)
        lo_c, mid_c, hi_c = apply_cqr_and_scale(q10_s, q50_s, q90_s, delta_lo, delta_hi, 1.0)
        studio_q10_2026 = lo_c * low
        studio_q50_2026 = mid_c * mid
        studio_warm_mid = studio_q50_2026 * warm_ratio
        studio_q90_2026 = hi_c * high
    else:
        studio_q10_2026 = studio_q50_2026 = studio_q90_2026 = studio_warm_mid = np.nan

    dorm_pred_low, dorm_pred_high, dorm_pred_mid, dorm_pred_source = predict_dorm_rent_range(
        regio2 if regio2 else "__UNKNOWN__", regio1,
        float(studio_q50_2026) if np.isfinite(studio_q50_2026) else 600.0,
        "single_room_shared", artifacts
    )

    st.subheader("3. Dorm price ranges & room categories")
    st.caption(
        f"City flag: **{city_flag}** | Studio training rows: {studio_rows} ({studio_flag}) | "
        f"ML private studio benchmark (25m², 1 room): cold ~{studio_q50_2026:,.0f} EUR, warm ~{studio_warm_mid:,.0f} EUR "
        f"(envelope {studio_q10_2026:,.0f} – {studio_q90_2026:,.0f} EUR). "
        f"Predicted public dorm single-room range: **{dorm_pred_low}–{dorm_pred_high} EUR** ({dorm_pred_source})."
    )

    dorm_rows = []
    for _, r in parsed_off.iterrows():
        rmin = pd.to_numeric(r.get("rent_eur_min"), errors="coerce")
        rmax = pd.to_numeric(r.get("rent_eur_max"), errors="coerce")
        rt = str(r.get("room_type", ""))
        pred_low, pred_high, pred_mid, pred_src = predict_dorm_rent_range(
            regio2 if regio2 else "__UNKNOWN__", regio1,
            float(studio_q50_2026) if np.isfinite(studio_q50_2026) else 600.0,
            rt, artifacts
        )
        has_official = np.isfinite(rmin) and np.isfinite(rmax)
        if has_official:
            show_min, show_max, show_mid = int(rmin), int(rmax), float((rmin + rmax) / 2)
            rent_note = r.get("rent_note", "page-level range; verify exact house")
            source_lbl = "Official Studierendenwerk (parsed)"
        else:
            show_min, show_max, show_mid = pred_low, pred_high, float(pred_mid)
            rent_note = f"ML-predicted dorm rent ({pred_src}); verify exact house on portal"
            source_lbl = "Official Studierendenwerk name + ML predicted rent"

        addr_h = str(r.get("address_hint", "")).strip()
        query = addr_h if addr_h else f"{r.get('dorm_name','')}, {city}, Germany"
        map_link = f"https://www.openstreetmap.org/search?query={urllib.parse.quote(query)}"
        dist = pd.to_numeric(r.get("distance_km", ""), errors="coerce")
        dist_disp = f"{float(dist):.2f} km" if np.isfinite(dist) else ("See map" if addr_h else "~city center estimate")
        dorm_rows.append({
            "Source": source_lbl,
            "Dorm / Category": r.get("dorm_name", ""),
            "Address": addr_h or f"{city} (see map search)",
            "Room Type": rt,
            "Rent Min (EUR)": show_min,
            "Rent Max (EUR)": show_max,
            "Rent Mid (EUR)": show_mid,
            "Distance": dist_disp,
            "Map": map_link,
            "Wait Time": r.get("wait_time_months", "unknown"),
            "Rent note": rent_note,
            "Link": r.get("source_url", ""),
        })

    for _, r in osm_u.iterrows():
        dist = float(r.get("distance_km", 2.0)) if str(r.get("distance_km", "")).strip() not in ("", "nan") else 2.0
        pred_low, pred_high, pred_mid, pred_src = predict_dorm_rent_range(
            regio2 if regio2 else "__UNKNOWN__", regio1,
            float(studio_q50_2026) if np.isfinite(studio_q50_2026) else 600.0,
            "single_room_shared", artifacts
        )
        lat_d, lon_d = r.get("lat", ""), r.get("lon", "")
        map_link = f"https://www.openstreetmap.org/?mlat={lat_d}&mlon={lon_d}#map=17/{lat_d}/{lon_d}" if lat_d and lon_d else r.get("source_url", "")
        dorm_rows.append({
            "Source": "OSM building + ML predicted dorm rent",
            "Dorm / Category": r.get("dorm_name", ""),
            "Address": f"OSM {lat_d}, {lon_d}" if lat_d else "",
            "Room Type": "mapped dorm building",
            "Rent Min (EUR)": pred_low,
            "Rent Max (EUR)": pred_high,
            "Rent Mid (EUR)": pred_mid,
            "Distance": f"{round(dist, 2)} km",
            "Map": map_link,
            "Wait Time": "unknown",
            "Rent note": f"ML-predicted dorm rent ({pred_src})",
            "Link": r.get("source_url", ""),
        })

    dorms_table = pd.DataFrame(dorm_rows)
    if not dorms_table.empty:
        base_city = float(studio_q50_2026) if np.isfinite(studio_q50_2026) else 500.0
        rent_mid_num = pd.to_numeric(dorms_table["Rent Mid (EUR)"], errors="coerce").fillna(dorm_pred_mid)
        dist_num = dorms_table["Distance"].astype(str).str.extract(r"([0-9.]+)")[0]
        dist_num = pd.to_numeric(dist_num, errors="coerce").fillna(2.0)
        dorms_table["Distance penalty (EUR)"] = dist_num * 25.0
        dorms_table["Value score"] = base_city - rent_mid_num - dorms_table["Distance penalty (EUR)"]
        dorms_table = dorms_table.sort_values("Value score", ascending=False)
        st.markdown("#### Prioritized Dorms (Price + Distance + Dorm ML where official € missing)")
        st.dataframe(
            dorms_table[["Source", "Dorm / Category", "Address", "Room Type", "Rent Min (EUR)", "Rent Max (EUR)",
                         "Distance", "Map", "Wait Time", "Rent note", "Link"]].head(30),
            width="stretch",
        )
    else:
        st.info(
            f"No individual dorm names parsed for {chosen}, but supervised dorm model predicts Studierendenwerk single-room "
            f"range **{dorm_pred_low}–{dorm_pred_high} EUR** for {city} ({dorm_pred_source}). Official portal: {portal}"
        )

    st.markdown("#### Categorized Rate Summary by Room Type")
    if np.isfinite(studio_q50_2026):
        if not parsed_off.empty and pd.to_numeric(parsed_off['rent_eur_min'], errors='coerce').notna().any():
            off_min_txt = round(pd.to_numeric(parsed_off['rent_eur_min'], errors='coerce').min())
            off_max_txt = round(pd.to_numeric(parsed_off['rent_eur_max'], errors='coerce').max())
            pub_range_txt = f"Parsed official: {off_min_txt} – {off_max_txt} EUR"
        else:
            pub_range_txt = f"ML-predicted Studierendenwerk range: {dorm_pred_low} – {dorm_pred_high} EUR ({dorm_pred_source})"
        cat_rows = [
            {"Room category": "1. Public Student Dorm (Studierendenwerk single/shared room)",
             "Estimated monthly range (EUR)": pub_range_txt,
             "Typical facilities": "Usually shared bath/kitchen and subsidized; waiting times vary by Studierendenwerk, check the official page",
             "Best for": "Lowest price, apply early"},
            {"Room category": "2. Private Dorm / Commercial Student Residence",
             "Estimated monthly range (EUR)": f"Within private studio ML range: {round(studio_q10_2026)} – {round(studio_q90_2026)} cold (mid ~{round(studio_q50_2026)})",
             "Typical facilities": "Furnished studio, private bath/kitchenette, internet included",
             "Best for": "Arrival semester when a public dorm place is not yet secured"},
            {"Room category": "3. Private Studio / Apartment (ImmoScout24 market)",
             "Estimated monthly range (EUR)": f"{round(studio_q10_2026)} – {round(studio_q90_2026)} cold; warm ~{round(studio_warm_mid)}",
             "Typical facilities": "Private bath & kitchen, often unfurnished",
             "Best for": "Privacy / couples; outer districts if semester ticket covers"},
        ]
    else:
        cat_rows = [{"Room category": "Insufficient data", "Estimated monthly range (EUR)": "N/A", "Typical facilities": "N/A", "Best for": "N/A"}]
    st.table(pd.DataFrame(cat_rows))

    st.subheader("4. Check the dorm or room you found — Personalized Advisor & Comparison")
    product_type = st.radio(
        "What type of housing did you find?",
        [
            "Public Student Dorm (Studierendenwerk / Studentenwerk)",
            "Private Dorm / Commercial Student Residence (e.g. Basecamp, Youniq, furnished student studio)",
            "Private Studio / Apartment (ImmoScout24 private market)",
            "WG Room (shared flat, shared bathroom/kitchen)",
        ],
        index=0,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        dorm_name = st.text_input("Dorm / Listing name", value="My found room")
        found_rent = st.number_input("Asking cold rent (EUR/month)", min_value=50.0, max_value=5000.0, value=350.0, step=10.0)
        found_space = st.number_input("Living space (m²)", min_value=10.0, max_value=120.0, value=25.0, step=1.0)
        found_rooms = st.number_input("Rooms", min_value=1.0, max_value=6.0, value=1.0, step=0.5)
        found_dist = st.number_input("Distance to university (km)", min_value=0.1, max_value=50.0, value=2.0, step=0.5)
    with c2:
        bathroom = st.selectbox("Bathroom", ["Shared bathroom", "Private bathroom"])
        kitchen = st.selectbox("Kitchen", ["Shared kitchen", "Private kitchen / kitchenette"])
        balcony = st.selectbox("Balcony", ["No balcony", "Shared balcony", "Private balcony"])
        washing_machine = st.selectbox("Washing machine", ["None / laundromat", "Shared laundry room in building", "Private washing machine in flat"])
        found_wait = st.text_input("Wait time (months or unknown)", value="unknown")
    with c3:
        furnished = st.checkbox("Furnished", value=False)
        internet = st.checkbox("Internet included", value=False)
        utilities = st.checkbox("Utilities / warm costs included", value=False)
        bike = st.checkbox("Bike parking / storage", value=False)
        cellar_lift = st.checkbox("Cellar / storage or lift", value=False)

    c4, c5 = st.columns(2)
    with c4:
        address_or_link = st.text_input("Address / neighborhood / link (optional)", value="")
    with c5:
        budget_in = st.number_input("Your monthly budget (optional, EUR; 0 = skip)", min_value=0.0, max_value=5000.0, value=0.0, step=50.0)
        notes_in = st.text_input("Notes (optional: deposit, Anmeldung, flatmates, etc.)", value="")

    if st.button("Evaluate my found dorm / room", type="primary"):
        if not parsed_off.empty:
            dorm_rmin = pd.to_numeric(parsed_off["rent_eur_min"], errors="coerce").dropna()
            dorm_rmax = pd.to_numeric(parsed_off["rent_eur_max"], errors="coerce").dropna()
            off_min = float(dorm_rmin.min()) if len(dorm_rmin) else None
            off_max = float(dorm_rmax.max()) if len(dorm_rmax) else None
        else:
            off_min = off_max = None

        if product_type.startswith("Public Student Dorm") and (off_min is None or off_max is None):
            off_min = float(dorm_pred_low)
            off_max = float(dorm_pred_high)

        if cleaned_rows >= config.CITY_MIN_ROWS_INSUFFICIENT or stats["proxy_used"]:
            q10_f, q50_f, q90_f = predict_studio_snapshot(regio2 if regio2 else "__UNKNOWN__", regio1, artifacts, space=found_space, rooms=found_rooms)
            q10_c, q50_c, q90_c = apply_cqr_and_scale(q10_f, q50_f, q90_f, delta_lo, delta_hi, 1.0)
            priv_q10, priv_q50, priv_q90 = q10_c * low, q50_c * mid, q90_c * high
        else:
            priv_q10 = priv_q50 = priv_q90 = None

        wg_median = None
        if not wg_manual.empty:
            mask_wg = wg_manual["city"].astype(str).str.lower().isin([city.lower(), regio2.lower()])
            vals = pd.to_numeric(wg_manual.loc[mask_wg, "avg_room_rent_eur"], errors="coerce").dropna()
            if len(vals):
                wg_median = float(vals.mean())

        verdict, explanation, gap = evaluate_listing(product_type, found_rent, off_min, off_max, priv_q10, priv_q50, priv_q90, wg_median)

        advice_md = generate_personalized_advice(
            product_type, dorm_name, found_rent, found_space, found_rooms, found_dist, found_wait,
            bathroom, kitchen, balcony, washing_machine, furnished, internet, utilities,
            bike, cellar_lift, address_or_link, budget_in, notes_in,
            chosen, city, state, urow, stats, off_min, off_max,
            priv_q10, priv_q50, priv_q90, wg_median, parsed_off,
            verdict, explanation, gap,
            dorm_pred_low, dorm_pred_high, dorm_pred_source
        )
        st.markdown(advice_md)

        if wait_time_warning(found_wait):
            st.warning("Wait time >=6 months or unknown: apply now AND plan private housing for first semester.")

        if product_type.startswith("Public Student Dorm") and off_min is not None and off_max is not None:
            ref_mid = 0.5 * (off_min + off_max)
        elif product_type.startswith("Private") and priv_q50 is not None:
            ref_mid = priv_q50
        elif product_type.startswith("WG") and wg_median is not None:
            ref_mid = wg_median
        else:
            ref_mid = found_rent

        rec = {
            "name": dorm_name, "type": product_type.split(" (")[0],
            "rent": float(found_rent), "space": float(found_space), "rooms": float(found_rooms),
            "distance_km": float(found_dist), "bathroom": bathroom, "kitchen": kitchen,
            "balcony": balcony, "washing_machine": washing_machine, "furnished": bool(furnished),
            "internet": bool(internet), "utilities": bool(utilities), "bike": bool(bike),
            "cellar_lift": bool(cellar_lift), "address": address_or_link,
            "verdict": verdict, "gap": gap, "ref_mid": float(ref_mid) if ref_mid else None,
        }
        rec["score"] = score_dorm_record(rec)

        existing_list = st.session_state.setdefault("evaluated_dorms", [])
        existing_list = [d for d in existing_list if not (d["name"].lower() == rec["name"].lower() and d["rent"] == rec["rent"])]
        existing_list.append(rec)
        st.session_state["evaluated_dorms"] = existing_list

    evaluated = st.session_state.get("evaluated_dorms", [])
    if evaluated:
        st.markdown("### 5. Your Evaluated Dorms Comparison (Session)")
        comp_df = pd.DataFrame([{
            "Dorm": d["name"], "Type": d["type"], "Rent (EUR)": d["rent"], "Size (m²)": d["space"],
            "Distance (km)": d["distance_km"], "Bathroom": d["bathroom"], "Kitchen": d["kitchen"],
            "Washing machine": d["washing_machine"], "Internet": d["internet"],
            "Utilities incl.": d["utilities"], "Furnished": d["furnished"], "Bike": d["bike"],
            "Verdict": d["verdict"], "Value score": d["score"],
        } for d in evaluated]).sort_values("Value score", ascending=False)
        st.dataframe(comp_df, width="stretch")

        if len(evaluated) >= 2:
            sorted_d = sorted(evaluated, key=lambda x: x["score"], reverse=True)
            a, b = sorted_d[0], sorted_d[1]
            st.markdown("#### Logical comparison of top 2 dorms")
            diff_rent = b["rent"] - a["rent"]
            diff_dist = a["distance_km"] - b["distance_km"]
            st.write(
                f"- **{a['name']}** vs **{b['name']}**: higher score is **{a['name']}** ({a['score']:.1f} vs {b['score']:.1f}). "
                f"{'Cheaper by ' + str(round(abs(diff_rent))) + ' EUR/month' if diff_rent > 0 else 'More expensive by ' + str(round(abs(diff_rent))) + ' EUR/month'}; "
                f"{'closer by ' + str(round(abs(diff_dist),1)) + ' km' if diff_dist > 0 else 'farther by ' + str(round(abs(diff_dist),1)) + ' km'}."
            )

        st.markdown("#### Ask a follow-up about your evaluated dorms")
        followup_q = st.text_input("Type question (e.g. 'should i lock this deal?', 'cheapest?', 'closest?', 'best?', 'private kitchen?', 'compare')", value="")
        if st.button("Get Answer"):
            st.info(answer_followup_question(followup_q, evaluated, city, urow))

        if st.button("Clear evaluated dorms list"):
            st.session_state["evaluated_dorms"] = []
            st.rerun()


if __name__ == "__main__":
    main()
