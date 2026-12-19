# train_dorm_model.py
# WHY: Fixed dorm-rent model:
# - Excludes navigation/portal garbage rows
# - Standardizes features before Ridge so log(private_q50) slope is NOT shrunk
# - Saves x_mean/x_std and standardized Ridge weights
# - Keeps state_ratios + room_ratios as robust fallback/fallback blend
# - Computes honest MAE in EUR on official numeric dorm rows

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import config
from clean_geocode_dorms import clean_dorm_name_and_address


def main():
    dorms = pd.read_csv(config.OFFICIAL_DORMS_CSV, dtype=str).fillna("")
    unis = pd.read_csv(config.UNIVERSITIES_60_CSV, dtype=str).fillna("")
    lookup = json.loads(Path(config.CITY_LOOKUP_JSON).read_text(encoding="utf-8"))

    meta = json.loads(Path(config.FINAL_MODEL_METADATA_JSON).read_text(encoding="utf-8"))
    q50_model = xgb.XGBRegressor()
    q50_model.load_model(meta["model_files"]["q50"])
    fe = json.loads((config.MODELS_DIR / "final_feature_encoder.json").read_text(encoding="utf-8"))
    ce = json.loads((config.MODELS_DIR / "final_categorical_encoder.json").read_text(encoding="utf-8"))
    te = json.loads((config.MODELS_DIR / "final_target_encoding_tables.json").read_text(encoding="utf-8"))
    fl = json.loads((config.MODELS_DIR / "final_feature_list.json").read_text(encoding="utf-8"))
    feature_cols = fl["feature_columns"]

    uni_map = {
        str(r["university"]).strip(): (str(r.get("regio1", "")).strip(), str(r.get("regio2", "")).strip())
        for _, r in unis.iterrows()
    }

    def city_private_q50(regio2: str, regio1: str) -> float:
        row = {
            "livingSpace": 25.0, "noRooms": 1.0,
            "yearConstructed": np.nan, "floor": np.nan, "numberOfFloors": np.nan, "picturecount": np.nan,
            "balcony": 0, "hasKitchen": 1, "lift": 0, "garden": 0, "cellar": 0, "newlyConst": 0,
            "condition": "__MISSING__", "interiorQual": "__MISSING__",
            "typeOfFlat": "__MISSING__", "heatingType": "__MISSING__",
            "regio1": regio1, "regio2": regio2, "regio3": np.nan,
        }
        df = pd.DataFrame([row])
        df["yearConstructed"] = pd.to_numeric(df["yearConstructed"], errors="coerce")
        df["log_livingSpace"] = np.log(df["livingSpace"])
        for ind in fe["missing_indicator_cols_"]:
            base = ind.replace("_missing", "")
            if base not in df.columns:
                df[base] = np.nan
            df[ind] = df[base].isna().astype(int)
        for col in fe["numeric_cols_"]:
            med = float(fe["numeric_medians_"].get(col, 0.0))
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)
        for col in fe["boolean_cols_"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
        new_cols = {}
        for st in fe["states_"]:
            new_cols[f"state_{st}"] = (df["regio1"] == st).astype(int).to_numpy()
        is_top = df["regio2"].isin(fe["top_cities_"])
        for c in fe["top_cities_"]:
            new_cols[f"city_{c}"] = (df["regio2"] == c).astype(int).to_numpy()
        new_cols["city_other_city"] = (~is_top).astype(int).to_numpy()
        safe = lambda t: str(t).replace(" ", "_").replace("-", "_").replace("/", "_")
        for col in ce["cols_"]:
            cats = ce["categories_"].get(col, [])
            ref = ce["reference_"].get(col, None)
            s = df[col].astype(object).where(df[col].notna(), config.CAT_MISSING).astype(str)
            known = set(cats) | ({str(ref)} if ref is not None else set())
            mapped = s.where(s.isin(known), config.CAT_OTHER)
            for cat in cats:
                new_cols[f"cat_{col}_{safe(cat)}"] = (mapped == cat).astype(int).to_numpy()
        national = float(te["national_mean"])
        state_vals = df["regio1"].astype(str).map(te["state_enc"]).fillna(national)
        city_vals = df["regio2"].astype(str).map(te["city_enc"]).fillna(state_vals)
        new_cols["city_enc"] = city_vals.astype(float).to_numpy()
        new_cols["district_enc"] = city_vals.astype(float).to_numpy()
        new_cols["log_city_n"] = np.log1p(df["regio2"].astype(str).map(te["city_count"]).fillna(0.0).astype(float)).to_numpy()
        new_cols["log_district_n"] = np.log1p(0.0)
        combined = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        for col in feature_cols:
            if col not in combined.columns:
                combined[col] = 0.0
        X = combined[feature_cols].astype(float).to_numpy(dtype=np.float32)
        return float(np.exp(q50_model.predict(X)[0]))

    train_rows = []
    for _, r in dorms.iterrows():
        raw_name = str(r.get("dorm_name", ""))
        clean_name, _ = clean_dorm_name_and_address(raw_name)
        if not clean_name:
            continue
        if any(bad in clean_name.lower() for bad in ["portal", "übersicht", "uebersicht", "kontakt", "wohnheim-portal"]):
            continue

        rmin = pd.to_numeric(r.get("rent_eur_min", ""), errors="coerce")
        rmax = pd.to_numeric(r.get("rent_eur_max", ""), errors="coerce")
        if not np.isfinite(rmin) or not np.isfinite(rmax):
            continue
        if rmin < 100 or rmax > 1500 or rmax <= rmin:
            continue

        uni = str(r.get("university", "")).strip()
        regio1, regio2 = uni_map.get(uni, ("", ""))
        if not regio2:
            city_str = str(r.get("city", "")).strip()
            for k in lookup:
                if city_str.lower() in k.lower():
                    regio2 = k
                    regio1 = lookup[k].get("regio1", "")
                    break
        priv_q50 = city_private_q50(regio2, regio1) if regio2 else 600.0
        if priv_q50 < 150:
            priv_q50 = 600.0

        rmid = 0.5 * (rmin + rmax)
        spread_ratio = (rmax - rmin) / (2.0 * rmid) if rmid > 0 else 0.30
        rt = str(r.get("room_type", "")).lower()
        is_indep = 1.0 if any(k in rt for k in ["one_room", "apartment", "studio"]) else 0.0
        is_single = 1.0 - is_indep
        ratio = rmid / priv_q50

        # Reject crazy ratios from bad page-level ranges
        if ratio < 0.15 or ratio > 1.25:
            continue

        train_rows.append({
            "uni": uni, "regio1": regio1, "regio2": regio2,
            "rmin": float(rmin), "rmax": float(rmax), "rmid": float(rmid),
            "priv_q50": float(priv_q50), "ratio": float(ratio),
            "spread_ratio": float(spread_ratio),
            "is_single": is_single, "is_indep": is_indep,
        })

    df_tr = pd.DataFrame(train_rows)
    global_ratio = 0.62
    global_spread = 0.30
    state_ratios = {}
    room_ratio = {"single": 0.62, "indep": 0.78}
    ridge = {"use": False, "weights": [], "x_mean": [], "x_std": [], "mae_eur": None, "rmse_eur": None}

    if len(df_tr) >= 10:
        df_tr["ratio"] = df_tr["ratio"].clip(0.20, 1.15)
        df_tr["rmid"] = df_tr["rmid"].clip(80, 1500)
        global_ratio = float(df_tr["ratio"].median())
        global_spread = float(df_tr["spread_ratio"].median())
        single_df = df_tr[df_tr["is_single"] > 0.5]
        indep_df = df_tr[df_tr["is_indep"] > 0.5]
        if len(single_df) >= 3:
            room_ratio["single"] = float(single_df["ratio"].median())
        if len(indep_df) >= 3:
            room_ratio["indep"] = float(indep_df["ratio"].median())
        for st, grp in df_tr.groupby("regio1"):
            if st and len(grp) >= 2:
                state_ratios[st] = float(grp["ratio"].median())

        # Standardized Ridge on log(rmid) with log(priv_q50), is_single, is_indep
        log_priv = np.log(df_tr["priv_q50"].clip(50, 3000).to_numpy(dtype=float))
        X_raw = np.column_stack([log_priv, df_tr["is_single"].to_numpy(), df_tr["is_indep"].to_numpy()])
        x_mean = X_raw.mean(axis=0)
        x_std = X_raw.std(axis=0)
        x_std = np.where(x_std > 1e-6, x_std, 1.0)
        X = (X_raw - x_mean) / x_std
        X = np.column_stack([np.ones(len(X)), X])
        y = np.log(df_tr["rmid"].to_numpy(dtype=float))

        lam = 0.1
        P = np.eye(X.shape[1]) * lam
        P[0, 0] = 0.0
        w = np.linalg.solve(X.T @ X + P, X.T @ y)
        pred = np.exp(X @ w)
        mae = float(np.mean(np.abs(pred - df_tr["rmid"].to_numpy())))
        rmse = float(np.sqrt(np.mean((pred - df_tr["rmid"].to_numpy()) ** 2)))
        ridge = {
            "use": True,
            "weights": w.tolist(),
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "mae_eur": round(mae, 2),
            "rmse_eur": round(rmse, 2),
        }
        print(f"[dorm-model] standardized Ridge on {len(df_tr)} rows: MAE={mae:.2f} EUR, RMSE={rmse:.2f} EUR")
        print(f"[dorm-model] weights={w.tolist()}")
        print(f"[dorm-model] state_ratios={ {k: round(v,3) for k,v in state_ratios.items()} }")
    else:
        print(f"[warn] only {len(df_tr)} numeric dorm rows; using ratio fallback only")

    payload = {
        "global_ratio": round(global_ratio, 4),
        "room_ratio": {k: round(v, 4) for k, v in room_ratio.items()},
        "state_ratios": {k: round(v, 4) for k, v in state_ratios.items()},
        "global_spread_ratio": round(global_spread, 4),
        "ridge": ridge,
        "n_numeric_dorm_rows": int(len(df_tr)),
        "note": "Supervised dorm-rent model combining parsed Studierendenwerk ranges with city private-studio ML benchmark.",
    }
    out_path = config.MODELS_DIR / "dorm_rent_model.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[save] {out_path}")


if __name__ == "__main__":
    main()