# SmartRent Germany — Student Housing Price ML & Dorm Advisor

SmartRent Germany estimates fair rent for German apartments/studios from listing features and helps students compare:
1. **Private rental market (supervised ML)**: calibrated rent range (10–90%) and deal score (`cheap / fair / overpriced`) from a trained XGBoost quantile model.
2. **Student housing layer (official + OSM)**: 60 QS universities with addresses, Studierendenwerk portals, parsed official dorm names/ranges where available, OSM mapped dorm buildings, and ML-predicted Studierendenwerk dorm range where official € is not exposed.
3. **Personalized advisor app (Streamlit)**: evaluates a found dorm/room by type (Public Student Dorm / Private Dorm / Private Studio / WG), facilities, distance, wait time, locality/transport checklist, multi-dorm comparison and follow-up Q&A.

---

## 1. Data

### Primary dataset (Kaggle ImmoScout24 Germany rental offers)
- File: `datasets/immo_data.csv/immo_data.csv`
- Raw: 268,850 rows × 49 cols; cleaned: **258,980 rows**
- Four snapshots only: `Sep18`, `May19`, `Oct19`, `Feb20` (pre-COVID, 2018–2020 rents)
- Target: `baseRent` (cold rent), modeled as `log(baseRent)`
- Excluded leaks/IDs: `totalRent`, `baseRentRange`, `livingSpaceRange`, `noRoomsRange`, `pricetrend`, `scoutId`, `street*`, `houseNumber`, `serviceCharge`, `heatingCosts`, `telekom*`, `geo_plz` (split only)

> Kaggle data is not committed to this repo due to size/license; download it from Kaggle and place at the path above before running training scripts.

### External data (committed as small CSVs/JSON)
- **Eurostat HICP** `prc_hicp_minr` (ECOICOP v2; `prc_hicp_midx` frozen at 2025-12): Germany `DE`, monthly `I15` (2015=100), rent `CP041`, overall `TOTAL`
- **Weighted snapshot references**: rent index `106.4185`, overall HICP `105.7678`
- **2026 scenario range**: low `1.1405`, midpoint `1.2178`, high `1.2951`
- **Studierendenwerk official portals**: parsed HTML/PDF for dorm names/ranges where available (`datasets/external/dorms_official.csv`)
- **OpenStreetMap**: dorm buildings, supermarkets, bike parking, transit stops (`datasets/external/osm_dorms.csv`); data © OpenStreetMap contributors (ODbL)
- **WG room manual table**: `datasets/external/city_student_rents_manual.csv` (template; add WG-Gesucht public city figures with source URL + date)
- **Transport manual**: `datasets/external/transport.csv` (template)

---

## 2. Method (Supervised Learning Only)

- Task: **supervised regression** predicting `log(baseRent)` from apartment features and location.
- Splits (5-fold `GroupKFold` for tuning, fixed seed 42):
  1. **Postcode group split** (`geo_plz`) — unseen areas
  2. **City group split** (`regio2`) — unseen cities
  3. **Forward-time split** — train Sep18+May19+Oct19 → test Feb20
- Feature sets:
  - `F0`: numeric + booleans + missing indicators + state/city dummies
  - `F1`: F0 + new categoricals (`condition`, `interiorQual`, `typeOfFlat`, `heatingType`)
  - `F2a`: F1 + smoothed hierarchical OOF target encoding for city/district (`regio2`/`regio3`), keeping city dummies
  - `F2b`: F2a without city dummies
- Validation: 5-fold GroupKFold by postcode on train only; test never used for tuning.
- Metrics: **MAE in euros** after back-transforming `exp(pred_log)`, MAPE, paired cluster bootstrap (postcodes) CIs.

---

## 3. Verified Results (Postcode Split, 54,003 test rows)

| Model | All MAE (EUR) | Studio MAE (EUR) | Notes |
|---|---:|---:|---|
| Baseline `city_median_rpm2_x_size` | 129.27 | 103.78 | baseline to beat |
| Linear F0 (from-scratch NumPy) | 119.49 | 81.89 | `solve` vs `lstsq` vs sklearn agree ~3e-13; `cond(XᵀX)=928` |
| Linear F2a (+ cat + OOF target enc.) | 106.75 | 75.24 | OOF leakage demo: train/test gap 0.05 € vs naive 18.22 € |
| XGBoost F0 | 103.23 | 68.89 | same features as Linear F0 |
| XGBoost F1 (+ categoricals) | 96.48 | 64.45 | |
| **XGBoost F2a** | **89.23** | **62.38** | tuned depth=10, mcw=10, lr=0.05, n_est=470 |
| XGBoost + TF-IDF text ablation | 86.96 | 58.44 | helps ~2.4–4 €; deployed without text (top words were agency boilerplate) |
| PyTorch MLP (Stage 8, RTX 4050 CUDA) | 102.28 | 68.80 | 256→128→64→1, BatchNorm, Dropout, AdamW; trees beat MLP on tabular |

- Paired cluster bootstrap on postcode: **XGBoost F2a − baseline = −40.04 EUR** (95% CI −44.87 to −35.66, excludes 0); studios −41.40 EUR.
- Train vs test MAE for XGBoost F2a: **64.42 vs 89.23 EUR**.
- 5-seed city split: F1 and F2a statistically tied on unseen cities (paired CI includes 0).
- Quantile XGBoost q10/q50/q90 + **Conformalized Quantile Regression (CQR)**:
  - Postcode: `delta_lo=3.05 EUR`, `delta_hi=28.76 EUR`, 10–90 coverage **73.45% → 79.32%** (test never used for calibration)
  - Forward-time: `delta_lo=5.13 EUR`, `delta_hi=14.32 EUR`, coverage **76.25% → 80.74%**
- Pinball loss from scratch (τ=0.5): `0.07524` vs sklearn QuantileRegressor `0.07560` vs XGBoost quantile `0.06599`.

---

## 4. Dorm Data & Price Interpretation

- Kaggle data contains **only private-market listings**, not Studentenwerk dorms or WG rooms.
- Therefore dorm/WG are separate products:
  - **Public Student Dorm (Studierendenwerk)**: official parsed ranges where available (e.g. Berlin 173–225 EUR, Hamburg 310–499 EUR); if official € not parsed for a university (e.g. RWTH Aachen, Augsburg), app shows **ML-predicted dorm range** from supervised dorm model (`models/dorm_rent_model.json`, MAE ~92 EUR) + official portal link.
  - **Private Dorm / Commercial Student Residence** and **Private Studio**: compared against calibrated ML private studio range (`q10–q90`).
  - **WG Room**: compared against manual WG table if filled; otherwise honest `NO LABEL (WG benchmark not entered)`.
- Final full-train q10/q50/q90 models have **no honest test score**; all accuracy numbers above come from split-trained models.
- Predicted euros are calibrated estimates for 2026 scenario range, not legal/fixed prices.

---

## 5. Project Structure
ml_project/
├── config.py
├── locator.py
├── cleaning.py
├── features.py
├── baselines.py
├── linear_models.py
├── stage4b.py
├── xgboost_models.py
├── stage5b_checks.py
├── text_ablation.py
├── quantiles_dealscore.py
├── stage8_mlp.py
├── stage9a_calibration.py
├── stage9c0_build_universities.py
├── fetch_all_60_automated.py
├── clean_geocode_dorms.py
├── train_dorm_model.py
├── fix_zero_osm.py
├── app.py
├── test_stage9b.py
├── test_stage9c.py
├── test_stage9d_deal.py
├── requirements.txt
├── models/
│ ├── final_xgb_F2a_q10.json
│ ├── final_xgb_F2a_q50.json
│ ├── final_xgb_F2a_q90.json
│ ├── final_feature_encoder.json
│ ├── final_categorical_encoder.json
│ ├── final_target_encoding_tables.json
│ ├── final_feature_list.json
│ ├── final_model_metadata_and_calibration.json
│ ├── city_lookup.json
│ └── dorm_rent_model.json
├── datasets/
│ └── external/
│ ├── universities_60.csv
│ ├── osm_dorms.csv
│ ├── dorms_official.csv
│ ├── city_student_rents_manual.csv
│ ├── transport.csv
│ ├── eurostat_rent_index_de.csv
│ ├── eurostat_cpi_overall_de.csv
│ └── calibration_ratios.csv
└── reports/


---

## 6. How to Run

```powershell
cd "D:\dont delete ujjwal\ml_project"
python -m pip install -r requirements.txt

# 1. Data cleaning
python cleaning.py

# 2. Features & baselines
python features.py
python baselines.py

# 3. Linear maths showcase & XGBoost
python linear_models.py
python stage4b.py
python xgboost_models.py
python stage5b_checks.py

# 4. Text ablation & quantiles
python text_ablation.py
python quantiles_dealscore.py

# 5. Optional PyTorch MLP (needs torch)
python stage8_mlp.py

# 6. Calibration + final quantile models
python stage9a_calibration.py

# 7. University/dorm data
python stage9c0_build_universities.py
python fetch_all_60_automated.py --skip-overpass
python clean_geocode_dorms.py
python train_dorm_model.py

# 8. Tests
python test_stage9d_deal.py
python audit_stage9c.py

# 9. Run app
streamlit run app.py