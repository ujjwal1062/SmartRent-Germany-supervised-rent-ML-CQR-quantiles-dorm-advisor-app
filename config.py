# config.py
# WHY: relative paths so the repo runs on any machine / Streamlit Cloud.
# Existing project structure is preserved (ml_project/datasets).

import os
from pathlib import Path

# --- PATHS (portable) ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = PROJECT_ROOT / "datasets"
DATASET_FILENAME = "immo_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
DECISIONS_FILE = PROJECT_ROOT / "docs" / "decisions.md"

# WHY: old dashboard raw data is only needed for stage9c0_build_universities.py.
# Use env override if available, otherwise relative sibling path.
OLD_DASHBOARD_RAW_DIR = Path(
    os.environ.get(
        "OLD_DASHBOARD_RAW_DIR",
        str(PROJECT_ROOT.parent / "germany_admit_ai_helper" / "data" / "raw"),
    )
)

# --- TARGET / CLEANING ---
TARGET_COL = "baseRent"
RENT_MIN = 50.0
RENT_MAX = 10000.0
LIVING_SPACE_MIN = 10.0
LIVING_SPACE_MAX = 500.0
RENT_PER_M2_MIN = 2.0
RENT_PER_M2_MAX = 100.0
ROOMS_MIN = 1
ROOMS_MAX = 20

DEDUP_KEY_COLS = [
    "regio1", "regio2", "street", "houseNumber",
    "livingSpace", "noRooms", "baseRent",
]
SNAPSHOT_COL = "date"
SNAPSHOT_ORDER = {"Sep18": 0, "May19": 1, "Oct19": 2, "Feb20": 3}

STUDIO_ROOMS = 1
STUDIO_SPACE_MIN = 15.0
STUDIO_SPACE_MAX = 50.0

NUMERIC_FEATURES = [
    "livingSpace", "noRooms", "yearConstructed", "floor",
    "numberOfFloors", "picturecount",
]
BOOLEAN_FEATURES = [
    "balcony", "hasKitchen", "lift", "garden", "cellar", "newlyConst",
]
EXCLUDED_COLUMNS = [
    "totalRent", "baseRentRange", "livingSpaceRange", "noRoomsRange",
    "pricetrend", "scoutId", "street", "streetPlain", "houseNumber",
    "serviceCharge", "heatingCosts",
]
EXCLUDED_PREFIXES = ["telekom"]

RANDOM_SEED = 42
CITY_MIN_ROWS_INSUFFICIENT = 100
CITY_MIN_ROWS_LOW_CONFIDENCE = 300

# --- EXTERNAL / CACHE ---
EXTERNAL_DIR = DATASETS_ROOT / "external"
EXTERNAL_RAW_DIR = EXTERNAL_DIR / "raw"
STUDENTENWERK_CACHE_DIR = EXTERNAL_DIR / "studierendenwerk_cache"
CITY_CENTER_CACHE_JSON = EXTERNAL_DIR / "city_centers_cache.json"
OVERLAP_CACHE_JSON = EXTERNAL_DIR / "overpass_city_cache.json"
USER_AGENT = os.environ.get(
    "SMARTRENT_USER_AGENT",
    "SmartRentStudentProject/1.0 (student research; contact: replace_me@example.com)",
)
REQUEST_TIMEOUT = 30
REQUEST_DELAY_SECONDS = 1.2

EUROSTAT_DATASET = "prc_hicp_minr"
EUROSTAT_COICOP_DIM = "coicop18"
EUROSTAT_FREQ_MONTHLY = "M"
EUROSTAT_GEO_DE = "DE"
EUROSTAT_UNIT_INDEX_2015 = "I15"
EUROSTAT_COICOP_RENT = "CP041"
EUROSTAT_COICOP_CPI = "TOTAL"

SNAPSHOT_TO_MONTH = {
    "Sep18": "2018-09",
    "May19": "2019-05",
    "Oct19": "2019-10",
    "Feb20": "2020-02",
}

WG_GESUCHT_URLS = [
    "https://www.wg-gesucht.de/en/presse/student-housing-costs/summer-semester-2026",
    "https://www.wg-gesucht.de/en/presse/student-housing-costs/winter-semester-2024-2025",
]
WG_GESUCHT_ROBOTS_URL = "https://www.wg-gesucht.de/robots.txt"

# --- STAGE 2–8 CONSTANTS ---
YEAR_CONSTRUCTED_MIN = 1800
YEAR_CONSTRUCTED_MAX = 2026
TOP_CITY_MIN_TRAIN_ROWS = 300
TEST_SIZE = 0.2
N_FOLDS = 5

GD_SEED = 42
GD_EPOCHS = 500
GD_SWEEP_EPOCHS = 150
RIDGE_LAMBDAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
BOOTSTRAP_N = 500
BOOTSTRAP_SEED = 42

CITY_SPLIT_SEEDS = [42, 43, 44, 45, 46]
NEW_CATEGORICALS = ["condition", "interiorQual", "typeOfFlat", "heatingType"]
CAT_MIN_TRAIN_ROWS = 200
CAT_MISSING = "__MISSING__"
CAT_OTHER = "__OTHER__"
TARGET_ENCODING_K_GRID = [10.0, 20.0, 50.0]
GD_WEIGHT_PLOT_ITERS = 20000
CLUSTER_BOOTSTRAP_N = 500

XGB_TREE_METHOD = "hist"
XGB_MAX_DEPTH_GRID = [6, 8]
XGB_LR_GRID = [0.05, 0.1]
XGB_N_ESTIMATORS_MAX = 1500
XGB_EARLY_STOPPING_ROUNDS = 50
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_MIN_CHILD_WEIGHT = 5.0
XGB_REG_LAMBDA = 1.0
XGB_RANDOM_STATE = 42
XGB_N_JOBS = -1
XGB_FEATURE_IMPORTANCE_TOP_N = 25

XGB5B_MAX_DEPTH_GRID = [8, 10, 12]
XGB5B_MIN_CHILD_WEIGHT_GRID = [1, 10]
XGB5B_LEARNING_RATE = 0.05
XGB5B_N_ESTIMATORS_MAX = 1000
XGB5B_EARLY_STOPPING_ROUNDS = 40

PAIRED_BOOTSTRAP_N = 1000
PERM_SAMPLE_N = 20000
PERM_SEED = 42

TEXT_COLUMN = "description"
TEXT_TFIDF_MAX_FEATURES = 1000
TEXT_TFIDF_MIN_DF = 5
TEXT_TFIDF_MAX_DF = 0.5
TEXT_TFIDF_NGRAM_RANGE = (1, 2)

GERMAN_STOPWORDS = tuple(sorted({
    "aber", "alle", "allem", "allen", "aller", "alles", "als", "also",
    "am", "an", "ander", "andere", "anderem", "anderen", "anderer",
    "anderes", "anderm", "andern", "anderr", "anders", "auch", "auf",
    "aus", "bei", "bin", "bis", "bist", "da", "damit", "dann", "der",
    "den", "des", "dem", "die", "das", "daß", "derselbe", "derselben",
    "denselben", "desselben", "demselben", "dieselbe", "dieselben",
    "dasselbe", "dazu", "dein", "deine", "deinem", "deinen", "deiner",
    "deines", "denn", "derer", "dessen", "dich", "dir", "du", "dies",
    "diese", "diesem", "diesen", "dieser", "dieses", "doch", "dort",
    "durch", "ein", "eine", "einem", "einen", "einer", "eines", "einig",
    "einige", "einigem", "einigen", "einiger", "einiges", "einmal", "er",
    "ihn", "ihm", "es", "etwas", "euer", "eure", "eurem", "euren", "eurer",
    "eures", "für", "gegen", "gewesen", "hab", "habe", "haben", "hat",
    "hatte", "hatten", "hier", "hin", "hinter", "ich", "mich", "mir", "ihr",
    "ihre", "ihrem", "ihren", "ihrer", "ihres", "euch", "im", "in", "indem",
    "ins", "ist", "jede", "jedem", "jeden", "jeder", "jedes", "jene",
    "jenem", "jenen", "jener", "jenes", "jetzt", "kann", "kein", "keine",
    "keinem", "keinen", "keiner", "keines", "können", "könnte", "machen",
    "man", "manche", "manchem", "manchen", "mancher", "manches", "mein",
    "meine", "meinem", "meinen", "meiner", "meines", "mit", "muss", "musste",
    "nach", "nicht", "nichts", "noch", "nun", "nur", "ob", "oder", "ohne",
    "sehr", "sein", "seine", "seinem", "seinen", "seiner", "seines", "selbst",
    "sich", "sie", "ihnen", "sind", "so", "solche", "solchem", "solchen",
    "solcher", "solches", "soll", "sollte", "sondern", "sonst", "über",
    "um", "und", "uns", "unse", "unsem", "unsen", "unser", "unses", "unter",
    "viel", "vom", "von", "vor", "während", "war", "waren", "warst", "was",
    "weg", "weil", "weiter", "welche", "welchem", "welchen", "welcher",
    "welches", "wenn", "werde", "werden", "wie", "wieder", "will", "wir",
    "wird", "wirst", "wo", "wollen", "wollte", "würde", "würden", "zu",
    "zum", "zur", "zwar", "zwischen",
}))

QUANTILES = [0.1, 0.5, 0.9]
QGD_EPOCHS = 120
QGD_LR = 0.05
Q_SKLEARN_SAMPLE_N = 15000
Q_SOLVER_SEED = 42

MLP_HIDDEN_DIMS = [256, 128, 64]
MLP_DROPOUT = 0.15
MLP_BATCH_SIZE = 2048
MLP_EPOCHS = 35
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4
MLP_PATIENCE = 5
MLP_VAL_FRACTION = 0.1
MLP_SEED = 42

CONFORMAL_CALIB_FRACTION = 0.20
CONFORMAL_ALPHA_LO = 0.10
CONFORMAL_ALPHA_HI = 0.10
MARKET_ANCHOR_SHRINK_M = 3.0
MARKET_SIM_SHIFTS = [1.00, 1.15, 1.30]
MARKET_SIM_K_GRID = [1, 3, 5, 10]
MARKET_SIM_REPEATS = 200
MARKET_SIM_MIN_CITY_ROWS = 300
MARKET_SIM_SEED = 42

FINAL_MODEL_XGB_PARAMS = {
    "max_depth": 10,
    "min_child_weight": 10,
    "learning_rate": 0.05,
    "n_estimators": 470,
}
FINAL_MODEL_TARGET_K = 10.0

TARGET_CITIES = [
    "Saarbrücken", "Kaiserslautern", "Darmstadt", "Aachen",
    "Berlin", "Bremen", "Hamburg", "Ulm",
]
PRIORITY_CITIES_FOR_MANUAL_ENTRY = ["Saarbrücken", "Kaiserslautern", "Darmstadt"]
CITY_REGIO2_MAP = {
    "Saarbrücken": "Stadtverband_Saarbrücken_Kreis",
    "Kaiserslautern": "Kaiserslautern",
    "Darmstadt": "Darmstadt",
    "Aachen": "Aachen",
    "Berlin": "Berlin",
    "Bremen": "Bremen",
    "Hamburg": "Hamburg",
    "Ulm": "Ulm",
    "Landau": "Landau_in_der_Pfalz",
    "Freiberg": "Freiberg",
    "Gießen": "Gießen_Kreis",
}

CITY_NAME_ALIASES = {
    "munich": "München", "muenchen": "München", "münchen": "München",
    "cologne": "Köln", "koeln": "Köln", "köln": "Köln",
    "nuremberg": "Nürnberg", "nuernberg": "Nürnberg", "nürnberg": "Nürnberg",
    "hanover": "Hannover", "hannover": "Hannover",
    "brunswick": "Braunschweig", "braunschweig": "Braunschweig",
    "dusseldorf": "Düsseldorf", "duesseldorf": "Düsseldorf", "düsseldorf": "Düsseldorf",
    "munster": "Münster", "muenster": "Münster", "münster": "Münster",
    "gottingen": "Göttingen_Kreis", "goettingen": "Göttingen_Kreis", "göttingen": "Göttingen_Kreis",
    "tubingen": "Tübingen_Kreis", "tuebingen": "Tübingen_Kreis", "tübingen": "Tübingen_Kreis",
    "wurzburg": "Würzburg", "wuerzburg": "Würzburg", "würzburg": "Würzburg",
    "lubeck": "Lübeck", "luebeck": "Lübeck", "lübeck": "Lübeck",
    "constance": "Konstanz", "konstanz": "Konstanz",
    "freiburg": "Freiburg_im_Breisgau", "freiburg im breisgau": "Freiburg_im_Breisgau",
    "freiberg": "Freiberg",
    "giessen": "Gießen_Kreis", "glessen": "Gießen_Kreis",
    "aachen": "Aachen", "berlin": "Berlin", "bremen": "Bremen", "hamburg": "Hamburg",
    "heidelberg": "Heidelberg", "karlsruhe": "Karlsruhe", "stuttgart": "Stuttgart",
    "dresden": "Dresden", "leipzig": "Leipzig", "chemnitz": "Chemnitz",
    "bonn": "Bonn", "kiel": "Kiel", "mainz": "Mainz", "trier": "Trier",
    "kassel": "Kassel", "paderborn": "Paderborn_Kreis", "siegen": "Siegen_Wittgenstein_Kreis",
    "passau": "Passau", "augsburg": "Augsburg", "regensburg": "Regensburg",
    "wiesbaden": "Wiesbaden", "mannheim": "Mannheim", "bochum": "Bochum",
    "dortmund": "Dortmund", "duisburg": "Duisburg", "essen": "Essen",
    "bielefeld": "Bielefeld", "halle": "Halle_Saale", "jena": "Jena",
    "erfurt": "Erfurt", "weimar": "Weimar", "rostock": "Rostock",
    "potsdam": "Potsdam", "magdeburg": "Magdeburg", "bayreuth": "Bayreuth",
    "bamberg": "Bamberg", "marburg": "Marburg_Biedenkopf_Kreis",
    "ulm": "Ulm", "darmstadt": "Darmstadt", "kaiserslautern": "Kaiserslautern",
    "saarbrücken": "Stadtverband_Saarbrücken_Kreis",
    "saarbrucken": "Stadtverband_Saarbrücken_Kreis",
    "saarbruecken": "Stadtverband_Saarbrücken_Kreis",
    "landau": "Landau_in_der_Pfalz",
}

# --- DATA FILES ---
UNIVERSITIES_CSV = EXTERNAL_DIR / "universities.csv"
UNIVERSITIES_60_CSV = EXTERNAL_DIR / "universities_60.csv"
OSM_DORMS_CSV = EXTERNAL_DIR / "osm_dorms.csv"
OFFICIAL_DORMS_CSV = EXTERNAL_DIR / "dorms_official.csv"
DORMS_CSV = EXTERNAL_DIR / "dorms.csv"
TRANSPORT_CSV = EXTERNAL_DIR / "transport.csv"
COMMUTER_OPTIONS_CSV = EXTERNAL_DIR / "commuter_options.csv"
WG_MANUAL_CSV = EXTERNAL_DIR / "city_student_rents_manual.csv"
DORM_MANUAL_CSV = EXTERNAL_DIR / "city_dorm_table_manual.csv"
TRANSPORT_MANUAL_CSV = EXTERNAL_DIR / "city_transport_manual.csv"
GEOCODE_CACHE_JSON = EXTERNAL_DIR / "geocode_60_cache.json"
CITY_CENTER_CACHE_JSON = EXTERNAL_DIR / "city_centers_cache.json"

CITY_LOOKUP_JSON = MODELS_DIR / "city_lookup.json"
FINAL_MODEL_METADATA_JSON = MODELS_DIR / "final_model_metadata_and_calibration.json"

# --- VERIFIED STUDENTENWERK PORTALS (60 QS dataset names) ---
STUDENTENWERK_PORTALS = {
    "Technical University of Munich": "https://www.studierendenwerk-muenchen-oberbayern.de/wohnen/",
    "Ludwig-Maximilians-Universität München": "https://www.studierendenwerk-muenchen-oberbayern.de/wohnen/",
    "Universität Heidelberg": "https://www.stw.uni-heidelberg.de/wohnen",
    "Freie Universitaet Berlin": "https://www.stw.berlin/wohnen/",
    "RWTH Aachen University": "https://www.stw.rwth-aachen.de/wohnen",
    "KIT, Karlsruhe Institute of Technology": "https://www.studierendenwerk-karlsruhe.de/wohnen",
    "Humboldt-Universität zu Berlin": "https://www.stw.berlin/wohnen/",
    "Technische Universität Berlin (TU Berlin)": "https://www.stw.berlin/wohnen/",
    "Technische Universität Dresden": "https://www.studentenwerk-dresden.de/wohnen",
    "Rheinische Friedrich-Wilhelms-Universität Bonn": "https://www.studierendenwerk-bonn.de/wohnen",
    "Universität Hamburg": "https://www.stwhh.de/wohnen",
    "Friedrich-Alexander-Universität Erlangen-Nürnberg": "https://www.studierendenwerk.uni-erlangen.de/wohnen",
    "Eberhard Karls Universität Tübingen": "https://www.my-stuwe.de/wohnen",
    "Albert-Ludwigs-Universitaet Freiburg": "https://www.swfr.de/wohnen",
    "Technical University of Darmstadt": "https://www.stw-darmstadt.de/wohnen/",
    "University of Göttingen": "https://www.studierendenwerk-goettingen.de/wohnen",
    "University of Cologne": "https://www.kstw.de/wohnen",
    "Universität Stuttgart": "https://www.studierendenwerk-stuttgart.de/wohnen",
    "University of Münster": "https://www.stw-muenster.de/wohnen",
    "Goethe-University Frankfurt am Main": "https://www.studierendenwerk-frankfurt.de/wohnen",
    "Ruhr-Universität Bochum": "https://www.akafoe.de/wohnen",
    "Universität Konstanz": "https://www.seezeit.com/wohnen",
    "Universität Mannheim": "https://www.studierendenwerk-mannheim.de/wohnen",
    "Julius-Maximilians-Universität Würzburg": "https://www.studentenwerk-wuerzburg.de/wohnen",
    "Leibniz University Hannover": "https://www.studentenwerk-hannover.de/wohnen",
    "University of Bayreuth": "https://www.studierendenwerk-oberfranken.de/wohnen",
    "Johannes Gutenberg Universität Mainz": "https://www.studierendenwerk-mainz.de/wohnen",
    "Universität Potsdam": "https://www.studentenwerk-potsdam.de/wohnen",
    "Justus-Liebig-University Giessen": "https://www.studierendenwerk-giessen.de/wohnen",
    "Universität Leipzig": "https://www.studentenwerk-leipzig.de/wohnen",
    "Universität Jena": "https://www.studentenwerk-jena.de/wohnen",
    "Ulm University": "https://www.stw-ulm.de/wohnen",
    "Universität Bremen": "https://www.stw-bremen.de/wohnen",
    "Saarland University": "https://www.stw-saarland.de/wohnen/",
    "Technische Universität Bergakademie Freiberg": "https://www.swc.de/wohnen",
    "Christian-Albrechts-University zu Kiel": "https://www.studentenwerk-kiel.de/wohnen",
    "Otto-von-Guericke-Universität Magdeburg": "https://www.stw-magdeburg.de/wohnen",
    "TU Dortmund University": "https://www.stw-dortmund.de/wohnen",
    "Universität Regensburg": "https://www.stw-regensburg.de/wohnen",
    "TUHH Hamburg University of Technology": "https://www.stwhh.de/wohnen",
    "University of Hohenheim": "https://www.studierendenwerk-stuttgart.de/wohnen",
    "Technische Universität Braunschweig": "https://www.stw-braunschweig.de/wohnen",
    "Martin-Luther-Universität Halle-Wittenberg": "https://www.studentenwerk-halle.de/wohnen",
    "Universität Duisburg-Essen": "https://www.stw-duisburg-essen.de/wohnen",
    "Universität Rostock": "https://www.stw-rostock.de/wohnen",
    "Philipps-Universität Marburg": "https://www.studierendenwerk-marburg.de/wohnen",
    "University Duesseldorf": "https://www.stw-d.de/wohnen",
    "Bergische Universität Wuppertal": "https://www.stw-wuppertal.de/wohnen",
    "Bielefeld University": "https://www.studierendenwerk-bielefeld.de/wohnen",
    "Carl von Ossietzky Universität Oldenburg": "https://www.stw-oldenburg.de/wohnen",
    "Ernst-Moritz-Arndt-Universität Greifswald": "https://www.stw-greifswald.de/wohnen",
    "Technische Universität Chemnitz": "https://www.swc.de/wohnen",
    "Otto-Friedrich-Universität Bamberg": "https://www.studentenwerk-wuerzburg.de/wohnen",
    "Universität Kassel": "https://www.studierendenwerk-kassel.de/wohnen",
    "Universität Paderborn": "https://www.studierendenwerk-paderborn.de/wohnen",
    "Universität Siegen": "https://www.stw-siegen.de/wohnen",
    "University of Passau": "https://www.stwno.de/wohnen",
    "Universität Trier": "https://www.studierendenwerk-trier.de/wohnen",
    "University of Augsburg": "https://www.studentenwerk-augsburg.de/wohnen",
    "University of Kaiserslautern-Landau (RPTU)": "https://www.studierendenwerk-kaiserslautern.de/wohnen",
}