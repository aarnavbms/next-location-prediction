"""Central configuration (v2: real Foursquare TSMC2014 data, one model set per city)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG_DIR = OUT / "figures"
RES_DIR = OUT / "results"
WEB_DATA = ROOT / "docs" / "data"
for d in (DATA_RAW, DATA_PROC, FIG_DIR, RES_DIR, WEB_DATA):
    d.mkdir(parents=True, exist_ok=True)

CITY_NAME = {"NYC": "New York", "TKY": "Tokyo", "BLR": "Bangalore"}
RAW_FILES = {c: DATA_RAW / f"dataset_TSMC2014_{c}.txt" for c in CITY_NAME}
RAW_MD5 = {"NYC": "68b4d55f38c0b400a360dba71dee2edf", "TKY": "75d0903093c92615e2602347c551fd1d"}
# NYC and Tokyo come from TSMC2014 (downloaded automatically). Bangalore is cut from the global-scale dataset
# with scripts/extract_city.py and joins every step once data/raw/dataset_TSMC2014_BLR.txt exists.
CITIES = tuple(c for c in CITY_NAME if c in RAW_MD5 or RAW_FILES[c].exists())
RAW_ENCODING = {"NYC": "latin-1", "TKY": "latin-1", "BLR": "utf-8"}
RAW_COLUMNS = ["userId", "venueId", "venueCategoryId", "venueCategory",
               "latitude", "longitude", "timezoneOffset", "utcTimestamp"]

SEED = 42

# Preprocessing (standard next-POI settings, as in GETNext / STHGCN)
MIN_VENUE_CHECKINS = 10
MIN_USER_CHECKINS = 10
DEDUP_MINUTES = 10           # same venue re-check-in within 10 min -> one visit
SESSION_GAP_HOURS = 24       # trajectory break (24 h, the usual next-POI convention)
TEST_FRACTION = 0.20         # last 20% of the time span -> test
VAL_FRACTION = 0.15          # last 15% of the remaining span -> validation / stacking fold

# Evaluation
KS = (1, 5, 10, 20)
