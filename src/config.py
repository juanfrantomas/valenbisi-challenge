"""
Central configuration: paths, constants, and feature lists.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SUBMISSIONS = ROOT / "data" / "submissions"

TRAIN_PATH = DATA_RAW / "trainingStations.csv"
DEPLOY_PATH = DATA_RAW / "deployStations.csv"
TEST_PATH = DATA_RAW / "testStations.csv"
DIST_MATRIX_PATH = DATA_RAW / "Stations_DistanceMatrix.csv"

# ── Target & metric ───────────────────────────────────────────────────────────
TARGET = "bikes"
METRIC = "mae"
BASELINE_COL = "bikes_3h_ago"
ID_COL = "Id"

# ── Validation splits ─────────────────────────────────────────────────────────
# Temporal holdout on training stations
TEMPORAL_TRAIN_END = "2014-03-31"   # train up to this date (inclusive)
TEMPORAL_VALID_START = "2014-04-01" # validate from here

# ── Geography / zone ─────────────────────────────────────────────────────────
# Boundary longitude that separates city-center stations from university stations
ZONE_LON_THRESHOLD = -0.36

# Centroids (lat, lon)
CITY_CENTER_CENTROID = (39.470, -0.376)   # Plaça de l'Ajuntament, Valencia
UNIVERSITY_CENTROID = (39.482, -0.346)    # Campus UPV

# ── Raw column lists ──────────────────────────────────────────────────────────
WEATHER_COLS = [
    "windMaxSpeed.m.s",
    "windMeanSpeed.m.s",
    "windDirection.grades",
    "temperature.C",
    "relHumidity.HR",
    "airPressure.mb",
    "precipitation.l.m2",
]

BIKE_PROFILE_COLS = [
    "bikes_3h_ago",
    "full_profile_3h_diff_bikes",
    "full_profile_bikes",
    "short_profile_3h_diff_bikes",
    "short_profile_bikes",
]

TEMPORAL_COLS = [
    "year", "month", "day", "hour", "weekhour", "isHoliday",
]

PLACE_COLS = [
    "latitude", "longitude", "numDocks",
]

# ── Final feature list used for modelling ─────────────────────────────────────
FEATURE_COLS = [
    # Spatial
    "latitude", "longitude", "numDocks",
    # Zone
    "is_university",
    "dist_to_university_km",
    "dist_to_city_center_km",
    # Raw temporal
    "year", "month", "day", "hour", "weekhour", "isHoliday",
    # Cyclic temporal
    "hour_sin", "hour_cos",
    "weekhour_sin", "weekhour_cos",
    "month_sin", "month_cos",
    # Weather (cleaned)
    "windMaxSpeed.m.s", "windMeanSpeed.m.s",
    "wind_dir_sin", "wind_dir_cos",
    "temperature.C", "relHumidity.HR", "airPressure.mb", "precipitation.l.m2",
    # Weather flags
    "rain_flag", "strong_wind_flag",
    # Bike profiles (strongest predictors)
    "bikes_3h_ago",
    "full_profile_3h_diff_bikes", "full_profile_bikes",
    "short_profile_3h_diff_bikes", "short_profile_bikes",
    # Capacity-normalised ratios
    "bikes_3h_ago_ratio",
    "full_profile_bikes_ratio",
    "short_profile_bikes_ratio",
    # Delta features
    "profile_gap_full",
    "profile_gap_short",
    "profile_diff_gap",
    # Zone × hour interaction
    "zone_x_hour_sin",
]

CAT_COLS = ["weekday"]
