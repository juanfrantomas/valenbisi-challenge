"""
Feature engineering applied identically to train, deploy, and test.

Call order inside build_features():
    preprocess (src/data.py)  →  add_cyclic  →  add_zone  →  add_ratio
    →  add_delta  →  add_weather_flags  →  add_spatial  →  drop wind raw
"""
import math

import numpy as np
import pandas as pd

from src.config import (
    CITY_CENTER_CENTROID,
    UNIVERSITY_CENTROID,
    ZONE_LON_THRESHOLD,
)


# ── Cyclic temporal encodings ─────────────────────────────────────────────────

def add_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["weekhour_sin"] = np.sin(2 * np.pi * (df["weekhour"] - 1) / 168)
    df["weekhour_cos"] = np.cos(2 * np.pi * (df["weekhour"] - 1) / 168)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    return df


# ── Zone / geographic features ────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


def add_zone_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add binary zone flag and distances to each zone centroid.

    is_university = 1 when longitude > ZONE_LON_THRESHOLD (-0.36),
                    i.e. further east → UPV campus area.
    Derived purely from coordinates, not from station ID,
    so it generalises correctly to unseen stations.
    """
    df = df.copy()

    df["is_university"] = (df["longitude"] > ZONE_LON_THRESHOLD).astype(np.int8)

    # Vectorised haversine (fast enough for this dataset size)
    lat = df["latitude"].to_numpy()
    lon = df["longitude"].to_numpy()

    def vec_haversine(clat, clon):
        R = 6371.0
        dlat = np.radians(clat - lat)
        dlon = np.radians(clon - lon)
        a = (np.sin(dlat / 2) ** 2
             + np.cos(np.radians(lat)) * np.cos(math.radians(clat))
             * np.sin(dlon / 2) ** 2)
        return R * 2 * np.arcsin(np.sqrt(a))

    df["dist_to_university_km"] = vec_haversine(*UNIVERSITY_CENTROID)
    df["dist_to_city_center_km"] = vec_haversine(*CITY_CENTER_CENTROID)

    # Zone × cyclic-hour interaction
    if "hour_sin" in df.columns:
        df["zone_x_hour_sin"] = df["is_university"] * df["hour_sin"]
    else:
        df["zone_x_hour_sin"] = df["is_university"] * np.sin(2 * np.pi * df["hour"] / 24)

    return df


# ── Capacity-normalised ratios ────────────────────────────────────────────────

def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    docks = df["numDocks"].replace(0, np.nan)
    df["bikes_3h_ago_ratio"] = df["bikes_3h_ago"] / docks
    df["full_profile_bikes_ratio"] = df["full_profile_bikes"] / docks
    df["short_profile_bikes_ratio"] = df["short_profile_bikes"] / docks
    return df


# ── Delta / gap features ──────────────────────────────────────────────────────

def add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["profile_gap_full"] = df["bikes_3h_ago"] - df["full_profile_bikes"]
    df["profile_gap_short"] = df["bikes_3h_ago"] - df["short_profile_bikes"]
    df["profile_diff_gap"] = (
        df["full_profile_3h_diff_bikes"] - df["short_profile_3h_diff_bikes"]
    )
    return df


# ── Weather interaction flags ─────────────────────────────────────────────────

def add_weather_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rain_flag"] = (df["precipitation.l.m2"] > 0).astype(np.int8)
    df["strong_wind_flag"] = (df["windMeanSpeed.m.s"] > 8).astype(np.int8)
    return df


# ── Spatial features from distance matrix ────────────────────────────────────

def add_spatial_features(df: pd.DataFrame, dist_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Attach mean and min distance to training stations for each row.
    dist_matrix: square DataFrame indexed and columned by station ID (str or int).
    """
    df = df.copy()

    # Normalise index types
    dist_matrix = dist_matrix.copy()
    dist_matrix.index = dist_matrix.index.astype(str)
    dist_matrix.columns = dist_matrix.columns.astype(str)

    def _stats(station_id):
        sid = str(station_id)
        if sid in dist_matrix.index:
            row = dist_matrix.loc[sid]
            # exclude self-distance (0)
            non_self = row[row > 0]
            return non_self.mean(), non_self.min()
        return np.nan, np.nan

    stats = df["station"].map(_stats)
    df["dist_mean_to_others_km"] = stats.map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    df["dist_min_to_nearest_km"] = stats.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)

    return df


# ── Master pipeline ───────────────────────────────────────────────────────────

def build_features(
    df: pd.DataFrame,
    dist_matrix: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply the full feature engineering pipeline to a preprocessed DataFrame."""
    df = add_cyclic_features(df)
    df = add_zone_features(df)
    df = add_ratio_features(df)
    df = add_delta_features(df)
    df = add_weather_flags(df)
    if dist_matrix is not None:
        df = add_spatial_features(df, dist_matrix)
    return df
