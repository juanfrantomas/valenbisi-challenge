"""
Data loading and shared preprocessing.

Usage
-----
    from src.data import load_data, preprocess

    train_df = load_data("train")
    deploy_df = load_data("deploy")
    test_df = load_data("test")

    train_clean, artifacts = preprocess(train_df, fit=True)
    deploy_clean, _        = preprocess(deploy_df, fit=False, artifacts=artifacts)
    test_clean, _          = preprocess(test_df,   fit=False, artifacts=artifacts)
"""
import numpy as np
import pandas as pd

from src.config import (
    DEPLOY_PATH,
    TARGET,
    TEMPORAL_TRAIN_END,
    TEST_PATH,
    TRAIN_PATH,
    WEATHER_COLS,
)
from src.utils import get_logger

logger = get_logger(__name__)

# Reasonable physical bounds for weather columns
_WEATHER_CLIP = {
    "windMaxSpeed.m.s": (0.0, 60.0),
    "windMeanSpeed.m.s": (0.0, 50.0),
    "windDirection.grades": (0.0, 360.0),
    "temperature.C": (-10.0, 50.0),
    "relHumidity.HR": (0.0, 100.0),
    "airPressure.mb": (900.0, 1100.0),
    "precipitation.l.m2": (0.0, 200.0),
}


def load_data(split: str) -> pd.DataFrame:
    """Load raw CSV for 'train', 'deploy', or 'test'."""
    paths = {"train": TRAIN_PATH, "deploy": DEPLOY_PATH, "test": TEST_PATH}
    if split not in paths:
        raise ValueError(f"split must be one of {list(paths)}, got '{split}'")

    df = pd.read_csv(paths[split])
    logger.info(f"Loaded {split}: {df.shape}")
    return df


def preprocess(
    df: pd.DataFrame,
    fit: bool = False,
    artifacts: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Apply all dataset-level cleaning steps consistently across train/deploy/test.

    Parameters
    ----------
    df       : raw DataFrame
    fit      : if True, compute and store statistics for later reuse
    artifacts: dict returned from a previous fit=True call (required when fit=False)

    Returns
    -------
    (df_clean, artifacts)
    """
    if not fit and artifacts is None:
        raise ValueError("artifacts must be provided when fit=False")

    df = df.copy()

    # ── 1. Parse timestamp ────────────────────────────────────────────────────
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)

    # ── 2. Remove duplicates ──────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["station", "timestamp"] if "timestamp" in df.columns else ["station", "year", "month", "day", "hour"])
    if len(df) < before:
        logger.info(f"Dropped {before - len(df)} duplicate rows")

    # ── 3. Missing-value indicators for weather ───────────────────────────────
    for col in WEATHER_COLS:
        if col in df.columns:
            df[f"{col}_missing"] = df[col].isna().astype(np.int8)

    # ── 4. Clip impossible weather values ─────────────────────────────────────
    for col, (lo, hi) in _WEATHER_CLIP.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    # ── 5. Wind direction → sin / cos (avoids 0/360 discontinuity) ───────────
    if "windDirection.grades" in df.columns:
        rad = np.deg2rad(df["windDirection.grades"])
        df["wind_dir_sin"] = np.sin(rad)
        df["wind_dir_cos"] = np.cos(rad)
        df = df.drop(columns=["windDirection.grades"])

    # ── 6. Weather median imputation (fit on train, apply everywhere) ─────────
    if fit:
        weather_medians = {}
        for col in WEATHER_COLS:
            actual_col = col if col in df.columns else None
            if actual_col is not None:
                weather_medians[actual_col] = df[actual_col].median()
        weather_medians["wind_dir_sin"] = df["wind_dir_sin"].median() if "wind_dir_sin" in df.columns else 0.0
        weather_medians["wind_dir_cos"] = df["wind_dir_cos"].median() if "wind_dir_cos" in df.columns else 1.0
        artifacts = {"weather_medians": weather_medians}
    else:
        weather_medians = artifacts.get("weather_medians", {})

    fill_cols = list(weather_medians.keys())
    for col in fill_cols:
        if col in df.columns:
            df[col] = df[col].fillna(weather_medians.get(col, 0.0))

    # ── 7. Bike profile columns: fill NaN with 0 (cold-start rows) ───────────
    bike_like = [c for c in df.columns if "bikes" in c or "profile" in c]
    for col in bike_like:
        if col != TARGET:
            df[col] = df[col].fillna(0.0)

    return df, artifacts
