"""
Validation utilities: temporal splits and evaluation helpers.

Two validation strategies:
  Validation A — temporal holdout on training stations
  Validation B — deploy simulation (fit on train, eval on deployStations)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.config import (
    BASELINE_COL,
    TARGET,
    TEMPORAL_TRAIN_END,
    TEMPORAL_VALID_START,
)
from src.utils import get_logger, results_table

logger = get_logger(__name__)


# ── Validation A: temporal split ──────────────────────────────────────────────

def temporal_split(
    df: pd.DataFrame,
    train_end: str = TEMPORAL_TRAIN_END,
    valid_start: str = TEMPORAL_VALID_START,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split df by date, preserving temporal order.
    Uses year/month/day columns to avoid a parsed timestamp dependency.
    """
    df = df.copy()
    df["_date"] = pd.to_datetime(
        df[["year", "month", "day"]].rename(
            columns={"year": "year", "month": "month", "day": "day"}
        )
    )
    train = df[df["_date"] <= train_end].drop(columns="_date")
    valid = df[df["_date"] >= valid_start].drop(columns="_date")
    logger.info(f"Temporal split → train: {len(train):,}, valid: {len(valid):,}")
    return train, valid


# ── Validation B: deploy evaluation ───────────────────────────────────────────

def deploy_mae(model, X_deploy: pd.DataFrame, y_deploy: pd.Series) -> float:
    preds = model.predict(X_deploy)
    preds = np.clip(preds, 0, None)
    mae = mean_absolute_error(y_deploy, preds)
    return mae


# ── Naive baselines ───────────────────────────────────────────────────────────

def evaluate_baselines(
    df: pd.DataFrame, target_col: str
) -> dict[str, float]:
    """
    Compute MAE for each naive baseline predicting from bike-profile columns.
    """
    y = df[target_col].values
    results = {}

    for col in ["bikes_3h_ago", "full_profile_bikes", "short_profile_bikes"]:
        if col in df.columns:
            mae = mean_absolute_error(y, df[col].fillna(0))
            results[col] = round(mae, 4)

    # Simple 50/50 blend
    if "bikes_3h_ago" in df.columns and "short_profile_bikes" in df.columns:
        blend = 0.5 * df["bikes_3h_ago"].fillna(0) + 0.5 * df["short_profile_bikes"].fillna(0)
        results["blend_50_50"] = round(mean_absolute_error(y, blend), 4)

    return results


# ── Full evaluation table ─────────────────────────────────────────────────────

def eval_model_on_splits(
    model,
    X_val_A: pd.DataFrame,
    y_val_A: pd.Series,
    X_val_B: pd.DataFrame,
    y_val_B: pd.Series,
    model_name: str,
    all_results: dict,
) -> dict:
    """
    Evaluate a fitted model on both validation splits and append to all_results.
    Returns the updated all_results dict.
    """
    mae_a = mean_absolute_error(y_val_A, np.clip(model.predict(X_val_A), 0, None))
    mae_b = deploy_mae(model, X_val_B, y_val_B)
    all_results[model_name] = {
        "val_A_mae": round(mae_a, 4),
        "val_B_mae": round(mae_b, 4),
    }
    logger.info(f"{model_name:30s}  Val-A MAE={mae_a:.4f}  Val-B (deploy) MAE={mae_b:.4f}")
    return all_results
