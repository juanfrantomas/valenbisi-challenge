"""
Shared helpers: submission saving, timing, logging setup.
"""
import logging
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import DATA_SUBMISSIONS, ID_COL, TARGET


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def timer(label: str = ""):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        print(f"[timer] {label}: {elapsed:.2f}s")


def save_submission(ids: pd.Series, preds, name: str) -> Path:
    DATA_SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    fname = DATA_SUBMISSIONS / f"submission_{name}_{stamp}.csv"
    submission = pd.DataFrame({ID_COL: ids, TARGET: preds})
    submission.to_csv(fname, index=False)
    print(f"Submission saved → {fname}")
    return fname


def results_table(results) -> pd.DataFrame:
    """
    Build a comparison DataFrame from flexible inputs.

    Supported `results` shapes:
    - dict of the form {model_name: {metric_name: value, ...}}
    - dict-like that can be converted via `pd.DataFrame.from_dict(..., orient='index')`
    - list of dicts (each dict is a row)
    - a `pd.DataFrame` (will be copied)

    The returned DataFrame always contains a `model` column (not an index).
    """
    # Normalise known input types to a DataFrame
    if isinstance(results, pd.DataFrame):
        df = results.copy()
    elif isinstance(results, dict):
        # If values are dicts, treat as {model_name: metrics_dict}
        values_are_dicts = all(isinstance(v, dict) for v in results.values()) if results else True
        if values_are_dicts:
            rows = []
            for model, metrics in results.items():
                row = {"model": model}
                row.update(metrics)
                rows.append(row)
            df = pd.DataFrame(rows)
        else:
            # Fallback: build DataFrame from dict orient='index' and reset index -> model
            df = pd.DataFrame.from_dict(results, orient="index")
            df = df.reset_index().rename(columns={"index": "model"})
    elif isinstance(results, (list, tuple)):
        df = pd.DataFrame(results)
    else:
        raise ValueError("Unsupported type for results_table: expected DataFrame, dict or list of dicts")

    # Guarantee 'model' column exists: try reset_index (will create 'index') and promote it
    if "model" not in df.columns:
        df = df.reset_index()
        if "index" in df.columns:
            df = df.rename(columns={"index": "model"})
        else:
            df["model"] = df.index.astype(str)

    # Choose a sensible sort column
    if "val_B_mae" in df.columns:
        sort_col = "val_B_mae"
    elif df.shape[1] > 1:
        sort_col = df.columns[1]
    else:
        sort_col = df.columns[0]

    return df.sort_values(sort_col).reset_index(drop=True)
