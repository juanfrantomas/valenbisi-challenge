"""
Prediction script — generates a submission CSV for the test set.

Usage:
    python src/predict.py --model et
    python src/predict.py --model lgbm --output my_submission

Expects:
    data/processed/<model>_pipeline.pkl
    data/processed/<model>_artifacts.pkl

Saves:
    data/submissions/submission_<model>_<YYYYMMDD_HHMMSS>.csv   (default)
    data/submissions/<output>.csv                                (if --output given)
"""
import argparse
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED,
    DATA_SUBMISSIONS,
    DIST_MATRIX_PATH,
    FEATURE_COLS,
    ID_COL,
    TEST_PATH,
)
from src.data import load_data, preprocess
from src.features import build_features
from src.utils import get_logger, timer

log = get_logger("predict")


def main(model_name: str, output: str | None = None) -> None:
    pipeline_path = DATA_PROCESSED / f"{model_name}_pipeline.pkl"
    artifacts_path = DATA_PROCESSED / f"{model_name}_artifacts.pkl"

    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Pipeline not found: {pipeline_path}\n"
            f"Run 'python src/train.py --model {model_name}' first."
        )
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"Artifacts not found: {artifacts_path}\n"
            f"Run 'python src/train.py --model {model_name}' first."
        )

    # ------------------------------------------------------------------
    # 1. Load saved pipeline + preprocessing artifacts
    # ------------------------------------------------------------------
    with open(pipeline_path, "rb") as f:
        pipeline = pickle.load(f)
    with open(artifacts_path, "rb") as f:
        artifacts = pickle.load(f)

    log.info("Loaded pipeline from %s", pipeline_path)

    # ------------------------------------------------------------------
    # 2. Load + preprocess test data
    # ------------------------------------------------------------------
    with timer("Load + preprocess test"):
        df_test_raw = load_data("test")
        df_test, _ = preprocess(df_test_raw, fit=False, artifacts=artifacts)

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    with timer("Feature engineering"):
        dist_matrix = pd.read_csv(DIST_MATRIX_PATH, index_col=0)
        df_test = build_features(df_test, dist_matrix=dist_matrix)

    # ------------------------------------------------------------------
    # 4. Predict
    # ------------------------------------------------------------------
    feature_cols = [c for c in FEATURE_COLS if c in df_test.columns]
    X_test = df_test[feature_cols].copy()

    with timer("Predict"):
        preds = pipeline.predict(X_test)

    # Clip to valid bike counts — cannot be negative or exceed physical max
    preds = np.clip(preds, 0, None)

    # Round to nearest integer (bikes are discrete)
    preds = np.round(preds).astype(int)

    # ------------------------------------------------------------------
    # 5. Build submission dataframe
    # ------------------------------------------------------------------
    ids = df_test[ID_COL].values
    submission = pd.DataFrame({ID_COL: ids, "bikes": preds})

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    DATA_SUBMISSIONS.mkdir(parents=True, exist_ok=True)

    if output:
        out_path = DATA_SUBMISSIONS / f"{output}.csv"
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = DATA_SUBMISSIONS / f"submission_{model_name}_{ts}.csv"

    submission.to_csv(out_path, index=False)
    log.info("Submission saved → %s  (%d rows)", out_path, len(submission))
    print(f"\nSubmission: {out_path}")
    print(submission.head())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a Valenbisi test submission.")
    parser.add_argument(
        "--model",
        default="et",
        help="Model name matching a saved pipeline in data/processed/ (default: et)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output filename (without .csv). Defaults to submission_<model>_<timestamp>.csv",
    )
    args = parser.parse_args()
    main(model_name=args.model, output=args.output)
