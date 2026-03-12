"""
Training script.

Usage:
    python src/train.py --model et
    python src/train.py --model hgb --tune
    python src/train.py --model lgbm --tune --cv 5

Saves:
    data/processed/<model>_pipeline.pkl
    data/processed/<model>_artifacts.pkl  (preprocessing artifacts)
"""
import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.config import (
    BASELINE_COL,
    DATA_PROCESSED,
    DEPLOY_PATH,
    FEATURE_COLS,
    ID_COL,
    TARGET,
    TEMPORAL_TRAIN_END,
    TEMPORAL_VALID_START,
    TRAIN_PATH,
)
from src.data import load_data, preprocess
from src.features import build_features
from src.models import available_models, build_pipeline, get_param_grid
from src.utils import get_logger, results_table, timer
from src.validation import (
    deploy_mae,
    evaluate_baselines,
    eval_model_on_splits,
    temporal_split,
)

log = get_logger("train")


def _get_xy(df: "pd.DataFrame", feature_cols: list[str]):
    import pandas as pd
    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].copy()
    y = df[TARGET].values
    return X, y


def main(model_name: str, tune: bool = False, cv_folds: int = 5) -> None:
    if model_name not in available_models():
        raise ValueError(f"Unknown model '{model_name}'. Available: {available_models()}")

    # ------------------------------------------------------------------
    # 1. Load & preprocess
    # ------------------------------------------------------------------
    with timer("Load + preprocess train"):
        df_train_raw = load_data("train")
        df_train, artifacts = preprocess(df_train_raw, fit=True)

    with timer("Load + preprocess deploy"):
        df_deploy_raw = load_data("deploy")
        df_deploy, _ = preprocess(df_deploy_raw, fit=False, artifacts=artifacts)

    # ------------------------------------------------------------------
    # 2. Feature engineering
    # ------------------------------------------------------------------
    with timer("Feature engineering"):
        from src.config import DIST_MATRIX_PATH
        import pandas as pd
        dist_matrix = pd.read_csv(DIST_MATRIX_PATH, index_col=0)
        df_train = build_features(df_train, dist_matrix=dist_matrix)
        df_deploy = build_features(df_deploy, dist_matrix=dist_matrix)

    # ------------------------------------------------------------------
    # 3. Temporal split (Validation A)
    # ------------------------------------------------------------------
    df_val_a_train, df_val_a_valid = temporal_split(
        df_train, train_end=TEMPORAL_TRAIN_END, valid_start=TEMPORAL_VALID_START
    )

    X_train_a, y_train_a = _get_xy(df_val_a_train, FEATURE_COLS)
    X_valid_a, y_valid_a = _get_xy(df_val_a_valid, FEATURE_COLS)

    # ------------------------------------------------------------------
    # 4. Deploy split (Validation B)
    # ------------------------------------------------------------------
    X_deploy, y_deploy = _get_xy(df_deploy, FEATURE_COLS)

    # ------------------------------------------------------------------
    # 5. Baselines
    # ------------------------------------------------------------------
    log.info("=== Baselines on Validation A ===")
    baseline_results = evaluate_baselines(df_val_a_valid, TARGET)
    for name, mae in baseline_results.items():
        log.info("  %-30s MAE = %.4f", name, mae)

    log.info("=== Baselines on Deploy (Validation B) ===")
    baseline_results_b = evaluate_baselines(df_deploy, TARGET)
    for name, mae in baseline_results_b.items():
        log.info("  %-30s MAE = %.4f", name, mae)

    # ------------------------------------------------------------------
    # 6. Train pipeline
    # ------------------------------------------------------------------
    pipeline = build_pipeline(model_name, feature_cols=FEATURE_COLS)

    with timer(f"Fit {model_name} on full Validation-A train set"):
        pipeline.fit(X_train_a, y_train_a)

    all_results: dict = {}
    eval_model_on_splits(
        pipeline, X_valid_a, y_valid_a, X_deploy, y_deploy, model_name, all_results
    )

    # ------------------------------------------------------------------
    # 7. Optional hyper-parameter tuning
    # ------------------------------------------------------------------
    if tune:
        log.info("=== Hyper-parameter search for %s ===", model_name)
        param_grid = get_param_grid(model_name)
        tscv = TimeSeriesSplit(n_splits=cv_folds)

        # Use full training data for CV
        X_full, y_full = _get_xy(df_train, FEATURE_COLS)
        pipeline_for_search = build_pipeline(model_name, feature_cols=FEATURE_COLS)

        search = GridSearchCV(
            pipeline_for_search,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=tscv,
            n_jobs=-1,
            verbose=1,
            refit=True,
        )
        with timer(f"GridSearchCV {model_name}"):
            search.fit(X_full, y_full)

        log.info("Best params: %s", search.best_params_)
        log.info("Best CV MAE: %.4f", -search.best_score_)
        pipeline = search.best_estimator_

        eval_model_on_splits(
            pipeline, X_valid_a, y_valid_a, X_deploy, y_deploy,
            f"{model_name}_tuned", all_results
        )

    # ------------------------------------------------------------------
    # 8. Refit on ALL available labelled data (train + deploy)
    # ------------------------------------------------------------------
    import pandas as pd
    df_all = pd.concat([df_train, df_deploy], ignore_index=True)
    X_all, y_all = _get_xy(df_all, FEATURE_COLS)

    with timer(f"Refit {model_name} on train + deploy"):
        pipeline.fit(X_all, y_all)

    # ------------------------------------------------------------------
    # 9. Save artefacts
    # ------------------------------------------------------------------
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    pipeline_path = DATA_PROCESSED / f"{model_name}_pipeline.pkl"
    artifacts_path = DATA_PROCESSED / f"{model_name}_artifacts.pkl"

    with open(pipeline_path, "wb") as f:
        pickle.dump(pipeline, f)
    with open(artifacts_path, "wb") as f:
        pickle.dump(artifacts, f)

    log.info("Pipeline saved → %s", pipeline_path)
    log.info("Artifacts saved → %s", artifacts_path)

    # ------------------------------------------------------------------
    # 10. Results summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(results_table(all_results).to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Valenbisi prediction model.")
    parser.add_argument(
        "--model",
        choices=available_models(),
        default="et",
        help="Model to train (default: et)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyper-parameter search with GridSearchCV + TimeSeriesSplit",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of CV folds for hyper-parameter tuning (default: 5)",
    )
    args = parser.parse_args()
    main(model_name=args.model, tune=args.tune, cv_folds=args.cv)
