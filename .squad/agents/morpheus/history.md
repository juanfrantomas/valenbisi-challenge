# Morpheus — Project History

## Project Context (Day 1)

**Project:** valenbisi-challenge
**Description:** Valenbisi bike-sharing availability prediction (3-hour horizon). Target: bikes column. Metric: MAE. Baseline: bikes_3h_ago. Stack: Python, scikit-learn, pandas, XGBoost/LightGBM, Jupyter. User: Juanfran Tomas.
**User:** Juanfran Tomas
**Repo root:** /home/wac/master/machine-learning/valenbisi-challenge

## Key Files

- `src/config.py` — single source of truth: paths, constants, FEATURE_COLS, CAT_COLS, geography constants
- `src/data.py` — load_data(), preprocess() with artifact pattern
- `src/features.py` — feature engineering (6 steps)
- `src/models.py` — build_pipeline(), hyperparameter grids
- `src/validation.py` — Validation A (temporal holdout) + Validation B (deploy simulation)
- `src/train.py` — CLI: `python src/train.py --model et [--tune --cv 5]`
- `src/predict.py` — CLI: `python src/predict.py --model et`
- `data/` — raw CSVs and processed artifacts (.pkl)
- `notebooks/` — numbered 01-06, EDA through submission

## Learnings

