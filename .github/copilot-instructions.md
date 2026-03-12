# Copilot Instructions — Valenbisi Challenge

## Project Overview

Time-series ML project predicting bike availability at Valencia's Valenbisi bike-sharing stations **3 hours in the future**. Target: `bikes` column. Metric: MAE. Baseline comparator: `bikes_3h_ago`.

## Commands

```bash
# Install
pip install -r requirements.txt

# Train a model (et = ExtraTreesRegressor, default)
python src/train.py --model et

# Train with hyperparameter tuning
python src/train.py --model et --tune --cv 5

# Generate test submission (requires trained model)
python src/predict.py --model et
python src/predict.py --model et --output "my_submission"
```

Available `--model` values: `ridge`, `dt`, `rf`, `et`, `hgb`, `xgb`, `lgbm`

## Architecture

### Data Flow

```
Raw CSVs → load_data() → preprocess(fit=True/False, artifacts) → build_features() → Pipeline → pkl
                                                                                              ↓
                                                                              predict.py → submission CSV
```

- `src/config.py` — single source of truth for paths, constants, feature lists
- `src/data.py` — loading + preprocessing (artifact-based pattern)
- `src/features.py` — feature engineering (6 steps)
- `src/models.py` — sklearn Pipeline builders + hyperparameter grids
- `src/validation.py` — two validation strategies
- `src/train.py` — CLI training entry point
- `src/predict.py` — CLI prediction entry point
- `src/utils.py` — logger, timer, save_submission, results_table

Notebooks in `notebooks/` are numbered `01–06` and meant to be run sequentially (EDA → submission).

### Two Validation Strategies

- **Validation A (Temporal Holdout):** train ≤ 2014-03-31, validate ≥ 2014-04-01 — tests for temporal leakage
- **Validation B (Deploy Simulation):** train on 15 stations, evaluate on 4 unseen `deployStations` — tests spatial generalization

### Preprocessing Artifact Pattern

`preprocess(df, fit=True)` computes statistics (medians, bounds) and returns an `artifacts` dict. For deploy/test data, pass the same artifacts with `fit=False` to guarantee identical transformations. Never refit on deploy or test data.

### Pipeline Construction

`build_pipeline(model_name, feature_cols, cat_cols)` returns a sklearn `Pipeline` with:
- **Numeric:** `SimpleImputer(median)` + `StandardScaler` (Ridge only; omitted for tree models)
- **Categorical (`weekday`):** `SimpleImputer(most_frequent)` + `OneHotEncoder`
- **Model:** selected regressor

Saved artifacts: `data/processed/{model_name}_pipeline.pkl` and `{model_name}_artifacts.pkl`.

## Key Conventions

### Feature Naming

| Pattern | Example |
|---|---|
| Cyclic temporal | `hour_sin`, `month_cos` |
| Zone | `is_university`, `dist_to_city_center_km` |
| Capacity ratio | `bikes_3h_ago_ratio` |
| Profile delta | `profile_gap_full`, `profile_diff_gap` |
| Binary flag | `rain_flag`, `strong_wind_flag` |

Raw weather columns use dot-separated units: `temperature.C`, `windMeanSpeed.m.s`.

### DataFrame Naming

- `df_*_raw` — before preprocessing
- `df_*` — after preprocessing
- `X_train`, `y_train` etc. — feature/target matrices for model fitting

### Function Naming

- `load_*()` — data loaders
- `build_*()` — constructors (pipelines, feature sets)
- `add_*_features()` — feature engineering steps
- `eval_*()` / `deploy_mae()` — evaluation helpers

### Geography Constants (from `config.py`)

- `ZONE_LON_THRESHOLD = -0.36` — east of this = UPV campus, west = city center
- `CITY_CENTER_CENTROID = (39.470, -0.376)`
- `UNIVERSITY_CENTROID = (39.482, -0.346)`
- `TEMPORAL_TRAIN_END = "2014-03-31"` / `TEMPORAL_VALID_START = "2014-04-01"`

### Feature Set (45 features, defined in `config.py`)

`FEATURE_COLS` is the authoritative list. `CAT_COLS = ["weekday"]`. Always source feature lists from `config.py`, not hardcoded inline.

### Submission Format

CSV with columns `Id, bikes`. Predictions are clipped to `[0, ∞)` and rounded to integer. Use `utils.save_submission()` which adds a timestamp to the filename.
