"""
Model pipelines and hyper-parameter grids.

build_pipeline(model_name, feature_cols, cat_cols)
get_param_grid(model_name)

Supported model names:
    "ridge", "dt", "rf", "et", "hgb", "xgb", "lgbm"
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

from src.config import CAT_COLS, FEATURE_COLS


_MODELS = {
    "ridge": Ridge(alpha=1.0),
    "dt": DecisionTreeRegressor(random_state=42),
    "rf": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
    "et": ExtraTreesRegressor(n_estimators=300, n_jobs=-1, random_state=42),
    "hgb": HistGradientBoostingRegressor(max_iter=300, random_state=42),
}

if _HAS_XGB:
    _MODELS["xgb"] = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        verbosity=0,
    )

if _HAS_LGB:
    _MODELS["lgbm"] = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )


def build_pipeline(
    model_name: str,
    feature_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
) -> Pipeline:
    """
    Build a sklearn Pipeline with:
      - SimpleImputer(median) for numeric features
      - SimpleImputer + OneHotEncoder for categorical features (weekday)
      - the chosen model

    Tree-based models do NOT use StandardScaler.
    Ridge gets StandardScaler automatically via ColumnTransformer.
    """
    if model_name not in _MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(_MODELS)}")

    if feature_cols is None:
        feature_cols = FEATURE_COLS
    if cat_cols is None:
        cat_cols = CAT_COLS

    num_cols = [c for c in feature_cols if c not in cat_cols]

    if model_name == "ridge":
        from sklearn.preprocessing import StandardScaler
        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    else:
        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Only include cat cols that are actually in feature_cols
    active_cat = [c for c in cat_cols if c in feature_cols]
    active_num = [c for c in num_cols if c in feature_cols]

    transformers = [("num", numeric_transformer, active_num)]
    if active_cat:
        transformers.append(("cat", categorical_transformer, active_cat))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", _MODELS[model_name]),
    ])


def get_param_grid(model_name: str) -> dict:
    grids = {
        "ridge": {
            "model__alpha": [0.1, 1.0, 10.0, 100.0],
        },
        "rf": {
            "model__n_estimators": [300, 500],
            "model__max_depth": [10, 20, None],
            "model__min_samples_leaf": [1, 3, 5],
            "model__max_features": ["sqrt", 0.5],
        },
        "et": {
            "model__n_estimators": [300, 500],
            "model__max_depth": [None, 15, 25],
            "model__min_samples_leaf": [1, 2, 5],
            "model__max_features": ["sqrt", 0.5, 0.8],
        },
        "hgb": {
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [None, 6, 10],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50],
        },
        "xgb": {
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [4, 6, 8],
            "model__n_estimators": [300, 500],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        },
        "lgbm": {
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [-1, 6, 10],
            "model__n_estimators": [300, 500],
            "model__num_leaves": [31, 63, 127],
        },
    }
    if model_name not in grids:
        raise ValueError(f"No param grid for '{model_name}'. Available: {list(grids)}")
    return grids[model_name]


def available_models() -> list[str]:
    return list(_MODELS.keys())
