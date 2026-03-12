# Oracle — Project History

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

### 2026-03-12 — Análisis Inicial del Proyecto

**Estado del Pipeline:**
- Arquitectura sólida: data.py → features.py → models.py → train.py/predict.py
- 45 features definidas en FEATURE_COLS, pipeline artifact-based funciona correctamente
- 7 modelos disponibles (Ridge, DT, RF, ET, HGB, XGB, LGBM) con grids de hiperparámetros

**Datos:**
- Training: ~198K filas, 15 estaciones, Ene 2013 – Abr 2014
- Deploy: ~3K filas, 4 estaciones (7, 8, 106, 110), May 2014
- Test: ~1.2K filas, mismas 4 estaciones, Jun–Jul 2014
- 12,382 duplicados eliminados en preprocessing

**Rendimiento Actual:**
- Baseline bikes_3h_ago: Val-A MAE=4.63, Val-B MAE=4.85
- Blend 50/50 (3h_ago + short_profile): Val-A=4.47, Val-B=5.10
- RF modelo entrenado: Val-A MAE=1.90, Val-B MAE=1.95 (**mejora de 2.9 bikes**)

**Brechas Identificadas:**
1. `weekday` está en CAT_COLS pero NO en FEATURE_COLS → feature perdida
2. No hay features de lag más recientes (1h, 2h) → información desperdiciada
3. Solo RF evaluado, falta comparar HGB/XGB/LGBM
4. Error analysis no ejecutado (notebook 06)

**Decisión Arquitectónica:**
- Val-B MAE es la métrica principal (generalización a estaciones nuevas)
- No usar station ID como feature (no generaliza)
- Priorizar Gradient Boosting sobre Random Forest

