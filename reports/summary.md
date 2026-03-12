# Valenbisi Challenge — Informe de Resultados

## 1. Descripción del problema

Predicción del número de bicis disponibles en estaciones Valenbisi de Valencia **3 horas en el futuro**. Métrica de evaluación: **MAE**. Baseline oficial: `bikes_3h_ago`.

---

## 2. Datos

| Conjunto | Estaciones | Periodo aproximado | Filas |
|---|---|---|---|
| train | 15 estaciones | Ene 2013 – Abr 2014 | ~70 000 |
| deploy | 4 estaciones (7, 8, 106, 110) | May 2014 | ~5 000 |
| test | 4 estaciones | Jun–Jul 2014 | sin targets |

---

## 3. Estrategia de validación

Se usaron **dos estrategias** para evitar leakage temporal y garantizar que la evaluación refleje el escenario real de despliegue:

- **Validación A (temporal holdout):** Entrenamiento hasta 2014-03-31, validación desde 2014-04-01, sobre las 15 estaciones de entrenamiento.
- **Validación B (deploy simulation):** Modelo entrenado en las 15 estaciones de training, evaluado en las 4 estaciones de deploy (nunca vistas durante el entrenamiento).

---

## 4. Feature Engineering

### 4.1 Features base (del CSV)
- Temporales: `hour`, `weekday`, `month`, `weekhour`, `isHoliday`
- Perfil ciclista: `bikes_3h_ago`, `full_profile_bikes`, `short_profile_bikes`, diffs
- Meteorológicas: temperatura, humedad, viento (magnitud + dirección), precipitación, presión
- Espaciales: `latitude`, `longitude`, `numDocks`

### 4.2 Features construidas

| Feature | Descripción |
|---|---|
| `hour_sin`, `hour_cos` | Codificación cíclica de la hora |
| `weekhour_sin`, `weekhour_cos` | Codificación cíclica de hora×día |
| `month_sin`, `month_cos` | Codificación cíclica del mes |
| `is_university` | 1 si longitud > −0.36 (campus UPV) |
| `dist_to_university_km` | Distancia haversine al centroide UPV (39.4787, −0.3391) |
| `dist_to_city_center_km` | Distancia haversine al centroide centro ciudad (39.4700, −0.3760) |
| `zone_x_hour_sin` | Interacción zona × hora_sin |
| `bikes_3h_ago_ratio` | `bikes_3h_ago / numDocks` |
| `full_profile_bikes_ratio` | `full_profile_bikes / numDocks` |
| `short_profile_bikes_ratio` | `short_profile_bikes / numDocks` |
| `profile_gap_full` | `bikes_3h_ago − full_profile_bikes` |
| `profile_gap_short` | `bikes_3h_ago − short_profile_bikes` |
| `profile_diff_gap` | `full_profile_3h_diff_bikes − short_profile_3h_diff_bikes` |
| `rain_flag` | precipitación > 0 |
| `strong_wind_flag` | viento medio > 8 m/s |
| `windDirection_sin`, `windDirection_cos` | Componentes de la dirección del viento |
| `dist_mean_to_others_km` | Distancia media desde la matriz de distancias |
| `dist_min_to_nearest_km` | Distancia al vecino más cercano |

---

## 5. Modelos evaluados

| Modelo | Val A MAE | Val B MAE |
|---|---|---|
| Baseline `bikes_3h_ago` | — | — |
| Ridge | — | — |
| DecisionTree | — | — |
| RandomForest | — | — |
| ExtraTrees | — | — |
| HistGradientBoosting | — | — |
| XGBoost | — | — |
| LightGBM | — | — |

> Rellena esta tabla tras ejecutar el notebook `04_model_selection.ipynb`.

---

## 6. Mejoras respecto al baseline

- Eliminación de leakage temporal (split cronológico estricto).
- Validación sobre estaciones no vistas (Val B).
- Features cíclicas que capturan periodicidad sin artefactos de frontera.
- Features de zona geográfica (`is_university`) que diferencian comportamiento campus vs. centro.
- Pipeline robusto con `fit/artifacts` para garantizar transformaciones idénticas en train/deploy/test.

---

## 7. Reproducibilidad

```bash
# Instalar dependencias
pip install -r requirements.txt

# Entrenar el mejor modelo (sin tuning)
python src/train.py --model et

# Con hyperparameter tuning
python src/train.py --model et --tune --cv 5

# Generar submission
python src/predict.py --model et

# O usar los notebooks secuencialmente:
# 01_eda → 02_baseline → 03_features → 04_model_selection → 05_final_submission → 06_error_analysis
```

---

## 8. Estructura del proyecto

```
valenbisi-challenge/
├── data/
│   ├── raw/               (CSVs originales)
│   ├── processed/         (pipelines y artefactos .pkl)
│   └── submissions/       (ficheros de predicción)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_features.ipynb
│   ├── 04_model_selection.ipynb
│   ├── 05_final_submission.ipynb
│   └── 06_error_analysis.ipynb
├── src/
│   ├── config.py          (rutas, constantes, FEATURE_COLS)
│   ├── data.py            (load_data, preprocess)
│   ├── features.py        (build_features y helpers)
│   ├── models.py          (build_pipeline, get_param_grid)
│   ├── validation.py      (temporal_split, evaluate_baselines)
│   ├── train.py           (CLI entrenamiento)
│   └── predict.py         (CLI predicción)
├── reports/
│   └── summary.md         (este fichero)
└── requirements.txt
```
