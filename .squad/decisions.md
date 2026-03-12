# Squad Decisions

**Last Updated:** 2026-03-12  
**Status:** Active Team Roadmap  

---

## Active Decisions

### DECISION-001: Primary Validation Metric Selection
**Date:** 2026-03-12  
**Decision:** Val-B MAE is the primary selection metric for model evaluation.  
**Rationale:** Spatial generalization is critical for predicting on deployment stations. If Val-A << Val-B, the model is overfitting to training stations.  
**Impact:** Model selection must prioritize Val-B MAE minimization.  

### DECISION-002: Feature Engineering Strategy — No Station-ID Features
**Date:** 2026-03-12  
**Decision:** Station categorical features will NOT be included in the feature set.  
**Rationale:** Station-ID breaks generalization to new (unseen) stations in production. All features must be derived from geographic coordinates, temporal attributes, or station-agnostic metrics.  
**Impact:** Limits feature engineering to geographic zones, distance-based features, and temporal patterns.  

### DECISION-003: Model Preference — Gradient Boosting
**Date:** 2026-03-12  
**Decision:** Prioritize gradient boosting models (HGB, XGB, LGBM) over Random Forest.  
**Rationale:** 
- Better handling of feature interactions in time-series contexts
- Superior tuning efficiency (fewer hyperparameters to optimize)
- Historically superior performance in ML competitions
**Impact:** Baseline evaluation should prioritize these models for detailed tuning.

### DECISION-004: 4-Sprint Improvement Roadmap
**Date:** 2026-03-12  
**Decision:** Implement staged improvement with following sprints:

**SPRINT 1 (1-2h):** Complete Baseline Evaluation
- Train et, hgb, xgb, lgbm, ridge models
- Generate comparative MAE table (Val-A and Val-B)
- Execute error analysis notebook (06)
- Identify winning model

**SPRINT 2 (2-3h):** Feature Engineering Completion
- Add temporal lag features: `bikes_1h_ago`, `bikes_2h_ago`
- Add `bikes_delta_1h = bikes_1h_ago - bikes_2h_ago`
- Add missing `weekday` to FEATURE_COLS (already in CAT_COLS)
- Re-evaluate all models with augmented feature set

**SPRINT 3 (3-4h):** Hyperparameter Tuning
- Execute `--tune --cv 5` on winning model
- Validate improvement on Val-B (not just Val-A)
- Explore ensemble of top-2 models

**SPRINT 4 (1-2h):** Production Submission
- Generate final submission CSV
- Document results in reports/summary.md
- Git tag release version

**Total Estimate:** 7-11 hours  
**Rationale:** Feature completeness first, then tuning; defer ensemble until individual tuning validated.

### DECISION-005: Error Analysis First
**Date:** 2026-03-12  
**Decision:** Execute notebook 06 (error_analysis) early to identify failure patterns.  
**Rationale:** Without understanding where models fail, feature engineering and tuning are uninformed.  
**Impact:** Informs which features are most impactful for gap closure.

---

## Governance

- All meaningful changes require team consensus
- Document architectural decisions here
- Keep history focused on work, decisions focused on direction
- New decisions should reference data and alternatives considered

---

## Decision References

- **Source:** oracle-work-plan.md (2026-03-12)
- **Team:** Neo (implementer), Morpheus (features), Trinity (submission), Oracle (architecture)
- **Approval:** Pending Juanfran Tomas review

