# Routing Rules — valenbisi-challenge

## Assignment Matrix

| Domain | Agent | Signals |
|--------|-------|---------|
| ML architecture, model strategy, scope decisions, final review | Oracle | "architecture", "which model", "strategy", "review", "decisions", "lead" |
| Feature engineering, model experiments, tuning, training runs | Neo | "feature", "model", "train", "tune", "experiment", "improve", "accuracy", "MAE" |
| Data loading, preprocessing, pipeline, config, artifacts | Morpheus | "data", "pipeline", "preprocess", "config", "artifact", "load", "feature list" |
| Validation, evaluation, leakage checks, submission review | Trinity | "validate", "evaluation", "leakage", "submission", "test", "baseline", "beat" |
| Logging, decisions, history | Scribe | auto — spawned by coordinator after each batch |
| Work queue, backlog | Ralph | "Ralph", "status", "board", "backlog", "monitor" |

## Reviewer Gates

- Trinity reviews all model results before submission
- Oracle reviews all architectural decisions and scope changes
- On rejection: Oracle selects revision author (never the original author)

## Parallelism

- Neo + Morpheus can work simultaneously (different file ownership)
- Trinity evaluates after Neo produces results (data dependency)
- Scribe always background, never blocks work
