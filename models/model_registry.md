# Model Registry

This file tracks the saved model versions for Swiggy Care Copilot.

| Version | Model File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | model_v1.pkl | orders_model.csv | Logistic Regression | L2, class_weight=balanced, max_iter=2000 | 0.7916 | 0.3647 | 2026-12-17 |
| v2 | model_v2.pkl | orders_model.csv | Tuned XGBoost | Best parameters from RandomizedSearchCV; CV Average Precision = 0.3908 | 0.7597 | 0.3178 | 2026-12-17 |

## Version Selection Notes

- v1 is the best untuned baseline based on 5-fold CV ROC AUC.
- v2 is the tuned champion selected based on 5-fold CV Average Precision.
- Test metrics are recorded for comparison and were not used to select the champion.
