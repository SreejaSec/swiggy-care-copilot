
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "orders_model.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "split_indices.csv"
REPORT_PATH = ROOT / "docs" / "modelling_report.md"

RANDOM_STATE = 42


def prepare_data():
    df = pd.read_csv(DATA_PATH)
    split = pd.read_csv(SPLIT_PATH)

    train_idx = split.loc[
        split["split"] == "train", "row_index"
    ].astype(int)

    test_idx = split.loc[
        split["split"] == "test", "row_index"
    ].astype(int)

    y = df["refund_requested"].astype(int)

    excluded = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_date",
        "city",
        "membership_level"
    ]

    X = df.drop(columns=excluded, errors="ignore").copy()

    categorical_columns = ["segment", "distance_band"]

    numeric_columns = [
        col for col in X.columns
        if col not in categorical_columns
    ]

    for col in numeric_columns:
        if X[col].dtype == "bool":
            X[col] = X[col].astype(int)

    X_train = X.loc[train_idx].copy()
    X_test = X.loc[test_idx].copy()

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return (
        X_train, X_test, y_train, y_test,
        preprocessor
    )


def evaluate_model(name, model, X_train, X_test, y_train, y_test, cv):
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    # Evaluate ROC AUC on training data
    train_probabilities = model.predict_proba(X_train)[:, 1]
    training_auc = roc_auc_score(y_train, train_probabilities)

    # 5-fold stratified CV; preprocessing is refitted inside each fold
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    gap = training_auc - cv_mean

    print(f"\n{'=' * 50}")
    print(name)
    print("=" * 50)

    print("\nTEST METRICS")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nCROSS-VALIDATION")
    print("Fold scores:", np.round(cv_scores, 4))
    print(f"Mean ROC AUC: {cv_mean:.4f}")
    print(f"Standard deviation: {cv_std:.4f}")

    print("\nOVERFITTING CHECK")
    print(f"Training ROC AUC: {training_auc:.4f}")
    print(f"CV ROC AUC: {cv_mean:.4f}")
    print(f"Training-CV gap: {gap:.4f}")

    return {
        "name": name,
        "test_metrics": test_metrics,
        "training_auc": training_auc,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "gap": gap
    }


def main():
    (
        X_train, X_test, y_train, y_test,
        preprocessor
    ) = prepare_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Random Forest with out-of-bag evaluation
    rf_classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        oob_score=True,
        bootstrap=True,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", rf_classifier)
    ])

    rf_result = evaluate_model(
        "RANDOM FOREST",
        rf_pipeline,
        X_train, X_test, y_train, y_test, cv
    )

    rf_oob = rf_pipeline.named_steps["classifier"].oob_score_

    print(f"\nRandom Forest OOB Score: {rf_oob:.4f}")

    # XGBoost classifier
    xgb_classifier = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", xgb_classifier)
    ])

    xgb_result = evaluate_model(
        "XGBOOST",
        xgb_pipeline,
        X_train, X_test, y_train, y_test, cv
    )

    # Save trained models
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        rf_pipeline,
        models_dir / "random_forest_baseline.pkl"
    )

    joblib.dump(
        xgb_pipeline,
        models_dir / "xgboost_baseline.pkl"
    )

    # Append results to modelling report
    report_lines = [
        "\n## Part B: Random Forest and XGBoost",
        "\n### Model comparison",
        pd.DataFrame([
            {
                "Model": result["name"],
                **result["test_metrics"],
                "Training ROC AUC": result["training_auc"],
                "CV ROC AUC Mean": result["cv_mean"],
                "CV ROC AUC Std": result["cv_std"],
                "Training-CV Gap": result["gap"]
            }
            for result in [rf_result, xgb_result]
        ]).round(4).to_markdown(index=False),
        "\n### Random Forest OOB score",
        f"- OOB score: {rf_oob:.4f}",
        "\n### Cross-validation method",
        (
            "- Used 5-fold StratifiedKFold with shuffle=True "
            "and random_state=42. ROC AUC was used as the "
            "cross-validation scoring metric."
        ),
        (
            "- The training-CV gap is training ROC AUC minus "
            "mean cross-validation ROC AUC. A larger positive "
            "gap can indicate overfitting."
        )
    ]

    with open(REPORT_PATH, "a", encoding="utf-8") as file:
        file.write("\n".join(report_lines) + "\n")

    print("\nSAVED MODELS")
    print(models_dir / "random_forest_baseline.pkl")
    print(models_dir / "xgboost_baseline.pkl")

    print("\nUPDATED REPORT")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
