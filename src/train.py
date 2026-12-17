
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "orders_model.csv"
REPORT_PATH = ROOT / "docs" / "modelling_report.md"
MODELS_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def prepare_data():
    df = pd.read_csv(DATA_PATH)

    y = df["refund_requested"].astype(int)

    # Exclude identifiers, target, and raw categorical columns
    excluded_columns = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_date",
        "city",
        "membership_level"
    ]

    X = df.drop(columns=excluded_columns, errors="ignore").copy()

    # Segment must be one-hot encoded as required
    categorical_columns = ["segment", "distance_band"]

    numeric_columns = [
        column for column in X.columns
        if column not in categorical_columns
    ]

    # Convert boolean columns to integers
    for column in numeric_columns:
        if X[column].dtype == "bool":
            X[column] = X[column].astype(int)

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return df, X_train, X_test, y_train, y_test, preprocessor


def evaluate_model(name, model, X_train, X_test, y_train, y_test, cv):
    # Fit using training data only
    model.fit(X_train, y_train)

    # Test predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = {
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

    # Training ROC AUC
    train_probabilities = model.predict_proba(X_train)[:, 1]
    training_auc = roc_auc_score(y_train, train_probabilities)

    # Five-fold stratified cross-validation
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

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    print("\nTEST METRICS")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nTRAINING ROC AUC:", round(training_auc, 4))
    print("CV FOLD SCORES:", np.round(cv_scores, 4))
    print("CV MEAN ROC AUC:", round(cv_mean, 4))
    print("CV STD ROC AUC:", round(cv_std, 4))
    print("TRAINING-CV GAP:", round(gap, 4))

    return {
        "Model": name,
        **test_metrics,
        "Training ROC AUC": training_auc,
        "CV ROC AUC Mean": cv_mean,
        "CV ROC AUC Std": cv_std,
        "Training-CV Gap": gap
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    (
        df,
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = prepare_data()

    print("\nPART B: CUSTOMER SEGMENTS AND THE REFUND-RISK MODEL")

    print("\nSPLIT SUMMARY")
    print("Total orders:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    split_counts = pd.DataFrame({
        "Training": y_train.value_counts().sort_index(),
        "Testing": y_test.value_counts().sort_index()
    }).fillna(0).astype(int)

    split_counts.index.name = "refund_requested"

    print("\nCLASS COUNTS")
    print(split_counts)

    # Task 3: Always predict no refund
    baseline_predictions = np.zeros(len(y_test), dtype=int)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    print("\nALWAYS-NO-REFUND BASELINE")
    print("Accuracy:", round(baseline_accuracy, 4))

    # Logistic Regression
    logistic_regression = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    # Random Forest
    random_forest = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            oob_score=True,
            bootstrap=True,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    # XGBoost
    xgboost = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Evaluate all three models
    results = []

    models = [
        ("Logistic Regression", logistic_regression),
        ("Random Forest", random_forest),
        ("XGBoost", xgboost)
    ]

    for name, model in models:
        result = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            cv
        )

        results.append(result)

        # Save the fitted untuned baseline model
        if name == "Random Forest":
            joblib.dump(
                model,
                MODELS_DIR / "random_forest_baseline.pkl"
            )

            oob_score = (
                model.named_steps["classifier"].oob_score_
            )

            print("\nRANDOM FOREST OOB SCORE:", round(oob_score, 4))

        elif name == "Logistic Regression":
            joblib.dump(
                model,
                MODELS_DIR / "logistic_regression_baseline.pkl"
            )

        elif name == "XGBoost":
            joblib.dump(
                model,
                MODELS_DIR / "xgboost_baseline.pkl"
            )

    # Combined comparison table
    comparison = pd.DataFrame(results)

    print("\nCOMBINED MODEL COMPARISON")
    print(comparison.round(4).to_string(index=False))

    # Logistic regression confusion matrix
    logistic_predictions = logistic_regression.predict(X_test)

    logistic_matrix = confusion_matrix(
        y_test,
        logistic_predictions
    )

    confusion_table = pd.DataFrame(
        logistic_matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    print("\nLOGISTIC REGRESSION CONFUSION MATRIX")
    print(confusion_table)

    # Overfitting observations
    overfitting_lines = []

    for result in results:
        gap = result["Training-CV Gap"]

        if gap > 0.10:
            observation = "Large gap; suggests substantial overfitting."
        elif gap > 0.05:
            observation = "Moderate gap; suggests some overfitting."
        else:
            observation = "Small gap; limited evidence of overfitting."

        overfitting_lines.append(
            f"- **{result['Model']}:** training-CV gap "
            f"= {gap:.4f}. {observation}"
        )

    # Report content
    report = [
        "\n# Part B: Customer segments and the refund-risk model",
        "\n## Split",
        split_counts.to_markdown(),
        "\n## Baselines and the right metric",
        f"- Always-no-refund test accuracy: {baseline_accuracy:.4f}",
        (
            "- Accuracy is a poor measure because refund requests "
            "are the minority class. A model predicting no refund "
            "for every order can achieve high accuracy while "
            "detecting none of the refund cases."
        ),
        "\n### Logistic Regression confusion matrix",
        confusion_table.to_markdown(),
        "\n## Ensembles and cross-validation",
        comparison.round(4).to_markdown(index=False),
        "\n### Overfitting assessment",
        *overfitting_lines
    ]

    with open(REPORT_PATH, "a", encoding="utf-8") as file:
        file.write("\n".join(report) + "\n")

    print("\nSAVED BASELINE MODELS")
    print("Logistic Regression")
    print("Random Forest")
    print("XGBoost")

    print("\nUPDATED REPORT:", REPORT_PATH)


if __name__ == "__main__":
    main()
