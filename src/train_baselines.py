
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "orders_model.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "split_indices.csv"
MODEL_PATH = ROOT / "models" / "logistic_regression_baseline.pkl"
REPORT_PATH = ROOT / "docs" / "modelling_report.md"


def main():
    df = pd.read_csv(DATA_PATH)
    split = pd.read_csv(SPLIT_PATH)

    # Reconstruct the exact saved train/test split
    train_idx = split.loc[split["split"] == "train", "row_index"].astype(int)
    test_idx = split.loc[split["split"] == "test", "row_index"].astype(int)

    # Target
    y = df["refund_requested"].astype(int)

    # Exclude identifiers and raw categorical columns
    excluded = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_date",
        "city",
        "membership_level"
    ]

    X = df.drop(columns=excluded, errors="ignore").copy()

    # Segment and distance band are categorical
    categorical_columns = ["segment", "distance_band"]

    # Keep all other columns as numeric features
    numeric_columns = [
        col for col in X.columns if col not in categorical_columns
    ]

    # Ensure boolean columns are numeric
    for col in numeric_columns:
        if X[col].dtype == "bool":
            X[col] = X[col].astype(int)

    X_train = X.loc[train_idx].copy()
    X_test = X.loc[test_idx].copy()

    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]

    # Preprocessing is fitted inside the training pipeline only
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", __import__("sklearn").preprocessing.OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # No-refund baseline: predict class 0 for every test order
    baseline_predictions = [0] * len(y_test)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    # Train logistic regression
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    matrix = confusion_matrix(y_test, predictions)

    # Save trained baseline model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # Prepare report section
    report = [
        "\n## Part B: Logistic Regression Baseline",
        "\n### No-refund baseline",
        f"- Accuracy: {baseline_accuracy:.4f}",
        (
            "- Accuracy is misleading because refund requests are "
            "the minority class. Predicting no refund for every order "
            "can achieve high accuracy while detecting no refund cases."
        ),
        "\n### Logistic regression test metrics",
        pd.DataFrame(
            [results]
        ).to_markdown(index=False),
        "\n### Confusion matrix",
        "Rows = actual classes; columns = predicted classes.",
        pd.DataFrame(
            matrix,
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"]
        ).to_markdown(),
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "a", encoding="utf-8") as file:
        file.write("\n".join(report) + "\n")

    print("\nNO-REFUND BASELINE")
    print("Accuracy:", round(baseline_accuracy, 4))

    print("\nLOGISTIC REGRESSION TEST METRICS")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nSAVED MODEL:", MODEL_PATH)
    print("UPDATED REPORT:", REPORT_PATH)


if __name__ == "__main__":
    main()
