
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.text import preprocess


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "tickets.csv"
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Load ticket dataset
    df = pd.read_csv(DATA_PATH)

    X = df["ticket_text"]
    y = df["category"]

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("TRAINING SUMMARY")
    print("Training tickets:", len(X_train))
    print("Testing tickets:", len(X_test))

    print("\nTraining class counts:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class counts:")
    print(y_test.value_counts().sort_index())

    # TF-IDF + Logistic Regression pipeline
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=preprocess,
                lowercase=False,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=5.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    # Fit vectoriser and classifier on training tickets only
    pipeline.fit(X_train, y_train)

    # Test predictions
    y_pred = pipeline.predict(X_test)

    # Per-class metrics
    labels = sorted(y.unique())

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    # Macro F1
    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    print("TEST MACRO-F1:", round(macro_f1, 4))

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    print("\nCONFUSION MATRIX")
    print("Category order:", labels)
    print(cm)

    # Save fitted pipeline
    model_path = MODELS_DIR / "ticket_tfidf_v1.pkl"

    joblib.dump(pipeline, model_path)

    print("\nSaved model:", model_path)

    # Save test predictions for Task 6 error analysis
    error_df = pd.DataFrame({
        "ticket_text": X_test.values,
        "true_category": y_test.values,
        "predicted_category": y_pred
    })

    error_path = PROCESSED_DIR / "ticket_tfidf_test_predictions.csv"

    error_df.to_csv(error_path, index=False)

    print("Saved test predictions:", error_path)

    # Verify confusion matrix row totals
    print("\nCONFUSION MATRIX ROW TOTALS:")
    print(cm.sum(axis=1))

    if macro_f1 >= 0.85:
        print("\nACCEPTANCE TARGET MET: Macro-F1 >= 0.85")
    else:
        print("\nACCEPTANCE TARGET NOT MET: Macro-F1 < 0.85")


if __name__ == "__main__":
    main()
