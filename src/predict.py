
from pathlib import Path
import sys

import joblib
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_features

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"

SEGMENTS_PATH = DATA_DIR / "customer_segments.csv"

# Selected threshold from Task 6
RISK_THRESHOLD = 0.2


def load_model(version):
    """
    Load a saved model version: v1 or v2.
    """

    model_files = {
        "v1": "model_v1.pkl",
        "v2": "model_v2.pkl"
    }

    if version not in model_files:
        raise ValueError("Version must be 'v1' or 'v2'.")

    model_path = MODELS_DIR / model_files[version]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def _prepare_prediction_data(order_df):
    """
    Apply the same feature engineering and column selection
    used during model training.
    """

    order_df = order_df.copy()

    if "customer_id" not in order_df.columns:
        raise ValueError("Input must contain customer_id.")

    # Apply existing feature engineering
    features = build_features(order_df)

    # Look up customer segments
    segments = pd.read_csv(SEGMENTS_PATH)

    segment_lookup = segments.set_index(
        "customer_id"
    )["segment"]

    features["segment"] = features["customer_id"].map(
        segment_lookup
    )

    if features["segment"].isna().any():
        raise ValueError(
            "Customer segment not found for one or more customers."
        )

    # Exclude the same columns used during training
    excluded_columns = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_date",
        "city",
        "membership_level"
    ]

    X = features.drop(
        columns=excluded_columns,
        errors="ignore"
    ).copy()

    # Convert boolean columns to integers
    for column in X.columns:
        if X[column].dtype == "bool":
            X[column] = X[column].astype(int)

    return X


def _predict_probabilities(model, order_df):
    """
    Generate refund-risk probabilities.
    """

    X = _prepare_prediction_data(order_df)

    # Match the exact feature columns used during training
    preprocessor = model.named_steps["preprocessor"]

    feature_columns = preprocessor.feature_names_in_

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    probabilities = model.predict_proba(X)[:, 1]

    return probabilities


def predict_one(order_dict):
    """
    Predict refund risk for one cleaned order.
    Returns the refund-risk probability.
    """

    order_df = pd.DataFrame([order_dict])

    model = load_model("v2")

    probabilities = _predict_probabilities(
        model,
        order_df
    )

    return float(probabilities[0])


def predict_batch(input_csv, output_csv):
    """
    Predict refund risk for multiple cleaned orders.
    Saves probabilities and risk classifications to a CSV.
    """

    input_path = Path(input_csv)

    if not input_path.is_absolute():
        input_path = ROOT / input_path

    output_path = Path(output_csv)

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    orders = pd.read_csv(input_path)

    model = load_model("v2")

    probabilities = _predict_probabilities(
        model,
        orders
    )

    orders["refund_risk_probability"] = probabilities

    orders["refund_risk_prediction"] = (
        probabilities >= RISK_THRESHOLD
    ).astype(int)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    orders.to_csv(
        output_path,
        index=False
    )

    print("\nBATCH PREDICTION COMPLETED")
    print("Input rows:", len(orders))
    print("Output file:", output_path)

    return orders
