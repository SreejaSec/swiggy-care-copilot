
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "processed" / "orders_model.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "split_indices.csv"

def main():
    df = pd.read_csv(INPUT_PATH)

    # Target variable
    y = df["refund_requested"].astype(int)

    # Exclude identifiers, target, and raw non-model columns
    excluded_columns = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_date",
        "city",
        "membership_level"
    ]

    # Keep numeric model features
    numeric_columns = [
        column for column in df.select_dtypes(include="number", exclude="bool").columns
        if column not in excluded_columns
        and column != "segment"
    ]

    X = df[numeric_columns].copy()

    # Convert boolean features to integers
    bool_columns = df.select_dtypes(include="bool").columns
    for column in bool_columns:
        if column not in excluded_columns:
            X[column] = df[column].astype(int)

    # One-hot encode customer segment and distance band
    categorical_features = pd.get_dummies(
        df[["segment", "distance_band"]].astype(str),
        columns=["segment", "distance_band"],
        dtype=int
    )

    X = pd.concat([X, categorical_features], axis=1)

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Save original row indices for consistent reuse
    split_indices = pd.DataFrame({
        "row_index": list(X_train.index) + list(X_test.index),
        "split": ["train"] * len(X_train) + ["test"] * len(X_test)
    })

    split_indices.to_csv(OUTPUT_PATH, index=False)

    print("\nDATASET")
    print("Total orders:", len(df))
    print("Total features:", X.shape[1])

    print("\nTRAINING SET")
    print("Rows:", len(X_train))
    print("Refund class counts:")
    print(y_train.value_counts().sort_index())

    print("\nTEST SET")
    print("Rows:", len(X_test))
    print("Refund class counts:")
    print(y_test.value_counts().sort_index())

    print("\nFEATURES")
    print("Segment one-hot columns:")
    print([column for column in X.columns if column.startswith("segment_")])

    print("\nSaved split indices:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
