
import pandas as pd


def build_features(df):
    """
    Build features from cleaned Swiggy orders.
    """

    features = df.copy()

    # 1. Date-time features
    features["order_date"] = pd.to_datetime(features["order_date"])

    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.day_of_week
    features["is_weekend"] = (
        features["order_dayofweek"] >= 5
    )

    # 2. Derived features
    features["delay_min"] = (
        features["actual_delivery_min"]
        - features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"]
        / features["promised_eta_min"]
    )

    features["value_per_item"] = (
        features["order_value_inr"]
        / features["items_count"]
    )

    # 3. Distance bands
    distance_bins = [
        0, 2, 4, 6, 8, 10, 12, 14.1
    ]

    distance_labels = [
        "0-2 km",
        "2-4 km",
        "4-6 km",
        "6-8 km",
        "8-10 km",
        "10-12 km",
        "12-14 km"
    ]

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=distance_bins,
        labels=distance_labels,
        include_lowest=True
    )

    # 4. Ordinal membership encoding
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features["membership_level_code"] = (
        features["membership_level"].map(membership_mapping)
    )

    # 5. One-hot encoding
    nominal_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    features = pd.get_dummies(
        features,
        columns=nominal_columns,
        dtype=int
    )

    # Preserve identifiers and target
    return features


if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/orders_clean.csv"
    )

    result = build_features(df)

    result.to_csv(
        "data/processed/orders_features.csv",
        index=False
    )

    print("Feature engineering completed!")
    print("Shape:", result.shape)
    print("Missing values:", result.isnull().sum().sum())
    print("Distance band missing:", result["distance_band"].isnull().sum())
    print("Membership codes:")
    print(result["membership_level_code"].value_counts().sort_index())
    print("Saved: data/processed/orders_features.csv")
