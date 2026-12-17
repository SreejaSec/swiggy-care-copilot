
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data" / "processed" / "orders_features.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORT_PATH = ROOT / "docs" / "modelling_report.md"

CUSTOMER_COLUMNS = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days"
]

FINAL_K = 3


def build_customer_table(df):
    """Create one row per customer."""

    required = ["customer_id"] + CUSTOMER_COLUMNS

    customer_table = (
        df[required]
        .groupby("customer_id", as_index=False)
        .first()
    )

    if len(customer_table) != 1048:
        raise ValueError(
            f"Expected 1048 customers, found {len(customer_table)}"
        )

    if customer_table[CUSTOMER_COLUMNS].isnull().sum().sum() > 0:
        raise ValueError("Missing customer-level values found.")

    return customer_table


def evaluate_kmeans(customer_table):
    """Evaluate K-Means for K=2 through K=6."""

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(
        customer_table[CUSTOMER_COLUMNS]
    )

    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette Score": silhouette_score(
                X_scaled, labels
            )
        })

    return pd.DataFrame(results)


def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_PATH)

    # 1. Build customer-level table
    customer_table = build_customer_table(df)

    print("Unique customers:", len(customer_table))

    # 2. Evaluate K values
    evaluation = evaluate_kmeans(customer_table)

    print("\nK-MEANS EVALUATION")
    print(evaluation.to_string(index=False))

    # 3. Fit final scaler and K-Means model
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        customer_table[CUSTOMER_COLUMNS]
    )

    kmeans = KMeans(
        n_clusters=FINAL_K,
        random_state=42,
        n_init=10
    )

    customer_table["segment"] = kmeans.fit_predict(X_scaled)

    # 4. Save customer-to-segment mapping
    segment_mapping = customer_table[
        ["customer_id", "segment"]
    ].copy()

    mapping_path = PROCESSED_DIR / "customer_segments.csv"
    segment_mapping.to_csv(mapping_path, index=False)

    # 5. Join segments to order-level features
    orders_model = df.merge(
        segment_mapping,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    if orders_model["segment"].isnull().any():
        raise ValueError("Some orders have no assigned segment.")

    orders_model["segment"] = (
        orders_model["segment"].astype(int)
    )

    orders_path = PROCESSED_DIR / "orders_model.csv"
    orders_model.to_csv(orders_path, index=False)

    # 6. Create customer profiles
    customer_profile = (
        customer_table.groupby("segment")
        .agg(
            customer_count=("customer_id", "nunique"),
            orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            customer_tenure_days=("customer_tenure_days", "mean")
        )
    )

    refund_profile = (
        orders_model.groupby("segment")["refund_requested"]
        .mean()
        .mul(100)
        .rename("refund_rate_percent")
    )

    profile = customer_profile.join(refund_profile)

    segment_names = {
    0: "New and Occasional Customers",
    1: "Frequent Loyal Customers",
    2: "Premium High-Value Customers"
    }

    profile.insert(
    0,
    "segment_name",
    profile.index.map(segment_names)
    )

    print("\nCUSTOMER SEGMENT PROFILES")
    print(profile.round(3).to_string())

    # 7. Save scaler and K-Means model together
    segmenter_path = MODELS_DIR / "segmenter.pkl"

    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "customer_columns": CUSTOMER_COLUMNS,
            "n_clusters": FINAL_K
        },
        segmenter_path
    )

    # 8. Write report
    report = [
        "# Part B: Customer Segments and Refund-Risk Model",
        "",
        "## K-Means evaluation",
        evaluation.to_markdown(index=False),
        "",
        "K=3 was selected because it produced the highest "
        "silhouette score (0.7000), indicating better cluster "
        "separation and cohesion. The inertia also dropped "
        "substantially from K=2 to K=3, while further reductions "
        "were smaller. Increasing K beyond 3 reduced the "
        "silhouette score.",
        "",
        "## Customer segment profiles",
        profile.round(3).to_markdown(),
        "",
        "Three customer segments were created using standardized "
        "customer activity, average order value and tenure.",
        ""
    ]

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("\nSAVED FILES")
    print(mapping_path)
    print(orders_path)
    print(segmenter_path)
    print(REPORT_PATH)

    print("\nJoined orders shape:", orders_model.shape)
    print("Unassigned orders:", orders_model["segment"].isnull().sum())


if __name__ == "__main__":
    main()
