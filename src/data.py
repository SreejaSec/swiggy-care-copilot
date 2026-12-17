
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"


def read_orders(path):
    """Read the raw orders CSV."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the raw tickets CSV."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return the required raw-data audit information."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(include="number")
    }


def clean_orders(df):
    """Clean orders without removing IQR outliers."""

    cleaned = df.drop_duplicates(keep="first").copy()

    # Parse dates explicitly using DD-MM-YYYY format.
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y",
        errors="raise"
    )

    # Fill missing values using the median.
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()

    cleaned["restaurant_rating"] = (
        cleaned["restaurant_rating"].fillna(rating_median)
    )
    cleaned["customer_age"] = (
        cleaned["customer_age"].fillna(age_median)
    )

    # Identify high-value orders using the IQR upper fence.
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + (1.5 * iqr)

    cleaned["is_high_value_order"] = (
        cleaned["order_value_inr"] > upper_fence
    )

    return cleaned.reset_index(drop=True)


def write_audit_report(audit):
    """Write the raw-data audit results to Markdown."""

    lines = [
        "# Raw Orders Data Audit",
        "",
        "## Dataset shape",
        f"- Rows: {audit['shape'][0]}",
        f"- Columns: {audit['shape'][1]}",
        "",
        "## Column data types",
        audit["dtypes"].rename("Data Type").to_frame().to_markdown(),
        "",
        "## Missing values per column",
        audit["missing"].rename("Missing Count").to_frame().to_markdown(),
        "",
        f"## Fully duplicated rows: {audit['duplicates']}",
        "",
        "## Numeric descriptive statistics",
        audit["describe"].to_markdown(),
        ""
    ]

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "data_audit.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Read original raw dataset.
    orders = read_orders(RAW_DIR / "orders.csv")

    # Audit before cleaning.
    audit = audit_orders(orders)
    write_audit_report(audit)

    # Clean the dataset.
    cleaned = clean_orders(orders)

    # Save processed dataset.
    output_path = PROCESSED_DIR / "orders_clean.csv"
    cleaned.to_csv(output_path, index=False)

    print("RAW DATA AUDIT")
    print("Shape:", audit["shape"])
    print("Duplicate rows:", audit["duplicates"])
    print("\nMissing values:")
    print(audit["missing"])

    print("\nCLEANING RESULTS")
    print("Cleaned shape:", cleaned.shape)
    print("Missing values after cleaning:", cleaned.isna().sum().sum())
    print("Unique order IDs:", cleaned["order_id"].nunique())
    print("High-value orders:", cleaned["is_high_value_order"].sum())

    print("\nSaved:", output_path)
    print("Saved:", DOCS_DIR / "data_audit.md")


if __name__ == "__main__":
    main()
