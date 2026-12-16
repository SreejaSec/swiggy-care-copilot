
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/orders_clean.csv")

columns = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating"
]

# A. Five-number summary
print("\n===== FIVE-NUMBER SUMMARY =====")
summary = df[columns].describe().loc[
    ["min", "25%", "50%", "75%", "max"]
]
print(summary.to_string())

# Identify the most skewed column
print("\n===== SKEWNESS =====")
skewness = df[columns].skew().sort_values(
    key=lambda x: x.abs(), ascending=False
)
print(skewness.to_string())
print("\nMost skewed column:", skewness.index[0])

# B. IQR outlier counts
print("\n===== IQR OUTLIER COUNTS =====")

for col in columns:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    outliers = df[
        (df[col] < lower_fence) |
        (df[col] > upper_fence)
    ]

    print(f"{col}: {len(outliers)}")

# C. Correlation with refund_requested
print("\n===== REFUND CORRELATIONS =====")

numeric_df = df.select_dtypes(include="number")
correlations = numeric_df.corr()["refund_requested"]
correlations = correlations.drop("refund_requested")
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print(correlations.to_string())

# D. Refund rates by categories
print("\n===== REFUND RATES (%) =====")

for col in ["city_tier", "payment_mode", "weather"]:
    rates = df.groupby(col)["refund_requested"].mean() * 100

    print(f"\n{col}:")
    print(rates.round(2).to_string())
