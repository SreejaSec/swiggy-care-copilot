
# Part A: Repository foundation, data audit, cleaning and feature engineering

## 1. Five-number summary

| Column | Minimum | Q1 | Median | Q3 | Maximum |
|---|---:|---:|---:|---:|---:|
| order_value_inr | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| actual_delivery_min | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 |
| restaurant_rating | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 |

order_value_inr is the most skewed variable, with skewness 12.5939. A few unusually high-value orders create a long right tail.

## 2. IQR outlier counts

| Column | Outliers |
|---|---:|
| order_value_inr | 410 |
| delivery_distance_km | 105 |
| actual_delivery_min | 105 |
| restaurant_rating | 23 |

Outliers are calculated using the 1.5 × IQR rule.

## 3. Correlation with refund_requested

| Column | Correlation |
|---|---:|
| actual_delivery_min | 0.332252 |
| restaurant_rating | -0.119980 |
| order_hour | 0.078369 |
| items_count | 0.050330 |
| avg_order_value_inr | 0.036616 |
| orders_last_90d | -0.036409 |
| customer_tenure_days | -0.017518 |
| delivery_distance_km | 0.016058 |
| promised_eta_min | 0.014324 |
| customer_age | -0.007210 |
| order_value_inr | 0.003169 |

Actual delivery time has the strongest positive correlation with refund requests.

## 4. Refund rates by category

### City tier

| City tier | Refund rate (%) |
|---|---:|
| Metro | 10.05 |
| Tier-2 | 13.10 |

### Payment mode

| Payment mode | Refund rate (%) |
|---|---:|
| Card | 10.77 |
| Cash on Delivery | 12.10 |
| UPI | 10.06 |
| Wallet | 11.33 |

### Weather

| Weather | Refund rate (%) |
|---|---:|
| Clear | 9.72 |
| Rain | 14.68 |

Rain has the highest refund rate.

## 5. Summary

Actual delivery time and restaurant rating show the strongest correlations with refund requests among the reported numeric variables. Correlation does not establish causation.
