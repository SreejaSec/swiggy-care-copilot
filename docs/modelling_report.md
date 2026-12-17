# Part B: Customer Segments and Refund-Risk Model

## K-Means evaluation
|   K |   Inertia |   Silhouette Score |
|----:|----------:|-------------------:|
|   2 |  1473.63  |           0.533694 |
|   3 |   465.906 |           0.700049 |
|   4 |   362.448 |           0.58247  |
|   5 |   305.233 |           0.577652 |
|   6 |   260.35  |           0.491857 |

K=3 was selected because it produced the highest silhouette score (0.7000), indicating better cluster separation and cohesion. The inertia also dropped substantially from K=2 to K=3, while further reductions were smaller. Increasing K beyond 3 reduced the silhouette score.

## Customer segment profiles
|   segment | segment_name                 |   customer_count |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate_percent |
|----------:|:-----------------------------|-----------------:|------------------:|----------------------:|-----------------------:|----------------------:|
|         0 | New and Occasional Customers |              366 |             2.221 |               325.948 |                 60.986 |                11.407 |
|         1 | Frequent Loyal Customers     |              412 |            14.005 |               278.585 |                704.573 |                 9.904 |
|         2 | Premium High-Value Customers |              270 |             5.122 |               740.004 |                510.993 |                12.778 |

Three customer segments were created using standardized customer activity, average order value and tenure.
