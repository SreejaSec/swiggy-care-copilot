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

## Part B: Logistic Regression Baseline

### No-refund baseline
- Accuracy: 0.8938
- Accuracy is misleading because refund requests are the minority class. Predicting no refund for every order can achieve high accuracy while detecting no refund cases.

### Logistic regression test metrics
|   Accuracy |   Precision |   Recall |   F1 Score |   ROC AUC |
|-----------:|------------:|---------:|-----------:|----------:|
|    0.73875 |    0.245902 | 0.705882 |   0.364742 |  0.791641 |

### Confusion matrix
Rows = actual classes; columns = predicted classes.
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Part B: Random Forest and XGBoost

### Model comparison
| Model         |   Accuracy |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------|-----------:|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| RANDOM FOREST |     0.91   |      1      |   0.1529 | 0.2653 |    0.7478 |              1     |            0.7471 |           0.0157 |            0.2529 |
| XGBOOST       |     0.9088 |      0.7308 |   0.2235 | 0.3423 |    0.7473 |              0.991 |            0.7349 |           0.0076 |            0.2561 |

### Random Forest OOB score
- OOB score: 0.9012

### Cross-validation method
- Used 5-fold StratifiedKFold with shuffle=True and random_state=42. ROC AUC was used as the cross-validation scoring metric.
- The training-CV gap is training ROC AUC minus mean cross-validation ROC AUC. A larger positive gap can indicate overfitting.

# Part B: Customer segments and the refund-risk model

## Split
|   refund_requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

## Baselines and the right metric
- Always-no-refund test accuracy: 0.8938
- Accuracy is a poor measure because refund requests are the minority class. A model predicting no refund for every order can achieve high accuracy while detecting none of the refund cases.

### Logistic Regression confusion matrix
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Ensembles and cross-validation
| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------------|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| Logistic Regression |      0.2459 |   0.7059 | 0.3647 |    0.7916 |             0.7938 |            0.7649 |           0.0262 |            0.0289 |
| Random Forest       |      1      |   0.1529 | 0.2653 |    0.7492 |             1      |            0.748  |           0.0162 |            0.252  |
| XGBoost             |      0.7308 |   0.2235 | 0.3423 |    0.7473 |             0.991  |            0.7349 |           0.0076 |            0.2561 |

### Overfitting assessment
- **Logistic Regression:** training-CV gap = 0.0289. Small gap; limited evidence of overfitting.
- **Random Forest:** training-CV gap = 0.2520. Large gap; suggests substantial overfitting.
- **XGBoost:** training-CV gap = 0.2561. Large gap; suggests substantial overfitting.

# Part B: Customer segments and the refund-risk model

## Split
|   refund_requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

## Baselines and the right metric
- Always-no-refund test accuracy: 0.8938
- Accuracy is a poor measure because refund requests are the minority class. A model predicting no refund for every order can achieve high accuracy while detecting none of the refund cases.

### Logistic Regression confusion matrix
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Ensembles and cross-validation
| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------------|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| Logistic Regression |      0.2459 |   0.7059 | 0.3647 |    0.7916 |             0.7938 |            0.7649 |           0.0262 |            0.0289 |
| Random Forest       |      1      |   0.1529 | 0.2653 |    0.7492 |             1      |            0.748  |           0.0162 |            0.252  |
| XGBoost             |      0.7308 |   0.2235 | 0.3423 |    0.7473 |             0.991  |            0.7349 |           0.0076 |            0.2561 |

### Overfitting assessment
- **Logistic Regression:** training-CV gap = 0.0289. Small gap; limited evidence of overfitting.
- **Random Forest:** training-CV gap = 0.2520. Large gap; suggests substantial overfitting.
- **XGBoost:** training-CV gap = 0.2561. Large gap; suggests substantial overfitting.

# Part B: Customer segments and the refund-risk model

## Split
|   refund_requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

## Baselines and the right metric
- Always-no-refund test accuracy: 0.8938
- Accuracy is a poor measure because refund requests are the minority class. A model predicting no refund for every order can achieve high accuracy while detecting none of the refund cases.

### Logistic Regression confusion matrix
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Ensembles and cross-validation
| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------------|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| Logistic Regression |      0.2459 |   0.7059 | 0.3647 |    0.7916 |             0.7938 |            0.7649 |           0.0262 |            0.0289 |
| Random Forest       |      1      |   0.1529 | 0.2653 |    0.7492 |             1      |            0.748  |           0.0162 |            0.252  |
| XGBoost             |      0.7308 |   0.2235 | 0.3423 |    0.7473 |             0.991  |            0.7349 |           0.0076 |            0.2561 |

### Overfitting assessment
- **Logistic Regression:** training-CV gap = 0.0289. Small gap; limited evidence of overfitting.
- **Random Forest:** training-CV gap = 0.2520. Large gap; suggests substantial overfitting.
- **XGBoost:** training-CV gap = 0.2561. Large gap; suggests substantial overfitting.

# Part B: Customer segments and the refund-risk model

## Split
|   refund_requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

## Baselines and the right metric
- Always-no-refund test accuracy: 0.8938
- Accuracy is a poor measure because refund requests are the minority class. A model predicting no refund for every order can achieve high accuracy while detecting none of the refund cases.

### Logistic Regression confusion matrix
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Ensembles and cross-validation
| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------------|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| Logistic Regression |      0.2459 |   0.7059 | 0.3647 |    0.7916 |             0.7938 |            0.7649 |           0.0262 |            0.0289 |
| Random Forest       |      1      |   0.1529 | 0.2653 |    0.7492 |             1      |            0.748  |           0.0162 |            0.252  |
| XGBoost             |      0.7308 |   0.2235 | 0.3423 |    0.7473 |             0.991  |            0.7349 |           0.0076 |            0.2561 |

### Overfitting assessment
- **Logistic Regression:** training-CV gap = 0.0289. Small gap; limited evidence of overfitting.
- **Random Forest:** training-CV gap = 0.2520. Large gap; suggests substantial overfitting.
- **XGBoost:** training-CV gap = 0.2561. Large gap; suggests substantial overfitting.

# Part B: Customer segments and the refund-risk model

## Split
|   refund_requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

## Baselines and the right metric
- Always-no-refund test accuracy: 0.8938
- Accuracy is a poor measure because refund requests are the minority class. A model predicting no refund for every order can achieve high accuracy while detecting none of the refund cases.

### Logistic Regression confusion matrix
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Ensembles and cross-validation
| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------------|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| Logistic Regression |      0.2459 |   0.7059 | 0.3647 |    0.7916 |             0.7938 |            0.7649 |           0.0262 |            0.0289 |
| Random Forest       |      1      |   0.1529 | 0.2653 |    0.7492 |             1      |            0.748  |           0.0162 |            0.252  |
| XGBoost             |      0.7308 |   0.2235 | 0.3423 |    0.7473 |             0.991  |            0.7349 |           0.0076 |            0.2561 |

### Overfitting assessment
- **Logistic Regression:** training-CV gap = 0.0289. Small gap; limited evidence of overfitting.
- **Random Forest:** training-CV gap = 0.2520. Large gap; suggests substantial overfitting.
- **XGBoost:** training-CV gap = 0.2561. Large gap; suggests substantial overfitting.

# Part B: Customer segments and the refund-risk model

## Split
|   refund_requested |   Training |   Testing |
|-------------------:|-----------:|----------:|
|                  0 |       2858 |       715 |
|                  1 |        342 |        85 |

## Baselines and the right metric
- Always-no-refund test accuracy: 0.8938
- Accuracy is a poor measure because refund requests are the minority class. A model predicting no refund for every order can achieve high accuracy while detecting none of the refund cases.

### Logistic Regression confusion matrix
|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           531 |           184 |
| Actual 1 |            25 |            60 |

## Ensembles and cross-validation
| Model               |   Precision |   Recall |     F1 |   ROC AUC |   Training ROC AUC |   CV ROC AUC Mean |   CV ROC AUC Std |   Training-CV Gap |
|:--------------------|------------:|---------:|-------:|----------:|-------------------:|------------------:|-----------------:|------------------:|
| Logistic Regression |      0.2459 |   0.7059 | 0.3647 |    0.7916 |             0.7938 |            0.7649 |           0.0262 |            0.0289 |
| Random Forest       |      1      |   0.1529 | 0.2653 |    0.7492 |             1      |            0.748  |           0.0162 |            0.252  |
| XGBoost             |      0.7308 |   0.2235 | 0.3423 |    0.7473 |             0.991  |            0.7349 |           0.0076 |            0.2561 |

### Overfitting assessment
- **Logistic Regression:** training-CV gap = 0.0289. Small gap; limited evidence of overfitting.
- **Random Forest:** training-CV gap = 0.2520. Large gap; suggests substantial overfitting.
- **XGBoost:** training-CV gap = 0.2561. Large gap; suggests substantial overfitting.

## Task 6: Threshold Selection and Cost Analysis

Champion Model: XGBoost

False Positive Cost: ₹15  
False Negative Cost: ₹120

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 642 | 73 | 47 | 38 | 0.3423 | 0.4471 | 0.3878 | ₹6,735 |
| 0.3 | 693 | 22 | 55 | 30 | 0.5769 | 0.3529 | 0.4380 | ₹6,930 |
| 0.4 | 704 | 11 | 62 | 23 | 0.6765 | 0.2706 | 0.3866 | ₹7,605 |
| 0.5 | 710 | 5 | 68 | 17 | 0.7727 | 0.2000 | 0.3178 | ₹8,235 |

Selected RISK_THRESHOLD: 0.2

Minimum Total Cost: ₹6,735

The threshold of 0.2 was selected because it produced the lowest total cost. False negatives are more expensive than false positives.

Limitation: The threshold was selected using the test-set cost comparison, so its estimated performance may be optimistic. A separate validation set would provide a more independent threshold selection.
