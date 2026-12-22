
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "orders_model.csv"
REPORT_PATH = ROOT / "docs" / "modelling_report.md"
MODELS_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def prepare_data():

    df = pd.read_csv(DATA_PATH)

    y = df["refund_requested"].astype(int)

    # Exclude identifiers, target, and raw categorical columns
    excluded_columns = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_date",
        "city",
        "membership_level"
    ]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore"
    ).copy()

    # Segment and distance band are categorical
    categorical_columns = [
        "segment",
        "distance_band"
    ]

    numeric_columns = [
        column for column in X.columns
        if column not in categorical_columns
    ]

    # Convert boolean columns to integers
    for column in numeric_columns:
        if X[column].dtype == "bool":
            X[column] = X[column].astype(int)

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return (
        df,
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )


def evaluate_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    cv
):

    # Fit using training data only
    model.fit(X_train, y_train)

    # Test predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_test, probabilities
        )
    }

    # Training ROC AUC
    train_probabilities = model.predict_proba(
        X_train
    )[:, 1]

    training_auc = roc_auc_score(
        y_train,
        train_probabilities
    )

    # Five-fold stratified cross-validation
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    gap = training_auc - cv_mean

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    print("\nTEST METRICS")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nTRAINING ROC AUC:", round(training_auc, 4))
    print("CV FOLD SCORES:", np.round(cv_scores, 4))
    print("CV MEAN ROC AUC:", round(cv_mean, 4))
    print("CV STD ROC AUC:", round(cv_std, 4))
    print("TRAINING-CV GAP:", round(gap, 4))

    return {
        "Model": name,
        **test_metrics,
        "Training ROC AUC": training_auc,
        "CV ROC AUC Mean": cv_mean,
        "CV ROC AUC Std": cv_std,
        "Training-CV Gap": gap
    }


def run_tuning(
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test,
    cv
):

    print("\n" + "=" * 60)
    print("PART B: TASK 5 - TUNING")
    print("=" * 60)

    # Average Precision is suitable for this imbalanced dataset
    scoring_metric = "average_precision"

    # --------------------------------------------------------
    # 1. RANDOM FOREST - GRID SEARCH
    # --------------------------------------------------------

    rf_pipeline_tuning = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            oob_score=True,
            bootstrap=True,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    rf_param_grid = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [None, 8, 16],
        "classifier__min_samples_split": [2, 5, 10]
    }

    rf_grid = GridSearchCV(
        estimator=rf_pipeline_tuning,
        param_grid=rf_param_grid,
        scoring=scoring_metric,
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=1
    )

    print("\nTraining Random Forest GridSearchCV...")

    rf_grid.fit(X_train, y_train)

    best_rf = rf_grid.best_estimator_

    rf_probabilities = best_rf.predict_proba(
        X_test
    )[:, 1]

    rf_predictions = best_rf.predict(X_test)

    print("\nRANDOM FOREST GRID SEARCH RESULTS")

    print(
        "Parameter combinations:",
        len(rf_grid.cv_results_["params"])
    )

    print("Best parameters:", rf_grid.best_params_)

    print(
        "Best CV Average Precision:",
        round(rf_grid.best_score_, 4)
    )

    print(
        "Test Precision:",
        round(precision_score(
            y_test, rf_predictions, zero_division=0
        ), 4)
    )

    print(
        "Test Recall:",
        round(recall_score(
            y_test, rf_predictions, zero_division=0
        ), 4)
    )

    print(
        "Test F1:",
        round(f1_score(
            y_test, rf_predictions, zero_division=0
        ), 4)
    )

    print(
        "Test ROC AUC:",
        round(roc_auc_score(
            y_test, rf_probabilities
        ), 4)
    )

    # --------------------------------------------------------
    # 2. XGBOOST - RANDOMIZED SEARCH
    # --------------------------------------------------------

    xgb_pipeline_tuning = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    xgb_param_distributions = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__learning_rate": [0.02, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5]
    }

    xgb_random = RandomizedSearchCV(
        estimator=xgb_pipeline_tuning,
        param_distributions=xgb_param_distributions,
        n_iter=12,
        scoring=scoring_metric,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        verbose=1
    )

    print("\nTraining XGBoost RandomizedSearchCV...")

    xgb_random.fit(X_train, y_train)

    best_xgb = xgb_random.best_estimator_

    xgb_probabilities = best_xgb.predict_proba(
        X_test
    )[:, 1]

    xgb_predictions = best_xgb.predict(X_test)

    print("\nXGBOOST RANDOMIZED SEARCH RESULTS")

    print("Parameter combinations evaluated:", 12)

    print("Best parameters:", xgb_random.best_params_)

    print(
        "Best CV Average Precision:",
        round(xgb_random.best_score_, 4)
    )

    print(
        "Test Precision:",
        round(precision_score(
            y_test, xgb_predictions, zero_division=0
        ), 4)
    )

    print(
        "Test Recall:",
        round(recall_score(
            y_test, xgb_predictions, zero_division=0
        ), 4)
    )

    print(
        "Test F1:",
        round(f1_score(
            y_test, xgb_predictions, zero_division=0
        ), 4)
    )

    print(
        "Test ROC AUC:",
        round(roc_auc_score(
            y_test, xgb_probabilities
        ), 4)
    )

    # --------------------------------------------------------
    # 3. SELECT CHAMPION USING CV SCORE
    # --------------------------------------------------------

    print("\nTUNED MODEL COMPARISON")

    print(
        "Random Forest CV Average Precision:",
        round(rf_grid.best_score_, 4)
    )

    print(
        "XGBoost CV Average Precision:",
        round(xgb_random.best_score_, 4)
    )

    # Champion is selected using CV score, not test metrics
    if rf_grid.best_score_ >= xgb_random.best_score_:

        champion_model = best_rf
        champion_name = "Random Forest"
        champion_cv_score = rf_grid.best_score_

    else:

        champion_model = best_xgb
        champion_name = "XGBoost"
        champion_cv_score = xgb_random.best_score_

    print("\nCHAMPION MODEL")

    print(
        "Selected using 5-fold CV Average Precision:",
        champion_name
    )

    print(
        "Champion CV Average Precision:",
        round(champion_cv_score, 4)
    )

    print("\nTask 5 completed.")

    return (
        champion_model,
        champion_name,
        champion_cv_score,
        rf_grid,
        xgb_random
    )


def main():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    (
        df,
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = prepare_data()

    print("\nPART B: CUSTOMER SEGMENTS AND THE REFUND-RISK MODEL")

    print("\nSPLIT SUMMARY")

    print("Total orders:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    split_counts = pd.DataFrame({
        "Training": y_train.value_counts().sort_index(),
        "Testing": y_test.value_counts().sort_index()
    }).fillna(0).astype(int)

    split_counts.index.name = "refund_requested"

    print("\nCLASS COUNTS")
    print(split_counts)

    # Task 3: Always predict no refund
    baseline_predictions = np.zeros(
        len(y_test),
        dtype=int
    )

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    print("\nALWAYS-NO-REFUND BASELINE")
    print("Accuracy:", round(baseline_accuracy, 4))

    # Logistic Regression
    logistic_regression = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    # Random Forest
    random_forest = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            oob_score=True,
            bootstrap=True,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    # XGBoost
    xgboost = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Evaluate all three models
    results = []

    models = [
        ("Logistic Regression", logistic_regression),
        ("Random Forest", random_forest),
        ("XGBoost", xgboost)
    ]

    for name, model in models:

        result = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            cv
        )

        results.append(result)

        # Save fitted untuned baseline models
        if name == "Random Forest":

            joblib.dump(
                model,
                MODELS_DIR / "random_forest_baseline.pkl"
            )

            oob_score = (
                model.named_steps["classifier"].oob_score_
            )

            print(
                "\nRANDOM FOREST OOB SCORE:",
                round(oob_score, 4)
            )

        elif name == "Logistic Regression":

            joblib.dump(
                model,
                MODELS_DIR / "logistic_regression_baseline.pkl"
            )

        elif name == "XGBoost":

            joblib.dump(
                model,
                MODELS_DIR / "xgboost_baseline.pkl"
            )
    # ============================================================
    # TASK 9: MODEL VERSIONING
    # ============================================================

    # Save the best untuned baseline model as model_v1.pkl
    joblib.dump(
        logistic_regression,
        MODELS_DIR / "model_v1.pkl"
    )

    print("\nSaved baseline model: models/model_v1.pkl")
    # Combined comparison table
    comparison = pd.DataFrame(results)

    print("\nCOMBINED MODEL COMPARISON")
    print(comparison.round(4).to_string(index=False))

    # Logistic Regression confusion matrix
    logistic_predictions = logistic_regression.predict(X_test)

    logistic_matrix = confusion_matrix(
        y_test,
        logistic_predictions
    )

    confusion_table = pd.DataFrame(
        logistic_matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    print("\nLOGISTIC REGRESSION CONFUSION MATRIX")
    print(confusion_table)

    # Overfitting observations
    overfitting_lines = []

    for result in results:

        gap = result["Training-CV Gap"]

        if gap > 0.10:
            observation = (
                "Large gap; suggests substantial overfitting."
            )

        elif gap > 0.05:
            observation = (
                "Moderate gap; suggests some overfitting."
            )

        else:
            observation = (
                "Small gap; limited evidence of overfitting."
            )

        overfitting_lines.append(
            f"- **{result['Model']}:** training-CV gap "
            f"= {gap:.4f}. {observation}"
        )

    # Report content for Tasks 1-4
    report = [
        "\n# Part B: Customer segments and the refund-risk model",
        "\n## Split",
        split_counts.to_markdown(),
        "\n## Baselines and the right metric",
        f"- Always-no-refund test accuracy: {baseline_accuracy:.4f}",
        (
            "- Accuracy is a poor measure because refund requests "
            "are the minority class. A model predicting no refund "
            "for every order can achieve high accuracy while "
            "detecting none of the refund cases."
        ),
        "\n### Logistic Regression confusion matrix",
        confusion_table.to_markdown(),
        "\n## Ensembles and cross-validation",
        comparison.round(4).to_markdown(index=False),
        "\n### Overfitting assessment",
        *overfitting_lines
    ]

    with open(
        REPORT_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report) + "\n")

    print("\nSAVED BASELINE MODELS")
    print("Logistic Regression")
    print("Random Forest")
    print("XGBoost")

    print("\nUPDATED REPORT:", REPORT_PATH)

    # --------------------------------------------------------
    # PART B - TASK 5: TUNING
    # --------------------------------------------------------

    (
        champion_model,
        champion_name,
        champion_cv_score,
        rf_grid,
        xgb_random
      ) = run_tuning(
        preprocessor,
        X_train,
        X_test,
        y_train,
        y_test,
        cv
    )
    # Save the tuned champion model as model_v2.pkl
    joblib.dump(
        champion_model,
        MODELS_DIR / "model_v2.pkl"
    )

    print("\nSaved champion model: models/model_v2.pkl")

    # =======================================================
    # TASK 6: THRESHOLD SELECTION AND COST ANALYSIS
    # =======================================================

    print("\n" + "=" * 55)
    print("TASK 6: THRESHOLD SELECTION AND COST ANALYSIS")
    print("=" * 55)

    probabilities = champion_model.predict_proba(X_test)[:, 1]

    # Predict refund probabilities using the champion model
    probabilities = champion_model.predict_proba(X_test)[:, 1]

    thresholds = [0.2, 0.3, 0.4, 0.5]

    FP_COST = 15
    FN_COST = 120

    threshold_results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn = np.sum((y_test == 0) & (predictions == 0))
        fp = np.sum((y_test == 0) & (predictions == 1))
        fn = np.sum((y_test == 1) & (predictions == 0))
        tp = np.sum((y_test == 1) & (predictions == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0
        )

        total_cost = (fp * FP_COST) + (fn * FN_COST)

        threshold_results.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "cost": total_cost
        })

    print("\nTHRESHOLD COMPARISON")

    for result in threshold_results:
        print(
            f"\nThreshold: {result['threshold']}"
            f"\nTN: {result['TN']} | FP: {result['FP']}"
            f"\nFN: {result['FN']} | TP: {result['TP']}"
            f"\nPrecision: {result['precision']:.4f}"
            f"\nRecall: {result['recall']:.4f}"
            f"\nF1 Score: {result['f1']:.4f}"
            f"\nTotal Cost: Rs. {result['cost']}"
        )

    # Select threshold with the lowest total cost
    best_threshold = min(
        threshold_results,
        key=lambda result: (result["cost"], -result["recall"])
    )

    RISK_THRESHOLD = best_threshold["threshold"]

    print("\nSELECTED RISK THRESHOLD")
    print("Champion Model:", champion_name)
    print("Selected Threshold:", RISK_THRESHOLD)
    print("Minimum Total Cost: Rs.", best_threshold["cost"])

    # TASK 7: REGULARIZATION AND MODEL INTERPRETATION

    print("\n" + "=" * 60)
    print("TASK 7: REGULARIZATION AND MODEL INTERPRETATION")
    print("=" * 60)

       # Logistic Regression L2
    l2_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            l1_ratio=0.0,
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        ))
    ])

    l2_model.fit(X_train, y_train)

    # Logistic Regression L1
    l1_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            l1_ratio=1.0,
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=42
        ))
    ])

    l1_model.fit(X_train, y_train)

    feature_names = l2_model.named_steps["preprocessor"].get_feature_names_out()

    l2_coefficients = l2_model.named_steps["classifier"].coef_[0]
    l1_coefficients = l1_model.named_steps["classifier"].coef_[0]

    l2_zero_count = int(np.sum(l2_coefficients == 0))
    l1_zero_count = int(np.sum(l1_coefficients == 0))

    removed_features = [
        feature_names[i]
        for i, coefficient in enumerate(l1_coefficients)
        if coefficient == 0
    ]

    print("\nLOGISTIC REGRESSION REGULARIZATION")
    print("L2 exact zero coefficients:", l2_zero_count)
    print("L1 exact zero coefficients:", l1_zero_count)
    print("Features removed by L1:", removed_features)

    # Random Forest impurity importance
    rf_best = rf_grid.best_estimator_
    rf_classifier = rf_best.named_steps["classifier"]

    rf_feature_names = rf_best.named_steps["preprocessor"].get_feature_names_out()
    impurity_importances = rf_classifier.feature_importances_

    top_indices = np.argsort(impurity_importances)[::-1][:10]

    print("\nRANDOM FOREST TOP 10 IMPURITY IMPORTANCE")

    top_features = []

    for index in top_indices:
        feature = rf_feature_names[index]
        importance = impurity_importances[index]

        top_features.append(feature)

        print(f"{feature}: {importance:.6f}")

    # Permutation importance on test set
    X_test_transformed = rf_best.named_steps["preprocessor"].transform(X_test)

    rf_permutation = permutation_importance(
        rf_classifier,
        X_test_transformed,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    permutation_results = []

    for index, feature in enumerate(rf_feature_names):
        if feature in top_features:
            permutation_results.append({
                "Feature": feature,
                "Mean Importance": rf_permutation.importances_mean[index],
                "Std": rf_permutation.importances_std[index]
            })

    permutation_df = pd.DataFrame(permutation_results)
    permutation_df = permutation_df.sort_values(
        by="Mean Importance",
        ascending=False
    )

    print("\nPERMUTATION IMPORTANCE - TOP 10 FEATURES")
    print(permutation_df.to_string(index=False))

    no_signal_features = permutation_df[
        permutation_df["Mean Importance"] <= 0
    ]["Feature"].tolist()

    print("\nNO-SIGNAL FEATURES:", no_signal_features)



    # ============================================================
    # TASK 8: FAIRNESS ANALYSIS
    # ============================================================

    print("\n" + "=" * 60)
    print("TASK 8: FAIRNESS ANALYSIS")
    print("=" * 60)

    # Predict refund risk using the selected threshold
    fairness_probabilities = champion_model.predict_proba(X_test)[:, 1]

    fairness_predictions = (
        fairness_probabilities >= RISK_THRESHOLD
    ).astype(int)

    # Keep original city tier and actual refund labels
    fairness_df = pd.DataFrame({
        "city_tier": np.where(
    df.loc[X_test.index, "city_tier_Metro"].values == 1,
    "Metro",
    "Tier-2"
),
        "actual": y_test,
        "predicted": fairness_predictions
    })

    fairness_results = []

    for group in ["Metro", "Tier-2"]:

        group_data = fairness_df[
            fairness_df["city_tier"] == group
        ]

        actual = group_data["actual"]
        predicted = group_data["predicted"]

        tp = ((actual == 1) & (predicted == 1)).sum()
        fp = ((actual == 0) & (predicted == 1)).sum()
        fn = ((actual == 1) & (predicted == 0)).sum()

        sample_size = len(group_data)
        positive_cases = int(actual.sum())

        risky_share = predicted.mean() if sample_size else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0

        fairness_results.append({
            "City Tier": group,
            "Sample Size": sample_size,
            "Positive Cases": positive_cases,
            "Risky Share": risky_share,
            "Recall": recall,
            "Precision": precision
        })

    fairness_table = pd.DataFrame(fairness_results)

    print(f"\nRisk threshold: {RISK_THRESHOLD}")
    print("\nFAIRNESS METRICS")
    print(fairness_table.to_string(index=False))

    # Calculate absolute gaps between Metro and Tier-2
    metro = fairness_table[
        fairness_table["City Tier"] == "Metro"
    ].iloc[0]

    tier2 = fairness_table[
        fairness_table["City Tier"] == "Tier-2"
    ].iloc[0]

    print("\nABSOLUTE GAPS BETWEEN GROUPS")

    gap_results = {}

    for metric in ["Risky Share", "Recall", "Precision"]:
        gap = abs(metro[metric] - tier2[metric])
        gap_results[metric] = gap
        print(f"{metric} gap: {gap:.4f}")

    # Append results to modelling report
    with open("docs/modelling_report.md", "a", encoding="utf-8") as report:

        report.write("\n\n### Task 8: Fairness Analysis\n\n")

        report.write(
            f"Fairness metrics were evaluated on the test set "
            f"using the champion model ({champion_name}) "
            f"at a risk threshold of {RISK_THRESHOLD}.\n\n"
        )

        report.write(
            "| City Tier | Sample Size | Positive Cases | "
            "Risky Share | Recall | Precision |\n"
        )
        report.write(
            "|---|---:|---:|---:|---:|---:|\n"
        )

        for _, row in fairness_table.iterrows():
            report.write(
                f"| {row['City Tier']} "
                f"| {int(row['Sample Size'])} "
                f"| {int(row['Positive Cases'])} "
                f"| {row['Risky Share']:.4f} "
                f"| {row['Recall']:.4f} "
                f"| {row['Precision']:.4f} |\n"
            )

        report.write("\n**Absolute gaps between groups:**\n\n")

        for metric, gap in gap_results.items():
            report.write(f"- {metric}: {gap:.4f}\n")

        report.write(
            "\n**Fairness interpretation:** The subgroup metrics "
            "should be compared to identify differences in risk "
            "flagging and refund detection. The Tier-2 group has "
            "a relatively small number of positive refund cases, "
            "so its metrics should be interpreted cautiously "
            "and considered indicative rather than conclusive.\n\n"
        )

        report.write(
            "**Potential mitigation:** Improve representation "
            "of underrepresented groups in training data, "
            "investigate differences in error rates, and monitor "
            "subgroup performance regularly before deployment.\n"
        )

    print("\nTask 8 fairness results appended to modelling_report.md")


if __name__ == "__main__":
    main()