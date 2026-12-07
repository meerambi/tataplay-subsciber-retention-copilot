from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

TARGET = "next_cycle_recharge_inr"

RANDOM_STATE = 42


# --------------------------------------------------
# 2. CREATE REVENUE MODEL PIPELINE
# --------------------------------------------------

def make_revenue_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


# --------------------------------------------------
# 3. CUSTOMER SEGMENTATION
# --------------------------------------------------

def create_customer_segments(df):

    print("\n" + "=" * 60)
    print("PART C1 - CUSTOMER SEGMENTATION")
    print("=" * 60)

    segment_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "support_calls_90d",
    ]

    X_segment = df[segment_features].copy()

    segment_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(
            n_clusters=4,
            random_state=RANDOM_STATE,
            n_init=10
        )),
    ])

    cluster_numbers = segment_pipeline.fit_predict(X_segment)

    segment_df = df[["subscriber_id"]].copy()
    segment_df["cluster"] = cluster_numbers

    # Order clusters by their average monthly recharge.
    cluster_values = (
        df.assign(cluster=cluster_numbers)
        .groupby("cluster")["monthly_recharge_inr"]
        .mean()
        .sort_values()
    )

    segment_names = {}

    for position, cluster_number in enumerate(cluster_values.index, start=1):
        segment_names[cluster_number] = f"Value Segment {position}"

    segment_df["segment_name"] = segment_df["cluster"].map(segment_names)

    segment_df[["subscriber_id", "segment_name"]].to_csv(
        OUTPUT_DIR / "segments.csv",
        index=False
    )

    summary = (
        df.assign(
            cluster=cluster_numbers,
            segment_name=[segment_names[x] for x in cluster_numbers]
        )
        .groupby("segment_name")
        .agg(
            customer_count=("subscriber_id", "count"),
            average_monthly_recharge=("monthly_recharge_inr", "mean"),
            average_tenure=("tenure_months", "mean"),
            average_watch_hours=("hours_watched_per_week", "mean"),
            average_support_calls=("support_calls_90d", "mean"),
        )
        .round(2)
        .sort_values("average_monthly_recharge")
    )

    print("\nCustomer Segment Summary:")
    print(summary.to_string())

    print("\nSaved: outputs/segments.csv")

    return segment_df[["subscriber_id", "segment_name"]]


# --------------------------------------------------
# 4. CORRELATION ANALYSIS
# --------------------------------------------------

def correlation_analysis(df):

    print("\n" + "=" * 60)
    print("PART C2 - FEATURE CORRELATION")
    print("=" * 60)

    usage_features = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
    ]

    correlation = df[usage_features].corr().round(3)

    print("\nUsage Feature Correlation:")
    print(correlation.to_string())

    print(
        "\nHighly correlated features may contain overlapping "
        "information. Regularization can help control this."
    )


# --------------------------------------------------
# 5. REVENUE MODEL TRAINING AND EVALUATION
# --------------------------------------------------

def train_revenue_model(df):

    print("\n" + "=" * 60)
    print("PART C3 - NEXT-CYCLE REVENUE PREDICTION")
    print("=" * 60)

    # Train the revenue model only on non-churned customers
    # whose next-cycle recharge amount is available.
    revenue_data = df[
        (df["churned"] == 0) &
        (df[TARGET].notna())
    ].copy()

    X = revenue_data[FEATURES]
    y = revenue_data[TARGET].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    print("\nRevenue Model Dataset:")
    print("Total non-churned customers:", len(revenue_data))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    alpha_values = {
        "model__alpha": [
            0.001, 0.01, 0.1, 0.5, 1,
            2, 3, 10, 30, 100
        ]
    }

    candidates = {}

    # Linear Regression baseline
    linear_pipeline = make_revenue_pipeline(LinearRegression())
    linear_pipeline.fit(X_train, y_train)

    linear_cv_scores = []

    from sklearn.model_selection import cross_val_score

    linear_cv_scores = cross_val_score(
        make_revenue_pipeline(LinearRegression()),
        X_train,
        y_train,
        cv=cv,
        scoring="r2"
    )

    candidates["Linear Regression"] = {
        "model": linear_pipeline,
        "cv_r2": linear_cv_scores.mean(),
    }

    # Ridge Regression with alpha tuning
    ridge_search = GridSearchCV(
        make_revenue_pipeline(Ridge()),
        param_grid=alpha_values,
        cv=cv,
        scoring="r2",
        n_jobs=-1
    )

    ridge_search.fit(X_train, y_train)

    candidates["Ridge"] = {
        "model": ridge_search.best_estimator_,
        "cv_r2": ridge_search.best_score_,
    }

    # Lasso Regression with alpha tuning
    lasso_search = GridSearchCV(
        make_revenue_pipeline(Lasso(max_iter=10000)),
        param_grid=alpha_values,
        cv=cv,
        scoring="r2",
        n_jobs=-1
    )

    lasso_search.fit(X_train, y_train)

    candidates["Lasso"] = {
        "model": lasso_search.best_estimator_,
        "cv_r2": lasso_search.best_score_,
    }

    print("\nCross-validation Results:")

    for model_name, details in candidates.items():
        print(
            f"{model_name}: "
            f"Mean CV R2 = {details['cv_r2']:.4f}"
        )

    print("\nBest Ridge alpha:", ridge_search.best_params_["model__alpha"])
    print("Best Lasso alpha:", lasso_search.best_params_["model__alpha"])

    # Compare models on the held-out test data.
    print("\nTest Set Model Comparison:")

    comparison = []

    for model_name, details in candidates.items():

        model = details["model"]
        predictions = model.predict(X_test)

        test_r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        comparison.append({
            "model": model_name,
            "cv_r2": details["cv_r2"],
            "test_r2": test_r2,
            "mae": mae,
            "rmse": rmse,
        })

        print(
            f"{model_name}: "
            f"Test R2={test_r2:.4f}, "
            f"MAE={mae:.2f}, "
            f"RMSE={rmse:.2f}"
        )

    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(
        OUTPUT_DIR / "revenue_model_comparison.csv",
        index=False
    )

    # Select the model with the best mean cross-validation R2.
    best_name = max(
        candidates,
        key=lambda name: candidates[name]["cv_r2"]
    )

    print("\nSelected Model:", best_name)

    # First evaluate and save predictions on the untouched test set.
    selected_model = candidates[best_name]["model"]
    test_predictions = selected_model.predict(X_test)

    holdout_predictions = pd.DataFrame({
        "actual_revenue": y_test.values,
        "predicted_revenue": test_predictions,
    })

    holdout_predictions.to_csv(
        OUTPUT_DIR / "revenue_model_test_predictions.csv",
        index=False
    )

    # Now refit the selected model on all non-churned customers.
    final_model = selected_model
    final_model.fit(X, y)

    joblib.dump(
        final_model,
        OUTPUT_DIR / "revenue_model.joblib"
    )

    print("Saved: outputs/revenue_model.joblib")
    print("Saved: outputs/revenue_model_test_predictions.csv")

    return final_model, X_train, y_train

# --------------------------------------------------
# 6. COEFFICIENT STABILITY CHECK
# --------------------------------------------------

def coefficient_stability(X_train, y_train):

    print("\n" + "=" * 60)
    print("PART C4 - COEFFICIENT STABILITY")
    print("=" * 60)

    feature_to_check = "hours_watched_per_week"

    linear_coefficients = []
    ridge_coefficients = []

    for seed in range(5):

        X_sample, _, y_sample, _ = train_test_split(
            X_train,
            y_train,
            test_size=0.20,
            random_state=seed
        )

        linear_model = make_revenue_pipeline(LinearRegression())
        ridge_model = make_revenue_pipeline(Ridge(alpha=30))

        linear_model.fit(X_sample, y_sample)
        ridge_model.fit(X_sample, y_sample)

        feature_index = FEATURES.index(feature_to_check)

        linear_value = (
            linear_model.named_steps["model"].coef_[feature_index]
        )

        ridge_value = (
            ridge_model.named_steps["model"].coef_[feature_index]
        )

        linear_coefficients.append(linear_value)
        ridge_coefficients.append(ridge_value)

    print(
        "\nLinear Regression coefficient standard deviation:",
        round(float(np.std(linear_coefficients)), 4)
    )

    print(
        "Ridge coefficient standard deviation:",
        round(float(np.std(ridge_coefficients)), 4)
    )

    print(
        "\nA smaller standard deviation indicates more stable "
        "coefficients across the sampled training sets."
    )


# --------------------------------------------------
# 7. RANK CUSTOMERS BY REVENUE AT RISK
# --------------------------------------------------

def create_revenue_at_risk(df, revenue_model, segment_df):

    print("\n" + "=" * 60)
    print("PART C5 - REVENUE AT RISK")
    print("=" * 60)

    churn_file = OUTPUT_DIR / "churn_predictions.csv"

    if not churn_file.exists():
        raise FileNotFoundError(
            "churn_predictions.csv not found. "
            "Please run train_churn.py first."
        )

    churn_predictions = pd.read_csv(churn_file)

    required_columns = ["subscriber_id", "churn_probability"]

    for column in required_columns:
        if column not in churn_predictions.columns:
            raise ValueError(
                f"Missing column in churn_predictions.csv: {column}"
            )

    # These are the Part B test subscribers.
    risk_data = churn_predictions[
        ["subscriber_id", "churn_probability"]
    ].merge(
        df[["subscriber_id"] + FEATURES + ["churned"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    if risk_data[FEATURES].isna().all(axis=1).any():
        raise ValueError(
            "Some test subscribers could not be matched to feature data."
        )

    # Predict next-cycle revenue for all Part B test subscribers.
    # The model itself was trained only on non-churned customers.
    predicted_revenue = revenue_model.predict(
        risk_data[FEATURES]
    )

    risk_data["predicted_next_recharge_inr"] = np.maximum(
        predicted_revenue, 0
    )

    risk_data["revenue_at_risk_inr"] = (
        risk_data["churn_probability"] *
        risk_data["predicted_next_recharge_inr"]
    )

    risk_data = risk_data.merge(
        segment_df,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    risk_data = risk_data.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )

    top_15 = risk_data.head(15).copy()

    output_columns = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]

    top_15[output_columns].to_csv(
        OUTPUT_DIR / "retention_priority.csv",
        index=False
    )

    print("\nTop 15 Retention Priority Customers:")
    print(
        top_15[output_columns].round(2).to_string(index=False)
    )

    print(
        "\nTotal estimated revenue at risk among the top 15: INR",
        round(top_15["revenue_at_risk_inr"].sum(), 2)
    )

    print(
        "Number of actually churned customers among top 15:",
        int(top_15["churned"].sum())
    )

    print("\nSaved: outputs/retention_priority.csv")


# --------------------------------------------------
# 8. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\nTATA PLAY - PART C")
    print("CUSTOMER SEGMENTATION & REVENUE AT RISK")

    from feature_builder import build_features

    df = build_features()

    print("\nFeature dataset shape:", df.shape)

    # Step 1: Customer segmentation
    segment_df = create_customer_segments(df)

    # Step 2: Correlation analysis
    correlation_analysis(df)

    # Step 3: Revenue prediction
    revenue_model, X_train, y_train = train_revenue_model(df)

    # Step 4: Coefficient stability
    coefficient_stability(X_train, y_train)

    # Step 5: Revenue at risk
    create_revenue_at_risk(df, revenue_model, segment_df)

    print("\n" + "=" * 60)
    print("PART C COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()