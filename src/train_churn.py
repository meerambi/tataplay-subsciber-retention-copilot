import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from feature_builder import build_features


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. FEATURE SELECTION
# --------------------------------------------------

FEATURES = [
    "city",
    "plan_id",
    "tenure_months",
    "age",
    "payment_mode",
    "auto_renew",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

TARGET = "churned"

# Illustrative business cost assumption:
# Missing a churner costs 5 units.
# Incorrectly flagging a non-churner costs 1 unit.
FN_COST = 5
FP_COST = 1


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def main():

    print("\nLOADING DATA...")

    df = build_features()

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    print("Dataset shape:", df.shape)
    print("Feature count:", len(FEATURES))


    # --------------------------------------------------
    # 4. TRAIN TEST SPLIT
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTRAIN TEST SPLIT")
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))


    # --------------------------------------------------
    # 5. IDENTIFY COLUMN TYPES
    # --------------------------------------------------

    categorical_features = [
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew"
    ]

    numerical_features = [
        col for col in FEATURES
        if col not in categorical_features
    ]


    # --------------------------------------------------
    # 6. PREPROCESSING PIPELINES
    # --------------------------------------------------

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


    # --------------------------------------------------
    # 7. DEFINE MACHINE LEARNING MODELS
    # --------------------------------------------------

    models = {

        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            ))
        ])
    }


    # --------------------------------------------------
    # 8. CROSS VALIDATION
    # --------------------------------------------------

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = {}

    print("\nCROSS VALIDATION RESULTS")

    for name, model in models.items():

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1
        )

        results[name] = scores.mean()

        print(
            f"{name}: "
            f"Mean ROC-AUC = {scores.mean():.4f}, "
            f"Std = {scores.std():.4f}"
        )


    # --------------------------------------------------
    # 9. SELECT BEST MODEL
    # --------------------------------------------------

    best_name = max(results, key=results.get)

    best_model = models[best_name]

    print("\nBEST MODEL:", best_name)


    # --------------------------------------------------
    # 10. COST-SENSITIVE THRESHOLD SELECTION
    # --------------------------------------------------

    print("\nSELECTING COST-SENSITIVE THRESHOLD...")

    oof_probabilities = cross_val_predict(
        best_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    thresholds = np.arange(0.05, 0.96, 0.01)

    threshold_costs = []

    for threshold in thresholds:

        predictions = (
            oof_probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1]
        ).ravel()

        total_cost = (
            FN_COST * fn +
            FP_COST * fp
        )

        threshold_costs.append(total_cost)

    best_threshold_index = int(
        np.argmin(threshold_costs)
    )

    best_threshold = float(
        thresholds[best_threshold_index]
    )

    print("Selected threshold:", round(best_threshold, 2))
    print("Training cross-validation cost:",
          threshold_costs[best_threshold_index])


    # --------------------------------------------------
    # 11. TRAIN FINAL MODEL
    # --------------------------------------------------

    print("\nTRAINING FINAL MODEL...")

    best_model.fit(X_train, y_train)

    print("MODEL TRAINING COMPLETED!")


    # --------------------------------------------------
    # 12. TEST DATA PREDICTION
    # --------------------------------------------------

    probabilities = best_model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= best_threshold
    ).astype(int)


    # --------------------------------------------------
    # 13. MODEL EVALUATION
    # --------------------------------------------------

    print("\nMODEL EVALUATION ON TEST DATA")

    print("Accuracy:",
          round(accuracy_score(y_test, predictions), 4))

    print("Precision:",
          round(precision_score(
              y_test, predictions, zero_division=0
          ), 4))

    print("Recall:",
          round(recall_score(
              y_test, predictions, zero_division=0
          ), 4))

    print("F1 Score:",
          round(f1_score(
              y_test, predictions, zero_division=0
          ), 4))

    print("ROC-AUC:",
          round(roc_auc_score(
              y_test, probabilities
          ), 4))

    print("\nCONFUSION MATRIX")

    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


    # --------------------------------------------------
    # 14. SAVE MODEL AND THRESHOLD
    # --------------------------------------------------

    model_path = OUTPUT_DIR / "churn_model.joblib"

    joblib.dump(best_model, model_path)

    threshold_path = OUTPUT_DIR / "churn_threshold.txt"

    threshold_path.write_text(
        str(best_threshold),
        encoding="utf-8"
    )


    # --------------------------------------------------
    # 15. SAVE TEST PREDICTIONS
    # --------------------------------------------------

    prediction_results = pd.DataFrame({

        "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,

        "actual_churn": y_test.values,

        "churn_probability": probabilities,

        "predicted_churn": predictions

    })

    prediction_results.to_csv(
        OUTPUT_DIR / "churn_predictions.csv",
        index=False
    )


    # --------------------------------------------------
    # 16. COMPLETION
    # --------------------------------------------------

    print("\nFILES SAVED SUCCESSFULLY!")

    print("Model:", model_path)
    print("Threshold:", threshold_path)
    print("Predictions:", OUTPUT_DIR / "churn_predictions.csv")

    print("\nCHURN PREDICTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()