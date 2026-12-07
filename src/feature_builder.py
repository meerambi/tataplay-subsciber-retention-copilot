import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean"

REFERENCE_DATE = pd.Timestamp("2026-03-31")


def build_features():
    # Load cleaned data
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

    # Convert recharge date
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Last six months
    start_date = REFERENCE_DATE - pd.DateOffset(months=6)

    recent = recharges[
        (recharges["recharge_date"] >= start_date)
        & (recharges["recharge_date"] <= REFERENCE_DATE)
    ].copy()

    # Successful recharge count
    success = (
        recent[recent["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Failed recharge count
    failed = (
        recent[recent["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Last successful recharge date
    last_recharge = (
        recent[recent["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Merge features
    features = subscribers.copy()

    features["n_success_6m"] = (
        features["subscriber_id"].map(success).fillna(0)
    )

    features["n_failed_6m"] = (
        features["subscriber_id"].map(failed).fillna(0)
    )

    features["recency_days"] = (
        REFERENCE_DATE
        - features["subscriber_id"].map(last_recharge)
    ).dt.days

    # No successful recharge: use 180 days
    features["recency_days"] = (
        features["recency_days"].fillna(180)
    )

    return features


if __name__ == "__main__":
    df = build_features()

    print("FEATURE ENGINEERING COMPLETED!")
    print("Dataset shape:", df.shape)

    print("\nNew Features:")
    print(df[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].head(10).to_string(index=False))