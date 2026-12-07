import pandas as pd
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
# Load raw CSV files
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")

print("Raw data loaded successfully!")

print("Subscribers shape:", subscribers.shape)
print("Recharges shape:", recharges.shape)
print("Plans shape:", plans.shape)
# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardize city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace(city_mapping)
)

city_names = {
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "chennai": "Chennai",
    "bengaluru": "Bengaluru",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata"
}

subscribers["city"] = subscribers["city"].replace(city_names)

# Standardize auto_renew
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert age to numeric
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

# Invalid ages become missing values
subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

print("\nSubscribers cleaning completed!")
print("Total subscribers:", len(subscribers))

print("\nCity counts:")
print(subscribers["city"].value_counts())

print("\nAuto renew counts:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing age:", subscribers["age"].isna().sum())
print("Missing payment mode:", subscribers["payment_mode"].isna().sum())
print("SUBSCRIBER CLEANING CODE STARTED")
print("Total subscribers after cleaning:", len(subscribers))
# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove orphan subscriber records
valid_subscriber_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

# Standardize status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Convert amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Replace invalid amounts with monthly recharge amount
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

monthly_amounts = pd.to_numeric(
    monthly_amounts, errors="coerce"
)

invalid_amounts = recharges["amount_inr"].isna()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Convert recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

print("\nRECHARGE CLEANING COMPLETED")
print("Total clean recharges:", len(recharges))
print("Invalid amounts rebuilt:", invalid_amounts.sum())

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

print(
    "\nSuccessful recharge revenue:",
    recharges.loc[
        recharges["status"] == "success", "amount_inr"
    ].sum()
)
# Save cleaned CSV files

subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv",
    index=False
)

recharges.to_csv(
    CLEAN_DIR / "recharges.csv",
    index=False
)

plans.to_csv(
    CLEAN_DIR / "plans.csv",
    index=False
)

print("\n========== CLEANING COMPLETED ==========")
print("Clean files saved successfully!")
print("Location:", CLEAN_DIR)