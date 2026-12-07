import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")

def audit_data(df, name):
    print("\n" + "=" * 60)
    print(f"{name} DATA AUDIT")
    print("=" * 60)

    print("Shape:", df.shape)
    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().mean() * 100).round(2)
    })
    print(missing)

    print("\nExact Duplicate Rows:", df.duplicated().sum())


audit_data(subscribers, "SUBSCRIBERS")
audit_data(recharges, "RECHARGES")

print("\nADDITIONAL AUDIT CHECKS")
print("Distinct Subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Distinct Recharge IDs:", recharges["recharge_id"].nunique())
print("Raw City Spellings:", subscribers["city"].nunique())
print("Raw Auto Renew Spellings:", subscribers["auto_renew"].nunique())
print("Invalid Recharge Amounts:",
      pd.to_numeric(recharges["amount_inr"], errors="coerce").isna().sum())

print("\nRAW DATA AUDIT COMPLETED!")