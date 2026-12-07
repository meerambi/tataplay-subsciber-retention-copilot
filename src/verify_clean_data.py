import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean"

subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

print("CLEAN DATA VERIFICATION")
print("=" * 40)

print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))

print("\nCity Counts:")
print(subscribers["city"].value_counts())

print("\nAuto Renew Counts:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing Age:", subscribers["age"].isna().sum())
print("Missing Payment Mode:",
      subscribers["payment_mode"].isna().sum())

print("\nRecharge Status:")
print(recharges["status"].value_counts())

print("\nSuccessful Recharge Revenue:",
      recharges.loc[
          recharges["status"] == "success", "amount_inr"
      ].sum())

print("\nChurned Subscribers:",
      subscribers["churned"].sum())

print("\nCLEAN DATA VERIFICATION COMPLETED!")