import pandas as pd
import sqlite3
from pathlib import Path

# Find project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# File locations
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"

# Load cleaned CSV files
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

# Create SQLite database
conn = sqlite3.connect(DB_PATH)

# Store data in database tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

# Check row counts
print("DATABASE CREATED SUCCESSFULLY!")

for table in ["subscribers", "recharges", "plans"]:
    result = pd.read_sql_query(
        f"SELECT COUNT(*) AS total FROM {table}", conn
    )
    print(table, ":", result.iloc[0]["total"], "rows")

conn.close()

print("Database location:", DB_PATH)