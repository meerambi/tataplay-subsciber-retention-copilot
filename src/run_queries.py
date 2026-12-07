import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

# Connect to database
connection = sqlite3.connect(DB_PATH)

# Read SQL file
sql_text = SQL_PATH.read_text(encoding="utf-8")

# Separate four queries
queries = sql_text.split("-- Query ")

for query in queries:
    if not query.strip():
        continue

    title = query.splitlines()[0].strip()
    sql = "\n".join(query.splitlines()[1:]).strip()

    if not sql:
        continue

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    result = pd.read_sql_query(sql, connection)
    print(result.to_string(index=False))

connection.close()

print("\nALL FOUR QUERIES EXECUTED SUCCESSFULLY!")