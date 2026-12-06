import sqlite3
import pandas as pd
from pathlib import Path
sql = Path("sql/queries.sql").read_text(encoding="utf-8-sig")
with sqlite3.connect("data/tataplay.db") as conn:
    for i, query in enumerate(sql.split(";"), 1):
        if query.strip():
            print("Query", i)
            result = pd.read_sql_query(query, conn)
            print(result.to_string(index=False))
            print("Total rows:", len(result))
