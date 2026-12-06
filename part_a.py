import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

for name, df in [
    ("Subscribers", subs),
    ("Recharges", rech),
    ("Plans", plans)
]:
    print("\n", name)
    print("Shape:", df.shape)
    print("Duplicates:", df.duplicated().sum())
    print("Data types:")
    print(df.dtypes)
    print("Missing values:")
    print(df.isna().sum())
    print("Missing percentages:")
    print((df.isna().mean() * 100).round(2))
# Remove duplicate records
subs = subs.drop_duplicates().copy()
rech = rech.drop_duplicates().copy()

print("\nAfter removing duplicates:")
print("Subscribers:", len(subs))
print("Recharges:", len(rech))

# Standardize recharge status
rech["status"] = rech["status"].str.strip().str.lower()

# Identify orphan recharge records
orphans = ~rech["subscriber_id"].isin(subs["subscriber_id"])

print("Orphan recharges:", orphans.sum())

# Remove orphan records
rech = rech.loc[~orphans].copy()

print("Clean recharge count:", len(rech))

city_map = {
    "madras": "chennai",
    "bombay": "mumbai",
    "bangalore": "bengaluru",
    "new delhi": "delhi",
    "hyd": "hyderabad",
    "calcutta": "kolkata"
}

subs["city"] = (
    subs["city"]
    .str.strip()
    .str.lower()
    .replace(city_map)
    .str.title()
)

print("Unique cities:", subs["city"].nunique())


subs["auto_renew"] = (
    subs["auto_renew"]
    .str.strip()
    .str.lower()
    .map({"y": "Yes", "yes": "Yes",
          "n": "No", "no": "No"})
)


amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
print("Amounts rebuilt:", amount.isna().sum())
rech["amount_inr"] = amount.fillna(rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"]))

# Clean invalid ages
subs["age"] = pd.to_numeric(
    subs["age"], errors="coerce"
)

subs.loc[
    ~subs["age"].between(10, 100), "age"
] = float("nan")

# Convert recharge dates
rech["recharge_date"] = pd.to_datetime(
    rech["recharge_date"], errors="coerce"
)

# Verify data quality
print("Auto renew:", subs["auto_renew"].unique())
print("Missing ages:", subs["age"].isna().sum())
print("Missing payment modes:", subs["payment_mode"].isna().sum())
print("Invalid amounts:", rech["amount_inr"].isna().sum())
print("Invalid dates:", rech["recharge_date"].isna().sum())

# Export cleaned datasets
from pathlib import Path

Path("data/clean").mkdir(
    parents=True, exist_ok=True
)

subs.to_csv(
    "data/clean/subscribers.csv", index=False
)

rech.to_csv(
    "data/clean/recharges.csv", index=False
)

plans.to_csv(
    "data/clean/plans.csv", index=False
)

print("Clean CSV files saved successfully")

# Create SQLite database
import sqlite3

with sqlite3.connect("data/tataplay.db") as conn:
    subs.to_sql(
        "subscribers", conn,
        if_exists="replace", index=False
    )

    rech.to_sql(
        "recharges", conn,
        if_exists="replace", index=False
    )

    plans.to_sql(
        "plans", conn,
        if_exists="replace", index=False
    )

    for table in ["subscribers", "recharges", "plans"]:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(table, ":", count)

print("SQLite database created successfully")

