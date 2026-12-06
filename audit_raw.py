
import pandas as pd
import re

# Load raw datasets
subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

def audit_dataset(df, name):
    print("\n" + "=" * 65)
    print(f"RAW DATA AUDIT: {name}")
    print("=" * 65)

    # Shape
    print("\n1. DATASET SHAPE")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])
    print("Shape:", df.shape)

    # Data types
    print("\n2. DATA TYPES")
    print(df.dtypes.to_string())

    # Missing values
    print("\n3. MISSING VALUES")
    missing = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (df.isna().mean() * 100).round(2)
    })
    print(missing.to_string())

    # Duplicate rows
    print("\n4. EXACT DUPLICATE ROWS")
    print(df.duplicated().sum())


# Audit both datasets
audit_dataset(subs, "SUBSCRIBERS")
audit_dataset(rech, "RECHARGES")


# ------------------------------------------------
# SUBSCRIBER REFERENCE CHECKS
# ------------------------------------------------

print("\n" + "=" * 65)
print("SUBSCRIBER REFERENCE FIGURES")
print("=" * 65)

age = pd.to_numeric(subs["age"], errors="coerce")

print("Total rows:", len(subs))
print("Exact duplicate rows:", subs.duplicated().sum())
print("Distinct subscriber IDs:", subs["subscriber_id"].nunique())
print("Blank age:", subs["age"].isna().sum())
print("Age outside 10-100:",
      ((age.notna()) & ((age < 10) | (age > 100))).sum())
print("Blank payment mode:", subs["payment_mode"].isna().sum())
print("Distinct raw city spellings:", subs["city"].nunique())
print("Distinct raw auto_renew spellings:", subs["auto_renew"].nunique())
print("Blank next cycle recharge:",
      subs["next_cycle_recharge_inr"].isna().sum())


# ------------------------------------------------
# RECHARGE REFERENCE CHECKS
# ------------------------------------------------

print("\n" + "=" * 65)
print("RECHARGE REFERENCE FIGURES")
print("=" * 65)

# Identify amounts that are not plain numbers
amounts = rech["amount_inr"].astype("string").str.strip()

plain_number = amounts.str.fullmatch(
    r"\d+(\.\d+)?", na=False
)

# Find recharge IDs that do not exist in subscribers
subscriber_ids = set(subs["subscriber_id"].dropna())
orphan_rows = ~rech["subscriber_id"].isin(subscriber_ids)

print("Total rows:", len(rech))
print("Exact duplicate rows:", rech.duplicated().sum())
print("Distinct recharge IDs:", rech["recharge_id"].nunique())
print("Non-numeric amount values:",
      ((~plain_number) & amounts.notna()).sum())
print("Distinct raw status spellings:", rech["status"].nunique())
print("Rows with unknown subscriber IDs:", orphan_rows.sum())
