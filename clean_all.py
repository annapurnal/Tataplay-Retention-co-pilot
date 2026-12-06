
import pandas as pd
import os
import shutil

# Create output folder
os.makedirs("data/clean", exist_ok=True)

# ==========================================
# 1. CLEAN SUBSCRIBERS
# ==========================================

subs = pd.read_csv("data/raw/subscribers.csv")

original_sub_rows = len(subs)

# Remove exact duplicate rows
subs = subs.drop_duplicates().copy()
duplicate_sub_rows = original_sub_rows - len(subs)

# Standardise city
city_mapping = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune", "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subs["city"] = (
    subs["city"].astype("string")
    .str.strip().str.lower().map(city_mapping)
)

# Standardise auto renew
auto_mapping = {
    "yes": "Yes", "y": "Yes",
    "no": "No", "n": "No"
}

subs["auto_renew"] = (
    subs["auto_renew"].astype("string")
    .str.strip().str.lower().map(auto_mapping)
)

# Correct invalid ages
subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
invalid_age = (
    (subs["age"] < 10) | (subs["age"] > 100)
).sum()

subs.loc[
    (subs["age"] < 10) | (subs["age"] > 100),
    "age"
] = pd.NA

subs["churned"] = pd.to_numeric(
    subs["churned"], errors="coerce"
)

# Save clean subscribers
subs.to_csv("data/clean/subscribers.csv", index=False)


# ==========================================
# 2. CLEAN RECHARGES
# ==========================================

rech = pd.read_csv("data/raw/recharges.csv")

original_rech_rows = len(rech)

# Remove exact duplicate rows
rech = rech.drop_duplicates().copy()
duplicate_rech_rows = original_rech_rows - len(rech)

# Remove recharge records with unknown subscribers
valid_ids = set(subs["subscriber_id"].dropna())

before_orphan_removal = len(rech)

rech = rech[
    rech["subscriber_id"].isin(valid_ids)
].copy()

orphan_rows = before_orphan_removal - len(rech)

# Lower-case recharge status
rech["status"] = (
    rech["status"].astype("string").str.strip().str.lower()
)

# Convert recharge amounts into numbers
rech["amount_inr"] = pd.to_numeric(
    rech["amount_inr"].astype("string")
    .str.replace(",", "", regex=False)
    .str.strip(),
    errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subs.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

monthly_amounts = pd.to_numeric(
    monthly_amounts, errors="coerce"
)

invalid_amounts = rech["amount_inr"].isna()
rebuilt_amounts = int(invalid_amounts.sum())

rech.loc[invalid_amounts, "amount_inr"] = (
    rech.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Parse recharge dates
rech["recharge_date"] = pd.to_datetime(
    rech["recharge_date"], errors="coerce"
)

invalid_dates = int(rech["recharge_date"].isna().sum())

# Save clean recharges
rech.to_csv("data/clean/recharges.csv", index=False)


# ==========================================
# 3. COPY PLANS WITHOUT CHANGES
# ==========================================

shutil.copyfile(
    "data/raw/plans.csv",
    "data/clean/plans.csv"
)


# ==========================================
# 4. REFERENCE FIGURE VERIFICATION
# ==========================================

print("\n========== CLEANING RESULTS ==========")

print("\nSUBSCRIBERS")
print("Rows remaining:", len(subs))
print("Duplicate rows removed:", duplicate_sub_rows)
print("Invalid ages replaced:", invalid_age)
print("Missing ages:", subs["age"].isna().sum())
print("Missing payment modes:", subs["payment_mode"].isna().sum())

print("\nRECHARGES")
print("Rows remaining:", len(rech))
print("Duplicate rows removed:", duplicate_rech_rows)
print("Unknown subscriber rows removed:", orphan_rows)
print("Amounts rebuilt:", rebuilt_amounts)
print("Invalid dates:", invalid_dates)

print("\nStatus counts:")
print(rech["status"].value_counts())

successful_total = rech.loc[
    rech["status"] == "success", "amount_inr"
].sum()

print("\nTotal successful recharge amount:")
print(f"INR {successful_total:,.0f}")


# ==========================================
# 5. CREATE README DOCUMENTATION
# ==========================================

readme_section = f"""
## Raw Data Cleaning Documentation

### Subscribers cleaning rules

1. Removed {duplicate_sub_rows} exact duplicate subscriber rows.
2. Standardised city names by trimming spaces, ignoring case
   and mapping alternative spellings to seven standard cities.
3. Standardised auto_renew values to Yes and No.
4. Replaced {invalid_age} invalid ages outside 10-100 with missing values.
5. Preserved existing missing values in age and payment_mode.
6. Saved {len(subs)} subscriber records.

### Recharges cleaning rules

1. Removed {duplicate_rech_rows} exact duplicate recharge rows.
2. Removed {orphan_rows} rows belonging to unknown subscribers.
3. Converted recharge status values to lowercase.
4. Converted amount_inr values to numeric.
5. Rebuilt {rebuilt_amounts} invalid or missing recharge amounts
   using the subscriber's monthly_recharge_inr.
6. Parsed recharge_date into dates.
7. Invalid dates after parsing: {invalid_dates}.
8. Saved {len(rech)} recharge records.

### Plans

1. Copied plans.csv unchanged from data/raw to data/clean.

### Final reference checks

- Successful recharges: {int((rech['status'] == 'success').sum())}
- Failed recharges: {int((rech['status'] == 'failed').sum())}
- Pending recharges: {int((rech['status'] == 'pending').sum())}
- Total successful recharge amount: INR {successful_total:,.0f}

### Output files

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv
"""

readme_path = "README.md"
marker = "## Raw Data Cleaning Documentation"

if os.path.exists(readme_path):
    with open(readme_path, "r", encoding="utf-8") as f:
        existing = f.read()

    if marker in existing:
        existing = existing.split(marker)[0].rstrip()

    content = existing + "\n\n" + readme_section
else:
    content = "# Tata Play Subscriber Retention & Support Copilot\n\n" + readme_section

with open(readme_path, "w", encoding="utf-8") as f:
    f.write(content)

print("\nREADME.md updated successfully!")
print("All three clean tables saved in data/clean/")
