
import pandas as pd
import os

# 1. Load original subscriber data
df = pd.read_csv("data/raw/subscribers.csv")

print("Original dataset shape:", df.shape)

# 2. Remove exact duplicate rows
df = df.drop_duplicates().copy()

print("After removing duplicates:", df.shape)

# 3. Standardise city names
city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

df["city"] = (
    df["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# 4. Standardise auto_renew to Yes / No
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

df["auto_renew"] = (
    df["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

# 5. Convert age to numeric
df["age"] = pd.to_numeric(df["age"], errors="coerce")

# Replace ages outside 10–100 with missing values
df.loc[
    (df["age"] < 10) | (df["age"] > 100),
    "age"
] = pd.NA

# 6. Convert churned column to numeric
df["churned"] = pd.to_numeric(
    df["churned"], errors="coerce"
)

# 7. Display cleaned dataset results
print("\n========== CLEANED SUBSCRIBER AUDIT ==========")

print("\nDataset shape:")
print(df.shape)

print("\nCity counts:")
print(df["city"].value_counts().reindex([
    "Mumbai",
    "Delhi",
    "Chennai",
    "Bengaluru",
    "Hyderabad",
    "Pune",
    "Kolkata"
]))

print("\nAuto renew counts:")
print(df["auto_renew"].value_counts().reindex(["No", "Yes"]))

print("\nMissing age:", df["age"].isna().sum())

print("Missing payment_mode:", df["payment_mode"].isna().sum())

print("\nChurned subscribers:")
churn_count = int(df["churned"].sum())
churn_percentage = df["churned"].mean() * 100

print("Churned count:", churn_count)
print("Churn percentage:", round(churn_percentage, 2), "%")

# 8. Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/subscribers_clean.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Location: data/processed/subscribers_clean.csv")
