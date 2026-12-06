
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 1. LOAD CLEAN DATA
# ==========================================

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")

SNAPSHOT = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")

rech["recharge_date"] = pd.to_datetime(
    rech["recharge_date"], errors="coerce"
)

subs["churned"] = pd.to_numeric(
    subs["churned"], errors="coerce"
)

# ==========================================
# 2. FILTER SIX-MONTH RECHARGE WINDOW
# ==========================================

recent = rech[
    rech["recharge_date"].between(
        START_DATE, SNAPSHOT, inclusive="both"
    )
].copy()

# Successful recharge records
success = recent[recent["status"] == "success"]

success_features = (
    success.groupby("subscriber_id")
    .agg(
        n_success_6m=("recharge_id", "count"),
        last_success_date=("recharge_date", "max")
    )
)

# Failed recharge records
failed = recent[recent["status"] == "failed"]

failed_features = (
    failed.groupby("subscriber_id")
    .agg(n_failed_6m=("recharge_id", "count"))
)

# ==========================================
# 3. JOIN RECHARGE FEATURES TO SUBSCRIBERS
# ==========================================

model = subs.merge(
    success_features,
    on="subscriber_id",
    how="left"
)

model = model.merge(
    failed_features,
    on="subscriber_id",
    how="left"
)

# Subscribers with no recharge records get zero counts
model["n_success_6m"] = (
    model["n_success_6m"].fillna(0).astype(int)
)

model["n_failed_6m"] = (
    model["n_failed_6m"].fillna(0).astype(int)
)

# Calculate recency in days
model["recency_days"] = (
    SNAPSHOT - model["last_success_date"]
).dt.days

model = model.drop(columns=["last_success_date"])

# ==========================================
# 4. DEFINE FEATURES AND TARGET
# ==========================================

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Leakage columns: known only after prediction time
leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

target = "churned"

# Convert numeric columns
for col in numeric_features + leakage_numeric:
    model[col] = pd.to_numeric(
        model[col], errors="coerce"
    )

# ==========================================
# 5. SAVE MODELLING TABLE
# ==========================================

os.makedirs("data/model", exist_ok=True)

model.to_csv(
    "data/model/modelling_table.csv",
    index=False
)

print("\n========== MODELLING TABLE ==========")
print("Shape:", model.shape)
print("Missing recency_days:", model["recency_days"].isna().sum())
print("Missing target:", model[target].isna().sum())

print("\nNumeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

print("\nClass balance:")
print(model[target].value_counts())
print((model[target].value_counts(normalize=True) * 100).round(2))

# ==========================================
# 6. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

# Keep only rows with known target
model = model.dropna(subset=[target]).copy()

X = model.drop(columns=[target])
y = model[target].astype(int)

# First: 80% development data, 20% test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second: split development into 60% train and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

print("\n========== DATA SPLIT ==========")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

print("\nChurners:")
print("Training:", int(y_train.sum()))
print("Validation:", int(y_val.sum()))
print("Test:", int(y_test.sum()))

# Save splits for later modelling
for name, frame in [
    ("train", X_train),
    ("validation", X_val),
    ("test", X_test)
]:
    frame.assign(churned=y.loc[frame.index]).to_csv(
        f"data/model/{name}.csv", index=False
    )

# ==========================================
# 7. CREATE MACHINE LEARNING PIPELINE
# ==========================================

def create_pipeline(num_cols, cat_cols):

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, num_cols),
        ("categorical", categorical_transformer, cat_cols)
    ])

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    return pipeline


# ==========================================
# 8. MODEL WITH LEAKAGE
# ==========================================

print("\n========== MODEL WITH LEAKAGE ==========")

leaky_numeric = numeric_features + leakage_numeric
leaky_categorical = (
    categorical_features + leakage_categorical
)

leaky_model = create_pipeline(
    leaky_numeric,
    leaky_categorical
)

leaky_model.fit(X_train, y_train)

leaky_predictions = leaky_model.predict(X_val)

leaky_accuracy = accuracy_score(
    y_val, leaky_predictions
)

leaky_f1 = f1_score(
    y_val, leaky_predictions
)

print("Accuracy:", round(leaky_accuracy, 3))
print("Churn F1:", round(leaky_f1, 3))


# ==========================================
# 9. MODEL WITHOUT LEAKAGE
# ==========================================

print("\n========== MODEL WITHOUT LEAKAGE ==========")

clean_model = create_pipeline(
    numeric_features,
    categorical_features
)

clean_model.fit(X_train, y_train)

clean_predictions = clean_model.predict(X_val)

clean_accuracy = accuracy_score(
    y_val, clean_predictions
)

clean_f1 = f1_score(
    y_val, clean_predictions
)

print("Accuracy:", round(clean_accuracy, 3))
print("Churn F1:", round(clean_f1, 3))


# ==========================================
# 10. SAVE MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Model": ["With leakage", "Without leakage"],
    "Validation Accuracy": [
        leaky_accuracy, clean_accuracy
    ],
    "Churn F1": [
        leaky_f1, clean_f1
    ]
})

comparison.to_csv(
    "data/model/leakage_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(3).to_string(index=False))


# ==========================================
# 11. FINAL NOTES
# ==========================================

print("\n========== DATA LEAKAGE EXPLANATION ==========")

print(
    "closure_request_logged and next_cycle_recharge_inr "
    "are leakage columns because they are not available "
    "at prediction time."
)

print(
    "The leaky model cannot be deployed because it uses "
    "future information that would not be available when "
    "the retention team makes its decision."
)

print("\nModelling table and splits saved successfully!")
