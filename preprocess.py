
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from scipy.sparse import issparse

# ==========================================
# 1. LOAD TRAINING AND FULL MODELLING DATA
# ==========================================

train = pd.read_csv("data/model/train.csv")
validation = pd.read_csv("data/model/validation.csv")
full = pd.read_csv("data/model/modelling_table.csv")

# ==========================================
# 2. DEFINE FEATURES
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

# Exclude target, ID and leakage columns
X_train = train[numeric_features + categorical_features]
X_val = validation[numeric_features + categorical_features]

# ==========================================
# 3. BUILD NUMERIC TRANSFORMER
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# ==========================================
# 4. BUILD CATEGORICAL TRANSFORMER
# ==========================================

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# ==========================================
# 5. BUILD COLUMN TRANSFORMER
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)

# ==========================================
# 6. FIT ON TRAINING DATA ONLY
# ==========================================

X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation without fitting again
X_val_transformed = preprocessor.transform(X_val)

# ==========================================
# 7. REPORT OUTPUT FEATURES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

print("\n========== PREPROCESSING RESULTS ==========")

print("Output columns:", len(feature_names))

print("\nOutput feature names:")
for name in feature_names:
    print(name)

# ==========================================
# 8. REPORT LEARNED MEDIAN AGE
# ==========================================

numeric_pipeline = preprocessor.named_transformers_["numeric"]

imputer = numeric_pipeline.named_steps["imputer"]
scaler = numeric_pipeline.named_steps["scaler"]

age_position = numeric_features.index("age")
tenure_position = numeric_features.index("tenure_months")

learned_median_age = imputer.statistics_[age_position]
learned_tenure_mean = scaler.mean_[tenure_position]

full_data_mean = full["tenure_months"].mean()

print("\n========== LEARNED STATISTICS ==========")

print("Learned median age:", learned_median_age)

print("Scaler learned tenure mean:",
      round(learned_tenure_mean, 2))

print("Full-data tenure mean:",
      round(full_data_mean, 2))

# ==========================================
# 9. CHECK MISSING VALUES AFTER TRANSFORM
# ==========================================

def has_missing_values(data):
    if issparse(data):
        return bool(np.isnan(data.data).any())
    return bool(np.isnan(data).any())

print("\n========== MISSING VALUE CHECK ==========")

print("Training transformed missing values:",
      has_missing_values(X_train_transformed))

print("Validation transformed missing values:",
      has_missing_values(X_val_transformed))

# ==========================================
# 10. SAVE TRANSFORMED DATA
# ==========================================

from scipy.sparse import issparse

if issparse(X_train_transformed):
    train_array = X_train_transformed.toarray()
    val_array = X_val_transformed.toarray()
else:
    train_array = X_train_transformed
    val_array = X_val_transformed

pd.DataFrame(
    train_array,
    columns=feature_names
).to_csv("data/model/train_preprocessed.csv", index=False)

pd.DataFrame(
    val_array,
    columns=feature_names
).to_csv("data/model/validation_preprocessed.csv", index=False)

print("\nPreprocessing completed successfully!")
