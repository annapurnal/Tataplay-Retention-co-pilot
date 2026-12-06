print("===== NEW FILE RUNNING =====")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/raw/subscribers.csv")

revenue_df = df

print("\n========== CHURN CHECK ==========")

print(revenue_df["churned"].value_counts(dropna=False))

print("\nUnique values:")
print(revenue_df["churned"].unique())

print("\nData type:")
print(revenue_df["churned"].dtype)


print("Original dataset shape:", df.shape)

# ==========================================
# 2. COLLINEARITY ANALYSIS
# ==========================================

corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = df[corr_features].corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(3))

print("\n========== PAIRS WITH ABSOLUTE CORRELATION > 0.9 ==========")

for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):
        corr = correlation_matrix.iloc[i, j]

        if abs(corr) > 0.9:
            print(
                f"{corr_features[i]} - {corr_features[j]}: "
                f"{corr:.3f}"
            )

# ==========================================
# 3. PREPARE SPEND MODEL DATA
# ==========================================

target = "next_cycle_recharge_inr"

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Use only subscribers who have not churned
df["churned"] = pd.to_numeric(
    df["churned"], errors="coerce"
)

active_df = df[df["churned"] == 0].copy()

# Remove rows with missing modelling values
active_df = active_df.dropna(
    subset=features + [target]
)

X = active_df[features]
y = active_df[target]

print("\n========== DATASET INFORMATION ==========")
print("Active subscribers:", len(active_df))

# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# ==========================================
# 5. DEFINE MODEL PIPELINES
# ==========================================

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# ==========================================
# 6. LINEAR REGRESSION
# ==========================================

linear_pipeline.fit(X_train, y_train)

linear_cv = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
).mean()

# ==========================================
# 7. RIDGE REGRESSION WITH GRID SEARCH
# ==========================================

ridge_grid = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_
ridge_alpha = ridge_grid.best_params_["model__alpha"]
ridge_cv = ridge_grid.best_score_

# ==========================================
# 8. LASSO REGRESSION WITH GRID SEARCH
# ==========================================

lasso_grid = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_
lasso_alpha = lasso_grid.best_params_["model__alpha"]
lasso_cv = lasso_grid.best_score_

# ==========================================
# 9. MODEL EVALUATION
# ==========================================

models = {
    "Linear Regression": linear_pipeline,
    "Ridge Regression": best_ridge,
    "Lasso Regression": best_lasso
}

cv_scores = {
    "Linear Regression": linear_cv,
    "Ridge Regression": ridge_cv,
    "Lasso Regression": lasso_cv
}

best_alphas = {
    "Linear Regression": "N/A",
    "Ridge Regression": ridge_alpha,
    "Lasso Regression": lasso_alpha
}

results = []

print("\n========== MODEL PERFORMANCE ==========")

for name, model in models.items():

    predictions = model.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    results.append({
        "Model": name,
        "Best Alpha": best_alphas[name],
        "CV R2": cv_scores[name],
        "Test R2": test_r2,
        "MAE": mae,
        "RMSE": rmse
    })

results_df = pd.DataFrame(results)

print(results_df.round(4).to_string(index=False))

# ==========================================
# 10. LASSO FEATURE SELECTION
# ==========================================

lasso_coefficients = pd.Series(
    best_lasso.named_steps["model"].coef_,
    index=features
)

print("\n========== LASSO COEFFICIENTS ==========")
print(lasso_coefficients)

zero_features = lasso_coefficients[
    lasso_coefficients == 0
].index.tolist()

print("\nFeatures with exactly zero coefficients:")
print(zero_features)

# ==========================================
# 11. COEFFICIENT STABILITY EXPERIMENT
# ==========================================

linear_coefficients = []
ridge_coefficients = []

for k in range(5):

    # Random 80% subsample of training rows
    X_sample = X_train.sample(
        frac=0.8,
        random_state=k
    )

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression pipeline
    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability.fit(X_sample, y_sample)

    linear_coef = linear_stability.named_steps[
        "model"
    ].coef_

    hours_index = features.index(
        "hours_watched_per_week"
    )

    linear_coefficients.append(
        linear_coef[hours_index]
    )

    # Ridge with alpha=30
    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability.fit(X_sample, y_sample)

    ridge_coef = ridge_stability.named_steps[
        "model"
    ].coef_

    ridge_coefficients.append(
        ridge_coef[hours_index]
    )

# Population standard deviation (ddof=0)
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\n========== COEFFICIENT STABILITY ==========")

print("Linear Regression coefficients:")
print(linear_coefficients)

print("Ridge coefficients:")
print(ridge_coefficients)

print("\nPopulation standard deviation:")
print("Linear Regression:", round(linear_std, 4))
print("Ridge Regression:", round(ridge_std, 4))

print("\nStability improvement:")
print("Ridge has smaller coefficient variation:",
      ridge_std < linear_std)

# ==========================================
# 12. SAVE RESULTS
# ==========================================

import os

os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/spend_model_results.csv",
    index=False
)

correlation_matrix.to_csv(
    "outputs/correlation_matrix.csv"
)

lasso_coefficients.to_csv(
    "outputs/lasso_coefficients.csv",
    header=["coefficient"]
)

print("\nAll results saved successfully!")
print("outputs/spend_model_results.csv")
print("outputs/correlation_matrix.csv")
print("outputs/lasso_coefficients.csv")


# ==========================================
# 13. REVENUE AT RISK ANALYSIS
# ==========================================

from sklearn.linear_model import LogisticRegression

print("\n========== REVENUE AT RISK ==========")

# Load the complete clean subscriber dataset
revenue_df = pd.read_csv("data/raw/subscribers.csv")# Check full dataset churn counts
print("\nFULL DATASET CHURN COUNTS:")
print(revenue_df["churned"].value_counts(dropna=False))

# Create train/test split
train_all, test_all = train_test_split(
    revenue_df,
    test_size=0.2,
    random_state=42
)

# Check training dataset churn counts
print("\nTRAINING DATA CHURN COUNTS:")
print(train_all["churned"].value_counts(dropna=False))
print("\nFULL DATASET CHURN COUNTS:")
print(revenue_df["churned"].value_counts(dropna=False).to_dict())

print("\nTRAINING DATA CHURN COUNTS:")
print(train_all["churned"].value_counts(dropna=False).to_dict())
print("\n========== CHURN COLUMN CHECK ==========")

print("Original churn values:")
print(revenue_df["churned"].value_counts(dropna=False))

print("\nUnique churn values:")
print(revenue_df["churned"].unique())

print("\nChurn data type:")
print(revenue_df["churned"].dtype)

revenue_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

revenue_df["churned"] = pd.to_numeric(
    revenue_df["churned"], errors="coerce"
)

# Keep rows with all required information
revenue_df = revenue_df.dropna(
    subset=revenue_features + [target, "churned", "subscriber_id"]
).copy()

# Split ALL subscribers so the test set includes churned customers

# Create a separate dataset for churn prediction
churn_df = pd.read_csv("data/raw/subscribers.csv")

churn_df["churned"] = pd.to_numeric(
    churn_df["churned"], errors="coerce"
)

churn_df = churn_df.dropna(
    subset=revenue_features + ["churned"]
).copy()

train_all, test_all = train_test_split(
    churn_df,
    test_size=0.2,
    random_state=42,
    stratify=churn_df["churned"]
)

print("\n========== FINAL CHURN SPLIT ==========")

print("Training churn counts:")
print(train_all["churned"].value_counts())

print("\nTesting churn counts:")
print(test_all["churned"].value_counts())

print("Total test subscribers:", len(test_all))

# ------------------------------------------
# 13A. FIT RIDGE ON NON-CHURNED TRAINING DATA
# ------------------------------------------

ridge_train = train_all[train_all["churned"] == 0]

X_ridge_train = ridge_train[revenue_features]
y_ridge_train = ridge_train[target]

ridge_revenue_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_revenue_grid = GridSearchCV(
    ridge_revenue_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

ridge_revenue_grid.fit(
    X_ridge_train,
    y_ridge_train
)

best_revenue_ridge = ridge_revenue_grid.best_estimator_

print(
    "Best Ridge alpha:",
    ridge_revenue_grid.best_params_["model__alpha"]
)

# Predict recharge for EVERY test subscriber
predicted_recharge = best_revenue_ridge.predict(
    test_all[revenue_features]
)

# ------------------------------------------
# 13B. ESTIMATE CHURN PROBABILITY
# ------------------------------------------

print("\n========== CHURN DEBUG ==========")

print("Original train_all shape:")
print(train_all.shape)

print("\nChurn values BEFORE dropna:")
print(train_all["churned"].value_counts(dropna=False))

print("\nMissing values in revenue features:")
print(train_all[revenue_features].isna().sum())

# Use all subscribers for churn prediction
churn_train = train_all.dropna(
    subset=revenue_features + ["churned"]
).copy()

churn_train["churned"] = churn_train["churned"].astype(int)

print("Churn classes in training data:")
print(churn_train["churned"].value_counts())

# Check that both classes exist
if churn_train["churned"].nunique() < 2:
    raise ValueError(
        "Churn training data contains only one class. "
        "Check the original churned column."
    )

churn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000))
])

churn_pipeline.fit(
    churn_train[revenue_features],
    churn_train["churned"]
)


# Calculate probability of churn = 1
churn_class_index = list(
    churn_pipeline.named_steps["model"].classes_
).index(1)

churn_probability = churn_pipeline.predict_proba(
    test_all[revenue_features]
)[:, churn_class_index]



# ------------------------------------------
# 13C. CALCULATE REVENUE AT RISK
# ------------------------------------------

priority = pd.DataFrame({
    "subscriber_id": test_all["subscriber_id"].values,
    "churn_probability": churn_probability,
    "predicted_next_recharge_inr": predicted_recharge,
    "churned": test_all["churned"].astype(int).values
})

priority["revenue_at_risk_inr"] = (
    priority["churn_probability"] *
    priority["predicted_next_recharge_inr"]
)

# ------------------------------------------
# 13D. ADD BUSINESS SEGMENT NAMES
# ------------------------------------------

segments_file = revenue_df[["subscriber_id"]].copy()

segments_file = segments_file.drop_duplicates(
    subset=["subscriber_id"]
).copy()
print("\n========== DUPLICATE ID CHECK ==========")

print("Total segment rows:", len(segments_file))

print(
    "Duplicate subscriber IDs:",
    segments_file["subscriber_id"].duplicated().sum()
)

segments_file["segment_name"] = np.where(
    segments_file["subscriber_id"].isin(
        priority.loc[
            priority["churn_probability"] >= 0.5,
            "subscriber_id"
        ]
    ),
    "High Churn Risk",
    "Normal Risk"
)

priority = priority.merge(
    segments_file[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="many_to_one"
)

# ------------------------------------------
# 13E. SELECT TOP 15 SUBSCRIBERS
# ------------------------------------------

retention_priority = priority.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15).copy()

retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# ------------------------------------------
# 13F. REPORT RESULTS
# ------------------------------------------

total_revenue_at_risk = (
    retention_priority["revenue_at_risk_inr"].sum()
)

actual_churned = int(
    retention_priority["churned"].sum()
)

print("\n========== TOP 15 RETENTION PRIORITY ==========")

print(retention_priority.round(2).to_string(index=False))

print("\nTotal revenue at risk (Top 15): INR",
      round(total_revenue_at_risk, 2))

print("Number who actually churned:",
      actual_churned, "out of 15")

# ------------------------------------------
# 13G. SAVE CSV
# ------------------------------------------

os.makedirs("outputs", exist_ok=True)

retention_priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nSaved successfully:")
print("outputs/retention_priority.csv")
churn_percentage = revenue_df["churned"].mean() * 100

print("Churn Percentage:", round(churn_percentage, 2), "%")
total_customers = len(revenue_df)

churned_customers = (revenue_df["churned"] == 1).sum()

churn_percentage = (
    churned_customers / total_customers
) * 100

print("Total Customers:", total_customers)
print("Churned Customers:", churned_customers)
print("Churn Percentage:", round(churn_percentage, 2), "%")
print("===== CHURN SECTION COMPLETED =====")

print("\n========== FIRST 5 ROWS ==========")
print(revenue_df.head())

print("\n========== COLUMN NAMES ==========")
print(revenue_df.columns.tolist())

print("\n========== TEST COMPLETED ==========")


print("===== REACHED FINAL SECTION =====")































