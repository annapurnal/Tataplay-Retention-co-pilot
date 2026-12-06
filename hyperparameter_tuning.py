
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV

import os

# ==========================================
# 1. LOAD TRAINING DATA ONLY
# ==========================================

train = pd.read_csv("data/model/train.csv")

target = "churned"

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

feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
y_train = train[target].astype(int)

# ==========================================
# 2. CREATE PREPROCESSING PIPELINE
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# ==========================================
# 3. STRATIFIED 5-FOLD CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ==========================================
# 4. LOGISTIC REGRESSION GRID SEARCH
# ==========================================

print("\n========== LOGISTIC REGRESSION TUNING ==========")

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=False,
    return_train_score=True
)

logistic_search.fit(X_train, y_train)

print("Combinations:", len(logistic_search.cv_results_["params"]))
print("CV fits:", len(logistic_search.cv_results_["params"]) * 5)
print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:", round(logistic_search.best_score_, 3))

lr_index = logistic_search.best_index_

print(
    "Standard deviation:",
    round(logistic_search.cv_results_["std_test_score"][lr_index], 3)
)

# ==========================================
# 5. RANDOM FOREST GRID SEARCH
# ==========================================

print("\n========== RANDOM FOREST TUNING ==========")

forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

forest_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=False,
    return_train_score=True
)

forest_search.fit(X_train, y_train)

print("Combinations:", len(forest_search.cv_results_["params"]))
print("CV fits:", len(forest_search.cv_results_["params"]) * 5)
print("Best parameters:", forest_search.best_params_)
print("Best mean CV F1:", round(forest_search.best_score_, 3))

rf_index = forest_search.best_index_

print(
    "Standard deviation:",
    round(forest_search.cv_results_["std_test_score"][rf_index], 3)
)

# ==========================================
# 6. COMBINATION AND FIT COUNTS
# ==========================================

lr_combinations = len(logistic_search.cv_results_["params"])
rf_combinations = len(forest_search.cv_results_["params"])

lr_fits = lr_combinations * 5
rf_fits = rf_combinations * 5

print("\n========== GRID SEARCH SUMMARY ==========")

print("Logistic Regression combinations:", lr_combinations)
print("Logistic Regression CV fits:", lr_fits)

print("Random Forest combinations:", rf_combinations)
print("Random Forest CV fits:", rf_fits)

print("Total combinations:", lr_combinations + rf_combinations)
print("Total CV fits:", lr_fits + rf_fits)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

os.makedirs("data/model", exist_ok=True)

results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Best Parameters": str(logistic_search.best_params_),
        "Best Mean CV F1": logistic_search.best_score_,
        "CV F1 Standard Deviation":
            logistic_search.cv_results_["std_test_score"][lr_index],
        "Combinations": lr_combinations,
        "CV Fits": lr_fits
    },
    {
        "Model": "Random Forest",
        "Best Parameters": str(forest_search.best_params_),
        "Best Mean CV F1": forest_search.best_score_,
        "CV F1 Standard Deviation":
            forest_search.cv_results_["std_test_score"][rf_index],
        "Combinations": rf_combinations,
        "CV Fits": rf_fits
    }
])

results.to_csv(
    "data/model/cross_validation_results.csv",
    index=False
)

print("\n========== FINAL RESULTS ==========")
print(results.round(3).to_string(index=False))

print("\nCross-validation tuning completed!")
