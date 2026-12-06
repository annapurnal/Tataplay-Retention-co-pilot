
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import confusion_matrix

# ==========================================
# 1. LOAD DATA
# ==========================================

train = pd.read_csv("data/model/train.csv")
val = pd.read_csv("data/model/validation.csv")
test = pd.read_csv("data/model/test.csv")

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

features = numeric_features + categorical_features

X_train = train[features]
y_train = train[target].astype(int)

X_val = val[features]
y_val = val[target].astype(int)

X_test = test[features]
y_test = test[target].astype(int)

print("Training rows:", len(train))
print("Validation rows:", len(val))
print("Test rows:", len(test))

# ==========================================
# 2. PREPROCESSING
# ==========================================

def create_preprocessor():

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ])

# ==========================================
# 3. CROSS VALIDATION SETTINGS
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ==========================================
# 4. TUNE RANDOM FOREST
# ==========================================

print("\nTuning Random Forest...")

rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=False
)

rf_search.fit(X_train, y_train)

print("Best RF parameters:", rf_search.best_params_)
print("Best RF CV F1:", round(rf_search.best_score_, 3))

rf_params = rf_search.best_params_

rf_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=rf_params["classifier__n_estimators"],
        max_depth=rf_params["classifier__max_depth"],
        max_features=rf_params["classifier__max_features"],
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

# ==========================================
# 5. TUNE LOGISTIC REGRESSION
# ==========================================

print("\nTuning Logistic Regression...")

lr_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    lr_pipeline,
    lr_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=False
)

lr_search.fit(X_train, y_train)

print("Best LR parameters:", lr_search.best_params_)
print("Best LR CV F1:", round(lr_search.best_score_, 3))

lr_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        C=lr_search.best_params_["classifier__C"]
    ))
])

lr_model.fit(X_train, y_train)

# ==========================================
# 6. FIND THRESHOLDS USING VALIDATION ONLY
# ==========================================

def calculate_cost(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return 1200 * fn + 300 * fp


thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

lr_val_prob = lr_model.predict_proba(X_val)[:, 1]
rf_val_prob = rf_model.predict_proba(X_val)[:, 1]

lr_costs = [
    calculate_cost(y_val, lr_val_prob, t)
    for t in thresholds
]

rf_costs = [
    calculate_cost(y_val, rf_val_prob, t)
    for t in thresholds
]

lr_threshold = float(thresholds[np.argmin(lr_costs)])
rf_threshold = float(thresholds[np.argmin(rf_costs)])

lr_best_cost = min(lr_costs)
rf_best_cost = min(rf_costs)

print("\nValidation threshold results:")
print("Logistic threshold:", lr_threshold)
print("Logistic validation cost:", lr_best_cost)
print("Random Forest threshold:", rf_threshold)
print("Random Forest validation cost:", rf_best_cost)

# Select model using validation cost only
if rf_best_cost <= lr_best_cost:
    selected_name = "Random Forest"
    selected_model = rf_model
    selected_threshold = rf_threshold
else:
    selected_name = "Logistic Regression"
    selected_model = lr_model
    selected_threshold = lr_threshold

print("\nSelected model:", selected_name)
print("Selected threshold:", selected_threshold)

# ==========================================
# 7. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

rf_preprocessor = rf_model.named_steps["preprocessor"]

feature_names = rf_preprocessor.get_feature_names_out()

rf_importances = rf_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_importances
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP FIVE FEATURES:")
print(importance_df.head(5).to_string(index=False))

# Save all feature importances
os.makedirs("outputs", exist_ok=True)

importance_df.to_csv(
    "outputs/random_forest_feature_importance.csv",
    index=False
)

# ==========================================
# 8. LOGISTIC REGRESSION COEFFICIENTS
# ==========================================

print("\n========== LOGISTIC REGRESSION COEFFICIENTS ==========")

lr_preprocessor = lr_model.named_steps["preprocessor"]

lr_feature_names = lr_preprocessor.get_feature_names_out()

lr_coefficients = lr_model.named_steps[
    "classifier"
].coef_[0]

coefficient_df = pd.DataFrame({
    "Feature": lr_feature_names,
    "Coefficient": lr_coefficients
})

# Show the requested numeric features
requested_features = [
    "tenure_months",
    "support_calls_90d",
    "n_failed_6m",
    "recency_days",
    "n_success_6m"
]

print("\nSelected coefficients:")

print(
    coefficient_df[
        coefficient_df["Feature"].isin(
            ["numeric__" + f for f in requested_features]
        )
    ].to_string(index=False)
)

coefficient_df.to_csv(
    "outputs/logistic_regression_coefficients.csv",
    index=False
)

# ==========================================
# 9. SAVE SELECTED PIPELINE
# ==========================================

print("\n========== SAVING SELECTED MODEL ==========")

joblib.dump(
    selected_model,
    "outputs/churn_model.joblib"
)

# Save threshold separately
with open("outputs/churn_threshold.txt", "w") as f:
    f.write(str(selected_threshold))

print("Model saved: outputs/churn_model.joblib")

# ==========================================
# 10. RELOAD MODEL
# ==========================================

loaded_model = joblib.load(
    "outputs/churn_model.joblib"
)

print("Model successfully reloaded.")

# ==========================================
# 11. VERIFY EXACT PREDICTION REPRODUCTION
# ==========================================

original_probabilities = selected_model.predict_proba(X_test)[:, 1]

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

original_predictions = (
    original_probabilities >= selected_threshold
).astype(int)

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

print(
    "Probabilities exactly match:",
    np.array_equal(original_probabilities, reloaded_probabilities)
)

print(
    "Predictions exactly match:",
    np.array_equal(original_predictions, reloaded_predictions)
)

assert np.array_equal(
    original_predictions,
    reloaded_predictions
), "Predictions do not match!"

# ==========================================
# 12. GENERATE TEST SCORES
# ==========================================

scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"],
    "churn_probability": reloaded_probabilities,
    "churned": reloaded_predictions
})

scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("\nTest scores saved.")

print("Test score rows:", len(scores))
print("\nFirst five predictions:")
print(scores.head().to_string(index=False))

# ==========================================
# 13. FINAL CHECKS
# ==========================================

print("\n========== FINAL CHECKS ==========")

print(
    "Test score shape:",
    scores.shape
)

print(
    "Missing score values:",
    scores.isnull().sum().sum()
)

print(
    "Model file exists:",
    os.path.exists("outputs/churn_model.joblib")
)

print(
    "Test score file exists:",
    os.path.exists("outputs/test_scores.csv")
)

assert len(scores) == len(test) == 480
assert scores["subscriber_id"].is_unique
assert scores["churn_probability"].between(0, 1).all()
assert scores.isnull().sum().sum() == 0

print("\nALL TASKS COMPLETED SUCCESSFULLY!")

