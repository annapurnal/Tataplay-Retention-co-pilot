
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. LOAD DATA
# ==========================================

train = pd.read_csv("data/model/train.csv")
val = pd.read_csv("data/model/validation.csv")
test = pd.read_csv("data/model/test.csv")

target = "churned"

numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

features = numeric_features + categorical_features

X_train = train[features]
y_train = train[target].astype(int)

X_val = val[features]
y_val = val[target].astype(int)

X_test = test[features]
y_test = test[target].astype(int)

# ==========================================
# 2. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# ==========================================
# 3. CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ==========================================
# 4. TUNE LOGISTIC REGRESSION
# ==========================================

print("\nTuning Logistic Regression...")

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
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

print("Logistic best parameters:", lr_search.best_params_)
print("Logistic CV F1:", round(lr_search.best_score_, 3))

# Fit final tuned model using training data
lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        C=lr_search.best_params_["classifier__C"]
    ))
])

lr_model.fit(X_train, y_train)

# ==========================================
# 5. TUNE RANDOM FOREST
# ==========================================

print("\nTuning Random Forest...")

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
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

print("Random Forest best parameters:", rf_search.best_params_)
print("Random Forest CV F1:", round(rf_search.best_score_, 3))

# Fit final tuned model using training data
rf_params = rf_search.best_params_

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=rf_params["classifier__n_estimators"],
        max_depth=rf_params["classifier__max_depth"],
        max_features=rf_params["classifier__max_features"],
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

# ==========================================
# 6. COST FUNCTION
# ==========================================

def calculate_cost(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = 1200 * fn + 300 * fp

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(y_true, predictions),
        "Cost_INR": cost
    }

# ==========================================
# 7. FIND BEST THRESHOLD ON VALIDATION
# ==========================================

thresholds = [round(x, 2) for x in np.arange(0.10, 0.901, 0.05)]

lr_val_prob = lr_model.predict_proba(X_val)[:, 1]
rf_val_prob = rf_model.predict_proba(X_val)[:, 1]


def find_best_threshold(y_true, probabilities, model_name):

    rows = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        result = calculate_cost(y_true, predictions)

        rows.append({
            "Model": model_name,
            "Threshold": threshold,
            **result
        })

    curve = pd.DataFrame(rows)

    # Choose the cheapest validation threshold
    best_index = curve["Cost_INR"].idxmin()
    best_row = curve.loc[best_index]

    return best_row, curve


lr_best, lr_curve = find_best_threshold(
    y_val, lr_val_prob, "Logistic Regression"
)

rf_best, rf_curve = find_best_threshold(
    y_val, rf_val_prob, "Random Forest"
)

print("\n========== VALIDATION THRESHOLD RESULTS ==========")

print(
    "Logistic Regression threshold:",
    lr_best["Threshold"]
)
print(
    "Logistic Regression validation cost:",
    int(lr_best["Cost_INR"])
)

print(
    "Random Forest threshold:",
    rf_best["Threshold"]
)
print(
    "Random Forest validation cost:",
    int(rf_best["Cost_INR"])
)

# ==========================================
# 8. SELECT MODEL USING VALIDATION COST ONLY
# ==========================================

if rf_best["Cost_INR"] <= lr_best["Cost_INR"]:
    selected_name = "Random Forest"
    selected_threshold = float(rf_best["Threshold"])
else:
    selected_name = "Logistic Regression"
    selected_threshold = float(lr_best["Threshold"])

print("\nSelected model:", selected_name)
print("Selected threshold:", selected_threshold)

# ==========================================
# 9. TEST EVALUATION
# Only after thresholds are selected
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

# Evaluate both tuned models at their own
# validation-selected thresholds.

lr_test_prob = lr_model.predict_proba(X_test)[:, 1]
rf_test_prob = rf_model.predict_proba(X_test)[:, 1]

lr_test_pred = (lr_test_prob >= float(lr_best["Threshold"])).astype(int)
rf_test_pred = (rf_test_prob >= float(rf_best["Threshold"])).astype(int)

lr_test_result = calculate_cost(y_test, lr_test_pred)
rf_test_result = calculate_cost(y_test, rf_test_pred)

test_results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Threshold": float(lr_best["Threshold"]),
        **lr_test_result
    },
    {
        "Model": "Random Forest",
        "Threshold": float(rf_best["Threshold"]),
        **rf_test_result
    }
])

# ==========================================
# 10. REFERENCE POLICIES
# ==========================================

test_churners = int(y_test.sum())
test_non_churners = len(y_test) - test_churners

no_action_cost = 1200 * test_churners
offer_everybody_cost = 300 * test_non_churners

print("Test churners:", test_churners)
print("No-action cost:", no_action_cost)
print("Offer-everybody cost:", offer_everybody_cost)

test_results["Cost as % of no-action"] = (
    test_results["Cost_INR"] / no_action_cost * 100
)

print("\nModel test results:")
print(test_results.round(3).to_string(index=False))

# ==========================================
# 11. SELECTED MODEL REQUIREMENT CHECK
# ==========================================

selected_result = (
    rf_test_result
    if selected_name == "Random Forest"
    else lr_test_result
)

print("\n========== FINAL ACCEPTANCE CHECK ==========")

print("Selected model:", selected_name)
print("Test cost:", selected_result["Cost_INR"])
print("Test recall:", round(selected_result["Recall"], 3))
print("Test F1:", round(selected_result["F1"], 3))
print("60% cost limit:", round(0.60 * no_action_cost))

passed = (
    selected_result["Cost_INR"] <= 0.60 * no_action_cost
    and selected_result["Recall"] >= 0.55
    and selected_result["F1"] >= 0.50
)

print("Assignment requirements passed:", passed)

# ==========================================
# 12. SAVE RESULTS
# ==========================================

os.makedirs("data/model", exist_ok=True)

lr_curve.to_csv(
    "data/model/logistic_validation_cost_curve.csv",
    index=False
)

rf_curve.to_csv(
    "data/model/random_forest_validation_cost_curve.csv",
    index=False
)

test_results.to_csv(
    "data/model/final_test_results.csv",
    index=False
)

pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Chosen validation threshold": float(lr_best["Threshold"]),
        "Validation cost": int(lr_best["Cost_INR"])
    },
    {
        "Model": "Random Forest",
        "Chosen validation threshold": float(rf_best["Threshold"]),
        "Validation cost": int(rf_best["Cost_INR"])
    }
]).to_csv(
    "data/model/validation_threshold_results.csv",
    index=False
)

print("\nAll results saved successfully!")
