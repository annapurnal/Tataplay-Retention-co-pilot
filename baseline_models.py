
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import os

# ==========================================
# 1. LOAD TRAINING AND VALIDATION DATA
# ==========================================

train = pd.read_csv("data/model/train.csv")
val = pd.read_csv("data/model/validation.csv")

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

X_val = val[feature_columns]
y_val = val[target].astype(int)

# ==========================================
# 2. BUILD PREPROCESSING TRANSFORMER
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
# 3. HELPER FUNCTION
# ==========================================

def make_pipeline(classifier):
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


def evaluate_model(name, model):
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    results = {
        "Model": name,
        "Train Accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "Validation Accuracy": accuracy_score(
            y_val, val_predictions
        ),
        "Validation Precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "Validation Recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "Validation F1": f1_score(
            y_val, val_predictions, zero_division=0
        )
    }

    return results


# ==========================================
# 4. MAJORITY CLASS BASELINE
# ==========================================

print("\n========== MAJORITY CLASS BASELINE ==========")

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

baseline_accuracy = accuracy_score(
    y_val, baseline_predictions
)

baseline_f1 = f1_score(
    y_val, baseline_predictions, zero_division=0
)

print("Accuracy:", round(baseline_accuracy, 3))
print("Churn F1:", round(baseline_f1, 3))


# ==========================================
# 5. LOGISTIC REGRESSION
# ==========================================

print("\n========== LOGISTIC REGRESSION ==========")

logistic = make_pipeline(
    LogisticRegression(max_iter=1000)
)

logistic.fit(X_train, y_train)

logistic_predictions = logistic.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val, logistic_predictions
)

logistic_precision = precision_score(
    y_val, logistic_predictions, zero_division=0
)

logistic_recall = recall_score(
    y_val, logistic_predictions, zero_division=0
)

logistic_f1 = f1_score(
    y_val, logistic_predictions, zero_division=0
)

print("Accuracy:", round(logistic_accuracy, 3))
print("Precision:", round(logistic_precision, 3))
print("Recall:", round(logistic_recall, 3))
print("Churn F1:", round(logistic_f1, 3))


# ==========================================
# 6. UNRESTRICTED DECISION TREE
# ==========================================

print("\n========== UNRESTRICTED DECISION TREE ==========")

tree = make_pipeline(
    DecisionTreeClassifier(random_state=42)
)

tree.fit(X_train, y_train)

tree_train_predictions = tree.predict(X_train)
tree_val_predictions = tree.predict(X_val)

tree_train_accuracy = accuracy_score(
    y_train, tree_train_predictions
)

tree_val_f1 = f1_score(
    y_val, tree_val_predictions, zero_division=0
)

print("Training accuracy:", round(tree_train_accuracy, 3))
print("Validation churn F1:", round(tree_val_f1, 3))


# ==========================================
# 7. RANDOM FOREST
# ==========================================

print("\n========== RANDOM FOREST ==========")

forest = make_pipeline(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
)

forest.fit(X_train, y_train)

forest_train_predictions = forest.predict(X_train)
forest_val_predictions = forest.predict(X_val)

forest_train_accuracy = accuracy_score(
    y_train, forest_train_predictions
)

forest_val_f1 = f1_score(
    y_val, forest_val_predictions, zero_division=0
)

print("Training accuracy:", round(forest_train_accuracy, 3))
print("Validation churn F1:", round(forest_val_f1, 3))


# ==========================================
# 8. DECISION TREE MAX_DEPTH SWEEP
# ==========================================

print("\n========== DECISION TREE DEPTH SWEEP ==========")

depth_results = []

for depth in range(1, 11):

    depth_model = make_pipeline(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    depth_model.fit(X_train, y_train)

    train_pred = depth_model.predict(X_train)
    val_pred = depth_model.predict(X_val)

    train_acc = accuracy_score(
        y_train, train_pred
    )

    val_f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": train_acc,
        "validation_churn_F1": val_f1
    })

depth_table = pd.DataFrame(depth_results)

print(
    depth_table.round(3).to_string(index=False)
)

# ==========================================
# 9. SAVE RESULTS
# ==========================================

os.makedirs("data/model", exist_ok=True)

depth_table.to_csv(
    "data/model/tree_depth_results.csv",
    index=False
)

summary = pd.DataFrame([
    {
        "Model": "Majority baseline",
        "Validation Accuracy": baseline_accuracy,
        "Validation Precision": precision_score(
            y_val, baseline_predictions, zero_division=0
        ),
        "Validation Recall": recall_score(
            y_val, baseline_predictions, zero_division=0
        ),
        "Validation F1": baseline_f1
    },
    {
        "Model": "Logistic Regression",
        "Validation Accuracy": logistic_accuracy,
        "Validation Precision": logistic_precision,
        "Validation Recall": logistic_recall,
        "Validation F1": logistic_f1
    },
    {
        "Model": "Unrestricted Decision Tree",
        "Validation Accuracy": accuracy_score(
            y_val, tree_val_predictions
        ),
        "Validation Precision": precision_score(
            y_val, tree_val_predictions, zero_division=0
        ),
        "Validation Recall": recall_score(
            y_val, tree_val_predictions, zero_division=0
        ),
        "Validation F1": tree_val_f1
    },
    {
        "Model": "Random Forest",
        "Validation Accuracy": accuracy_score(
            y_val, forest_val_predictions
        ),
        "Validation Precision": precision_score(
            y_val, forest_val_predictions, zero_division=0
        ),
        "Validation Recall": recall_score(
            y_val, forest_val_predictions, zero_division=0
        ),
        "Validation F1": forest_val_f1
    }
])

summary.to_csv(
    "data/model/baseline_model_results.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(summary.round(3).to_string(index=False))

print("\nResults saved successfully!")
