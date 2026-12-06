
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load dataset
df = pd.read_csv("data/raw/subscribers.csv")

# 2. Select required columns
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# 3. Standardise the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Run K-means for K = 2 to 8
results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": round(inertia, 2),
        "Silhouette Score": round(silhouette, 3)
    })

# 5. Display results
results_df = pd.DataFrame(results)

print("\nK-MEANS CLUSTERING RESULTS")
print(results_df.to_string(index=False))

# 6. Plot elbow curve
plt.plot(
    results_df["K"],
    results_df["Inertia"],
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(range(2, 9))
plt.grid(True)

plt.show()

# 7. Save results
results_df.to_csv("kmeans_results.csv", index=False)

print("\nResults saved successfully!")
# Fit final K=4 model for segment profiling
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["cluster"] = kmeans.fit_predict(X_scaled)


# ==========================================
# 8. SEGMENT PROFILING AND BUSINESS NAMING
# ==========================================

import os
import numpy as np

df["churned"] = pd.to_numeric(
    df["churned"], errors="coerce"
)

profile = df.groupby("cluster").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] *= 100

# Identify Premium and At-Risk
premium_id = profile.loc[
    profile["mean_monthly_recharge"].idxmax(),
    "cluster"
]

at_risk_id = profile.loc[
    profile["churn_rate"].idxmax(),
    "cluster"
]

segment_names = {}
segment_actions = {}

for _, row in profile.iterrows():

    cid = row["cluster"]

    if cid == premium_id and cid == at_risk_id:
        name = "Premium At-Risk"
        action = "Provide loyalty rewards and urgent retention offers."

    elif cid == premium_id:
        name = "Premium"
        action = "Offer loyalty rewards and exclusive premium content."

    elif cid == at_risk_id:
        name = "At-Risk"
        action = "Provide retention offers and renewal reminders."

    elif row["mean_weekly_hours"] >= profile[
        "mean_weekly_hours"
    ].median():
        name = "Engaged"
        action = "Encourage plan upgrades and add-on subscriptions."

    else:
        name = "Regular"
        action = "Improve engagement through personalised recommendations."

    segment_names[cid] = name
    segment_actions[cid] = action

profile["segment_name"] = profile["cluster"].map(segment_names)
profile["recommended_action"] = profile["cluster"].map(segment_actions)

print("\n========== SEGMENT PROFILE ==========")
print(profile.round(2).to_string(index=False))
