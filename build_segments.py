"""Create the Part C subscriber segment table required by the retention copilot."""

import os

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main():
    """Build K-means segments and persist outputs/segments.csv."""
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
    ]
    frame = subscribers.drop_duplicates(subset=["subscriber_id"]).copy()
    scaled = StandardScaler().fit_transform(frame[features])
    model = KMeans(n_clusters=4, n_init=10, random_state=42)
    frame["cluster"] = model.fit_predict(scaled)

    profile = frame.groupby("cluster").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    ).reset_index()

    premium_id = int(profile.loc[
        profile["mean_monthly_recharge"].idxmax(), "cluster"
    ])
    at_risk_id = int(profile.loc[
        profile["churn_rate"].idxmax(), "cluster"
    ])
    median_hours = profile["mean_weekly_hours"].median()
    names = {}
    for _, row in profile.iterrows():
        cluster_id = int(row["cluster"])
        if cluster_id == premium_id and cluster_id == at_risk_id:
            names[cluster_id] = "Premium At-Risk"
        elif cluster_id == premium_id:
            names[cluster_id] = "Premium"
        elif cluster_id == at_risk_id:
            names[cluster_id] = "At-Risk"
        elif row["mean_weekly_hours"] >= median_hours:
            names[cluster_id] = "Engaged"
        else:
            names[cluster_id] = "Regular"

    frame["segment_name"] = frame["cluster"].map(names)
    os.makedirs("outputs", exist_ok=True)
    frame[["subscriber_id", "segment_name"]].to_csv(
        "outputs/segments.csv",
        index=False,
    )

    priority = pd.read_csv("outputs/retention_priority.csv")
    segment_map = dict(zip(
        frame["subscriber_id"],
        frame["segment_name"],
    ))
    priority["segment_name"] = priority["subscriber_id"].map(segment_map)
    priority.to_csv("outputs/retention_priority.csv", index=False)
    print(profile.to_string(index=False))
    print("Saved outputs/segments.csv")


if __name__ == "__main__":
    main()
