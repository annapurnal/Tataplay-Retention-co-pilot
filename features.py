"""Shared subscriber feature-building logic for training and retention scoring."""

import sqlite3

import numpy as np
import pandas as pd


SNAPSHOT = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")

NUMERIC_FEATURES = [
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
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_row(subscriber_id, db_path="data/tataplay.db"):
    """Read one subscriber and build the full model feature row."""
    conn = sqlite3.connect(db_path)
    subscriber = pd.read_sql_query(
        """
        SELECT s.*, COALESCE(r.n_success_6m, 0) AS n_success_6m,
               COALESCE(r.n_failed_6m, 0) AS n_failed_6m,
               r.recency_days
        FROM subscribers s
        LEFT JOIN (
            SELECT subscriber_id,
                   SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS n_success_6m,
                   SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS n_failed_6m,
                   CAST(julianday('2026-03-31') -
                        julianday(MAX(CASE WHEN status = 'success' THEN recharge_date END))
                        AS INTEGER) AS recency_days
            FROM recharges
            WHERE date(recharge_date) BETWEEN '2025-10-01' AND '2026-03-31'
            GROUP BY subscriber_id
        ) r ON r.subscriber_id = s.subscriber_id
        WHERE s.subscriber_id = ?
        """,
        conn,
        params=(subscriber_id,),
    )
    conn.close()

    if subscriber.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    row = subscriber.iloc[[0]].copy()
    row = row.replace({None: np.nan})
    for column in NUMERIC_FEATURES:
        if column in row:
            row[column] = pd.to_numeric(row[column], errors="coerce")
    return row[FEATURE_COLUMNS]
