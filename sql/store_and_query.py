
import pandas as pd
import sqlite3
import os
import re

# ==========================================
# 1. LOAD CLEAN CSV FILES
# ==========================================

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# ==========================================
# 2. CREATE SQLITE DATABASE
# ==========================================

os.makedirs("data", exist_ok=True)

conn = sqlite3.connect("data/tataplay.db")

subs.to_sql("subscribers", conn, if_exists="replace", index=False)
rech.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

print("Database created successfully!")
print("Tables stored: subscribers, recharges, plans")

# ==========================================
# 3. READ SQL QUERIES FROM FILE
# ==========================================

with open("sql/queries.sql", "r", encoding="utf-8") as f:
    sql_text = f.read()

# Split into Q1, Q2, Q3 and Q4
sections = re.split(r"(?=-- Q[1-4]:)", sql_text)

queries = {}

for section in sections:
    match = re.match(r"-- Q([1-4]):", section.strip())
    if match:
        q_number = int(match.group(1))
        queries[q_number] = section.strip()

# ==========================================
# 4. EXECUTE Q1
# ==========================================

print("\n========== Q1: REVENUE BY PLAN ==========")

q1 = pd.read_sql_query(queries[1], conn)
print(q1.to_string(index=False))

# Confirm Q1 using pandas groupby
print("\nPANDAS GROUPBY VERIFICATION")

successful = rech[rech["status"] == "success"].copy()

q1_check = (
    successful
    .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
    .merge(plans[["plan_id", "plan_name"]], on="plan_id")
    .groupby("plan_name")
    .agg(
        total_revenue=("amount_inr", "sum"),
        avg_recharge=("amount_inr", "mean"),
        subscriber_count=("subscriber_id", "nunique")
    )
    .reset_index()
)

q1_check["avg_recharge"] = q1_check["avg_recharge"].round(2)

print(q1_check.to_string(index=False))

# ==========================================
# 5. EXECUTE Q2
# ==========================================

print("\n========== Q2: NEVER SUCCESSFULLY RECHARGED ==========")

q2 = pd.read_sql_query(queries[2], conn)

print(q2.to_string(index=False))

print("\nTotal subscribers:", len(q2))
print("Subscribers with zero tenure:",
      (q2["tenure_months"] == 0).sum())

print(
    "\nExplanation: An INNER JOIN keeps only subscribers "
    "with matching successful recharge records. Therefore, "
    "the 76 subscribers without successful recharges would "
    "be silently excluded from the result."
)

# ==========================================
# 6. EXECUTE Q3
# ==========================================

print("\n========== Q3: CITY-WISE RANKING ==========")

q3 = pd.read_sql_query(queries[3], conn)

print("\nSubscribers with RANK() = 1 per city:")

rank_counts = (
    q3[q3["rank_value"] == 1]
    .groupby("city")
    .size()
    .rename("subscribers_with_rank_1")
)

print(rank_counts.to_string())

print("\nKOLKATA: FIRST FOUR ROWS")

kolkata = q3[q3["city"] == "Kolkata"].head(4)

print(kolkata.to_string(index=False))

print(
    "\nFor selecting exactly one top spender per city, "
    "ROW_NUMBER() is appropriate because it assigns exactly "
    "one first-place row per city using subscriber_id to break ties. "
    "RANK() and DENSE_RANK() can return multiple first-place "
    "subscribers when totals are tied."
)

# ==========================================
# 7. EXECUTE Q4
# ==========================================

print("\n========== Q4: TP00010 RUNNING TOTAL ==========")

q4 = pd.read_sql_query(queries[4], conn)

print(q4.to_string(index=False))

print("\nNumber of successful recharges:", len(q4))

if not q4.empty:
    print("Final running total:",
          q4["running_total"].iloc[-1])

# ==========================================
# 8. CLOSE DATABASE
# ==========================================

conn.close()

print("\n========== COMPLETED ==========")
print("Database: data/tataplay.db")
print("SQL queries: sql/queries.sql")
