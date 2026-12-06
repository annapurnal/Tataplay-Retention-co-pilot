
import pandas as pd

df = pd.read_csv("data/raw/subscribers.csv")

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCHURN COLUMN VALUES:")
print(df["churned"].value_counts(dropna=False))

print("\nUNIQUE VALUES:")
print(df["churned"].unique())

print("\nDATA TYPE:")
print(df["churned"].dtype)

print("\nFIRST 20 ROWS:")
print(df[["subscriber_id", "churned"]].head(20))
