
import pandas as pd

file = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file)

print("FIRST 5 ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMNS")
print(df.columns.tolist())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDATA TYPES")
print(df.dtypes)

print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())
