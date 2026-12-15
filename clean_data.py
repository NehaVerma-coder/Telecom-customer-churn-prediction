
import pandas as pd

# Load Kaggle dataset
file = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file)

print("ORIGINAL DATASET:", df.shape)

# Remove duplicate records
print("\nDuplicate records:", df.duplicated().sum())
df = df.drop_duplicates()

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

# Check missing values
print("\nMissing values after conversion:")
print(df.isnull().sum())

# Check zero tenure
print("\nZero tenure customers:", (df["tenure"] == 0).sum())

# Fill missing TotalCharges with zero
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify cleaned data
print("\nFINAL DATASET:", df.shape)
print("\nRemaining missing values:", df.isnull().sum().sum())

# Save cleaned dataset
df.to_csv("cleaned_telco.csv", index=False)

print("\nSUCCESS: cleaned_telco.csv created!")
