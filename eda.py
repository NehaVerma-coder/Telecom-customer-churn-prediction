
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("cleaned_telco.csv")

sns.set_theme(style="whitegrid")

print("DATASET SHAPE:", df.shape)

# 1. Overall churn distribution
print("\nCHURN COUNTS")
print(df["Churn"].value_counts())

print("\nCHURN PERCENTAGE")
print(df["Churn"].value_counts(normalize=True) * 100)

# 2. Churn by contract type
print("\nCHURN BY CONTRACT")
print(pd.crosstab(
    df["Contract"], df["Churn"], normalize="index"
) * 100)

# 3. Churn by payment method
print("\nCHURN BY PAYMENT METHOD")
print(pd.crosstab(
    df["PaymentMethod"], df["Churn"], normalize="index"
) * 100)

# 4. Average monthly charges by churn
print("\nAVERAGE MONTHLY CHARGES")
print(df.groupby("Churn")["MonthlyCharges"].mean())

# 5. Average tenure by churn
print("\nAVERAGE TENURE")
print(df.groupby("Churn")["tenure"].mean())

# VISUALIZATION 1: Churn distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("churn_distribution.png")
plt.show()

# VISUALIZATION 2: Churn by contract
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.savefig("churn_by_contract.png")
plt.show()

# VISUALIZATION 3: Monthly charges
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.savefig("monthly_charges.png")
plt.show()

# VISUALIZATION 4: Tenure distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df, x="tenure", hue="Churn",
    bins=30, kde=True, multiple="stack"
)
plt.title("Customer Tenure vs Churn")
plt.savefig("tenure_distribution.png")
plt.show()

# VISUALIZATION 5: Churn by payment method
plt.figure(figsize=(11, 5))
sns.countplot(data=df, x="PaymentMethod", hue="Churn")
plt.title("Churn by Payment Method")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("payment_method.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
