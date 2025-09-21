import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("UCI_Credit_Card_Extended.csv")

print("Shape of dataset:", df.shape)
print("\nSummary statistics:")
print(df.describe())
print("\nMissing values per column:")
print(df.isnull().sum())

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

# 1–5: Distributions of numeric features
numeric_features = ["LIMIT_BAL", "ANNUAL_INCOME", "AGE", "YEARS_AT_JOB", "AVG_SAVINGS"]
for i, col in enumerate(numeric_features):
    sns.histplot(df[col], bins=40, kde=True, ax=axes[i], color="skyblue")
    axes[i].set_title(f"Distribution of {col}")

# 6: Correlation heatmap
corr = df[["LIMIT_BAL", "ANNUAL_INCOME", "AGE", "YEARS_AT_JOB", 
           "AVG_SAVINGS", "default.payment.next.month"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=axes[5], cbar=False)
axes[5].set_title("Correlation Heatmap")

# 7: Spending categories
spend_cols = ["SPEND_FOOD", "SPEND_TRAVEL", "SPEND_LUXURY", "SPEND_EDUCATION", "SPEND_HEALTHCARE"]
df[spend_cols].mean().plot(kind="bar", ax=axes[6], color="lightgreen")
axes[6].set_title("Average Spending by Category")
axes[6].set_ylabel("Avg Amount")

# 8–10: Default rates by categorical features
cat_features = ["EDUCATION", "MARRIAGE", "SEX"]
for j, col in enumerate(cat_features):
    sns.barplot(x=col, y="default.payment.next.month", 
                data=df, estimator=lambda x: sum(x)/len(x), ax=axes[7+j], palette="pastel")
    axes[7+j].set_title(f"Default Rate by {col}")
    axes[7+j].set_ylabel("Default Rate")

for k in range(10, len(axes)):
    fig.delaxes(axes[k])
plt.tight_layout()
plt.savefig("eda_summary.png", dpi=300)
plt.show()
