import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("UCI_Credit_Card.csv")

# ID is just an identifier and not useful for modeling
df.drop(columns=["ID"], inplace=True)

# (a) Income: assume income is proportional to LIMIT_BAL with some randomness
np.random.seed(42)
df["ANNUAL_INCOME"] = df["LIMIT_BAL"] * np.random.uniform(1.5, 3.0, size=len(df))

# (b) Employment stability: years at current job (0–20 years)
df["YEARS_AT_JOB"] = np.random.randint(0, 21, size=len(df))

# (c) Number of other active credit cards (0–5)
df["OTHER_CARDS"] = np.random.randint(0, 6, size=len(df))

# (d) Average monthly savings (linked to income)
df["AVG_SAVINGS"] = df["ANNUAL_INCOME"] * np.random.uniform(0.05, 0.3, size=len(df))

# (e) Spending categories (monthly % distribution of total spend)
categories = ["SPEND_FOOD", "SPEND_TRAVEL", "SPEND_LUXURY", "SPEND_EDUCATION", "SPEND_HEALTHCARE"]
spend_distribution = np.random.dirichlet(np.ones(len(categories)), size=len(df))  # each row sums to 1
for i, cat in enumerate(categories):
    df[cat] = spend_distribution[:, i] * df[["BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6"]].mean(axis=1)

# (f) Cash advance frequency (0–10 per year)
df["CASH_ADVANCE_COUNT"] = np.random.randint(0, 11, size=len(df))

# (g) Customer tenure with bank (1–15 years)
df["BANK_TENURE"] = np.random.randint(1, 16, size=len(df))

df.to_csv("UCI_Credit_Card_Extended.csv", index=False)

print("Extended dataset created with new features! Shape:", df.shape)
print("Columns now:", df.columns.tolist())
