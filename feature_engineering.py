import pandas as pd

# Load dataset
df = pd.read_csv("UCI_Credit_Card_Extended.csv")

# 1. Payment-to-Bill Ratio
df["TOTAL_PAY_AMT"] = df[[f"PAY_AMT{i}" for i in range(1, 7)]].sum(axis=1)
df["TOTAL_BILL_AMT"] = df[[f"BILL_AMT{i}" for i in range(1, 7)]].sum(axis=1)
df["repayment_ratio"] = (df["TOTAL_PAY_AMT"] + 1) / (df["TOTAL_BILL_AMT"] + 1)

# 2. Average Utilization (limit usage)
df["avg_utilization"] = (
    df[[f"BILL_AMT{i}" for i in range(1, 7)]].mean(axis=1) / (df["LIMIT_BAL"] + 1)
)

# 3. Number of Late Payments
# (Use PAY_0, PAY_2, PAY_3, ..., PAY_6)
pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
df["num_late_payments"] = (df[pay_cols] > 0).sum(axis=1)

# 4. Max Utilization (worst-case usage)
df["max_utilization"] = (
    df[[f"BILL_AMT{i}" for i in range(1, 7)]].max(axis=1) / (df["LIMIT_BAL"] + 1)
)

# 5. Payment Consistency (variance in payments)
df["payment_std"] = df[[f"PAY_AMT{i}" for i in range(1, 7)]].std(axis=1)

# 6. Overdue Severity (average lateness level)
df["avg_late_severity"] = df[pay_cols].clip(lower=0).mean(axis=1)

df.to_csv("UCI_Credit_Card_Featured.csv", index=False)

print("Advanced feature engineering complete. Saved as 'UCI_Credit_Card_Featured.csv'")
