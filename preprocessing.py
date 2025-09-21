import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("UCI_Credit_Card_Featured.csv")

# Target variable
y = df["default.payment.next.month"]

# Drop target + IDs if present
X = df.drop(columns=["default.payment.next.month"])

# Identify categorical + numerical columns
categorical_cols = ["SEX", "EDUCATION", "MARRIAGE", "OTHER_CARDS"]  
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# One-hot encode categorical variables
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Scale numerical features
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save processed datasets
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Preprocessing complete. Saved train/test datasets:")
print("X_train.csv, X_test.csv, y_train.csv, y_test.csv")
print(f"Number of features after encoding: {X.shape[1]}")
