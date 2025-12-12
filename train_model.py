import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
import joblib

# Load dataset
df = pd.read_csv("telco.csv")

# Drop ID column
if "Customer ID" in df.columns:
    df = df.drop(columns=["Customer ID"])

# Create target column
df["Churn"] = df["Churn Label"].map({"Yes": 1, "No": 0})

# Drop leakage columns
leak_cols = [
    "Churn Label",
    "Customer Status",
    "Churn Category",
    "Churn Reason",
    "Churn Score",
    "CLTV",
]
for c in leak_cols:
    if c in df.columns:
        df = df.drop(columns=[c])

# Select useful features
feature_cols = [
    "Gender",
    "Senior Citizen",
    "Married",
    "Dependents",
    "Tenure in Months",
    "Phone Service",
    "Internet Service",
    "Internet Type",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Unlimited Data",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charge",
    "Total Charges",
    "Total Extra Data Charges",
    "Satisfaction Score",
]

df = df[feature_cols + ["Churn"]]

# Handle missing values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna("Unknown")
    else:
        df[col] = df[col].fillna(df[col].median())

# Prepare features
X = df[feature_cols]
y = df["Churn"]

# One-hot encode
X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# Train XGBoost
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
)
model.fit(X_train, y_train)

# Evaluate
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

print("\n=== TRAINING SUMMARY ===")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# Save model + feature list
joblib.dump(model, "xgb_churn.pkl")
joblib.dump(X_encoded.columns.tolist(), "xgb_feature_columns.pkl")

print("\nSaved: xgb_churn.pkl and xgb_feature_columns.pkl")
