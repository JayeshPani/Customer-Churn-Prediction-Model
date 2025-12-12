import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# =======================
# STEP 1: LOAD DATA
# =======================
df = pd.read_csv("telco.csv")

print("\n=== HEAD ===")
print(df.head())

print("\n=== INFO ===")
print(df.info())

# =======================
# STEP 2: CLEANING DATA
# =======================

# Drop ID column
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])
elif "Customer ID" in df.columns:
    df = df.drop(columns=["Customer ID"])

# Target column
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

# Handle missing values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna("Unknown")
    else:
        df[col] = df[col].fillna(df[col].median())

# =======================
# STEP 3: FEATURES / LABEL
# =======================
X = df.drop(columns=["Churn"])
y = df["Churn"]

# One-hot encode categorical columns
X = pd.get_dummies(X, drop_first=True)

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)

# =======================
# STEP 4: TRAIN / TEST SPLIT
# =======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale numeric values (for logistic regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =======================
# STEP 5: LOGISTIC REGRESSION
# =======================
print("\n=== LOGISTIC REGRESSION RESULTS ===")

log_reg = LogisticRegression(max_iter=1000, class_weight="balanced")
log_reg.fit(X_train_scaled, y_train)

y_pred_lr = log_reg.predict(X_test_scaled)
y_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

print("ROC-AUC:", roc_auc_score(y_test, y_proba_lr))

# =======================
# STEP 6: XGBOOST MODEL
# =======================
print("\n=== XGBOOST RESULTS ===")

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)
y_proba_xgb = xgb.predict_proba(X_test)[:, 1]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_xgb))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_xgb))

print("ROC-AUC:", roc_auc_score(y_test, y_proba_xgb))
