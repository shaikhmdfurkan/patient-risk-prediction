import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=== Patient Risk Prediction System ===\n")

# Step 1: Load and explore data
print("1. Loading and exploring data...")
df = pd.read_csv('data/sample_data.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Readmission rate: {df['readmitted'].mean():.2%}")

# Step 2: Prepare features and target
print("\n2. Preparing features...")
X = df.drop(['patient_id', 'readmitted'], axis=1)  # Remove ID and target
y = df['readmitted']

# Step 3: Scale features
print("3. Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Split data
print("4. Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Step 5: Train models
print("5. Training models...")

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)[:, 1]

# XGBoost
xgb_model = XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_proba = xgb_model.predict_proba(X_test)[:, 1]

# Step 6: Evaluate models
print("\n6. Model Performance:")
print("-" * 40)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_proba)

xgb_accuracy = accuracy_score(y_test, xgb_pred)
xgb_auc = roc_auc_score(y_test, xgb_proba)

print(f"Random Forest:")
print(f"  Accuracy:  {rf_accuracy:.4f}")
print(f"  AUC Score: {rf_auc:.4f}")

print(f"\nXGBoost:")
print(f"  Accuracy:  {xgb_accuracy:.4f}")
print(f"  AUC Score: {xgb_auc:.4f}")

# Step 7: Feature importance
print("\n7. Feature Importance (Top 5):")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head())

print("\n✅ Phase 1 Complete! Ready for dashboard development.")