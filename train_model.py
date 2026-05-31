import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import seaborn as sns
import joblib

# ── 1. Load data ─────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("network_data.csv")

X = df.drop(columns=['label'])
y = df['label']

label_names = ['Normal', 'DDoS', 'Port Scan', 'Brute Force']

print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Class distribution:\n{y.value_counts().sort_index()}")

# ── 2. Split data ─────────────────────────────────────────────────────────────
print("\nSplitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# ── 3. Handle class imbalance with SMOTE ─────────────────────────────────────
print("\nApplying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
print(f"Balanced training samples: {len(X_train_balanced)}")
print(f"Balanced class distribution:\n{pd.Series(y_train_balanced).value_counts().sort_index()}")

# ── 4. Scale features ─────────────────────────────────────────────────────────
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled  = scaler.transform(X_test)

# ── 5. Train Random Forest ────────────────────────────────────────────────────
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_scaled, y_train_balanced)
rf_preds = rf_model.predict(X_test_scaled)

print("\nRandom Forest Results:")
print(classification_report(y_test, rf_preds, target_names=label_names))

# ── 6. Train XGBoost ──────────────────────────────────────────────────────────
print("\nTraining XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='mlogloss',
    verbosity=0
)
xgb_model.fit(X_train_scaled, y_train_balanced)
xgb_preds = xgb_model.predict(X_test_scaled)

print("\nXGBoost Results:")
print(classification_report(y_test, xgb_preds, target_names=label_names))

# ── 7. Confusion matrix for best model ───────────────────────────────────────
print("\nGenerating confusion matrix...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, preds, title in zip(axes, [rf_preds, xgb_preds], ['Random Forest', 'XGBoost']):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_title(f'{title} Confusion Matrix')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("Saved confusion_matrix.png")

# ── 8. Feature importance ─────────────────────────────────────────────────────
print("\nGenerating feature importance...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis')
plt.title('Feature Importance - Random Forest')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
print("Saved feature_importance.png")

print("\nTop 5 most important features:")
print(feature_importance.head())

# ── 9. Save the best model ────────────────────────────────────────────────────
print("\nSaving models...")
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(xgb_model, 'xgb_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Models saved!")
print("\nTraining complete!")