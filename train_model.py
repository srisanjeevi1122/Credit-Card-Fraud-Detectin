# train_model.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import kagglehub
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. Download dataset
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
df = pd.read_csv(f"{path}/creditcard.csv")
print("Dataset shape:", df.shape)

# 2. Exploratory Data Analysis (EDA)
fig, axes = plt.subplots(1, 2, figsize=(12,4))
sns.countplot(x='Class', data=df, ax=axes[0])
axes[0].set_title('Class Distribution (0=Genuine, 1=Fraud)')
sns.histplot(df['Amount'], bins=50, kde=True, ax=axes[1])
axes[1].set_title('Transaction Amount Distribution')
plt.tight_layout()
plt.savefig('eda_plots.png')

# 3. Preprocessing
df = df.drop('Time', axis=1)          # 'Time' not needed
X = df.drop('Class', axis=1)
y = df['Class']

# Scale 'Amount' (V1..V28 are already scaled)
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])

# Train / test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. SMOTE to handle imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("After SMOTE:", X_train_res.shape)

# 5. Train models
# Logistic Regression (baseline)
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_res, y_train_res)

# XGBoost (tuned for speed)
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42,
    eval_metric='logloss',
    use_label_encoder=False
)
xgb_model.fit(X_train_res, y_train_res)

# 6. Evaluate both models
models = {
    'Logistic Regression': lr,
    'XGBoost': xgb_model
}
results = {}
best_auc = 0
best_model = None

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    results[name] = {
        'model': model,
        'auc': auc,
        'confusion_matrix': cm
    }
    print(f"\n{name} - ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred))
    if auc > best_auc:
        best_auc = auc
        best_model = model
        best_model_name = name

print(f"\nBest model: {best_model_name} (AUC = {best_auc:.4f})")

# 7. Save best model and scaler
joblib.dump(best_model, 'fraud_model.pkl')
joblib.dump(scaler, 'amount_scaler.pkl')
print("Model and scaler saved.")

# 8. Visualizations
# Feature importance for tree‑based models
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_names = [f'V{i}' for i in range(1,29)] + ['Amount']
    imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    imp_df = imp_df.sort_values('importance', ascending=False).head(15)
    plt.figure(figsize=(10,6))
    sns.barplot(x='importance', y='feature', data=imp_df, palette='viridis')
    plt.title(f'Feature Importances – {best_model_name}')
    plt.tight_layout()
    plt.savefig('feature_importance.png')

# ROC curves comparison
plt.figure(figsize=(8,6))
for name, res in results.items():
    y_proba = res['model'].predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves – Model Comparison')
plt.legend()
plt.savefig('roc_curves.png')

# Save summary CSV
summary = []
for name, res in results.items():
    tn, fp, fn, tp = res['confusion_matrix'].ravel()
    summary.append({
        'Model': name,
        'ROC-AUC': f"{res['auc']:.4f}",
        'Precision (Fraud)': f"{tp/(tp+fp):.3f}",
        'Recall (Fraud)': f"{tp/(tp+fn):.3f}"
    })
pd.DataFrame(summary).to_csv('model_comparison.csv', index=False)
print("All plots and summary saSved.")