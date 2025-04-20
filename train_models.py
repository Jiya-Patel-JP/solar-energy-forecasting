import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap
import matplotlib.pyplot as plt
import joblib

# Load features
df = pd.read_csv('features.csv', parse_dates=['DATE_TIME'])
df = df.sort_values('DATE_TIME').reset_index(drop=True)

feature_cols = [c for c in df.columns
                if c not in ['DATE_TIME', 'DC_POWER', 'PLANT_ID', 'SOURCE_KEY']]
X = df[feature_cols]
y = df['DC_POWER']

# Chronological train/test split (no shuffle — prevents leakage)
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")

# Define 5 models
models = {
    'LinearRegression': LinearRegression(),
    'Ridge':            Ridge(alpha=1.0),
    'RandomForest':     RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost':          XGBRegressor(n_estimators=200, learning_rate=0.05,
                                     max_depth=6, random_state=42,
                                     verbosity=0),
    'LightGBM':         LGBMRegressor(n_estimators=200, learning_rate=0.05,
                                      max_depth=6, random_state=42,
                                      verbose=-1),
}

# Train and evaluate all models
results = {}
print("\n── Model Results ─────────────────────────────────────")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2  = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    results[name] = {'model': model, 'r2': r2, 'mae': mae}
    print(f"{name:20s} | R² = {r2:.4f} | MAE = {mae:.2f}")

# Save best model
best_name = max(results, key=lambda k: results[k]['r2'])
best_model = results[best_name]['model']
print(f"\nBest model: {best_name} (R² = {results[best_name]['r2']:.4f})")
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(feature_cols, 'feature_cols.pkl')

# SHAP analysis on best model
print("\nRunning SHAP analysis...")
explainer = shap.Explainer(best_model, X_train)
shap_values = explainer(X_test, check_additivity=False)

# Summary plot — saved as image
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved shap_summary.png")

# Prediction vs actual plot
preds_best = best_model.predict(X_test)
plt.figure(figsize=(12, 4))
plt.plot(y_test.values[:200], label='Actual', alpha=0.8)
plt.plot(preds_best[:200], label='Predicted', alpha=0.8)
plt.title(f'Actual vs Predicted — {best_name} (first 200 test samples)')
plt.xlabel('Sample'); plt.ylabel('DC Power (kW)')
plt.legend(); plt.tight_layout()
plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved predictions.png")
print("\nDone!")