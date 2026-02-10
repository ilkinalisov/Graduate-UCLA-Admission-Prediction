import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
import pickle
import os

# Import the centralized data loading function
from ..utils.helpers import load_and_split_data# --- Load and Split Data ---
# All scripts now call this single function
X_train, X_test, y_train, y_test = load_and_split_data()

# --- Train Individual Models ---
print("Training individual models...")
# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# XGBoost
xgb = XGBRegressor(n_estimators=100, random_state=42)
xgb.fit(X_train, y_train)

# Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb.fit(X_train, y_train)
print("Individual models trained.")

# --- Stacking Ensemble ---
print("Training stacking ensemble model...")
# Use a Linear Regression model as the meta-model
stacking_model = StackingRegressor(
    estimators=[('rf', rf), ('xgb', xgb), ('gb', gb)], 
    final_estimator=LinearRegression()
)

# Train the Stacking model
stacking_model.fit(X_train, y_train)
print("Stacking model trained.")

# --- Permutation Importance for Stacking Model ---
print("\nCalculating Permutation Importance for Stacking Model...")
result_stack = permutation_importance(stacking_model, X_test, y_test, n_repeats=10, random_state=42)
perm_importance_stack = pd.Series(result_stack.importances_mean, index=X_train.columns).sort_values(ascending=False)

# Visualize Permutation Importance for Stacking Model
plt.figure(figsize=(12, 8))
perm_importance_stack.plot(kind='bar', title="Stacking Model - Permutation Feature Importance")
# Corrected: Used relative path to save plot
plt.savefig('src/exploration/stacking_permutation_importance.png') 
plt.close()

# --- Partial Dependence Plots for Stacking Model ---
print("Generating Partial Dependence Plots for Stacking Model...")
features = ['CGPA', 'GRE Score', 'TOEFL Score']
PartialDependenceDisplay.from_estimator(stacking_model, X_train, features=features, grid_resolution=50)
plt.suptitle("Stacking Model - Partial Dependence Plots")
# Corrected: Used relative path to save plot
plt.savefig('src/exploration/stacking_partial_dependence_plots.png')
plt.close()

# --- Save the Models (Pickle) ---
# Corrected: Used relative paths to save models
with open('src/models/stacking_model.pkl', 'wb') as f:
    pickle.dump(stacking_model, f)
print("\nStacking model saved as stacking_model.pkl")

with open('src/models/random_forest_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

with open('src/models/xgboost_model.pkl', 'wb') as f:
    pickle.dump(xgb, f)

with open('src/models/gradient_boosting_model.pkl', 'wb') as f:
    pickle.dump(gb, f)

print("Individual models saved as .pkl files in the /models folder.")