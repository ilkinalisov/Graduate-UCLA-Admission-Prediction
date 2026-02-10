import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import pickle

# Import the centralized data loading function
from ..utils.helpers import load_and_split_data

# --- Load and Split Data ---
# All scripts now call this single function
X_train, X_test, y_train, y_test = load_and_split_data()

# --- Initialize and train the RandomForest model ---
print("Training Random Forest model...")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print("Random Forest model trained.")

# --- Permutation Importance ---
print("\nCalculating Permutation Importance...")
result = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)

# Get permutation importance for each feature
perm_importance = pd.Series(result.importances_mean, index=X_train.columns).sort_values(ascending=False)
print("\nPermutation Importance:\n", perm_importance)

# Visualize Permutation Importance
plt.figure(figsize=(12, 8))
perm_importance.plot(kind='bar', title="Random Forest - Permutation Feature Importance")
# Corrected: Used relative path to save plot
plt.savefig('src/exploration/permutation_importance.png') 
plt.close()

# --- Partial Dependence Plots (PDPs) ---
print("Generating Partial Dependence Plots...")
# Plot PDPs for selected features using PartialDependenceDisplay
features = ['CGPA', 'GRE Score', 'TOEFL Score']
PartialDependenceDisplay.from_estimator(rf, X_train, features=features, grid_resolution=50)

# Add title and save the PDP plot
plt.suptitle("Random Forest - Partial Dependence Plots (PDPs)")
# Corrected: Used relative path to save plot
plt.savefig('src/exploration/partial_dependence_plots.png')
plt.close()

# --- Save the Trained Model (Pickle) ---
# Corrected: Used relative path to save model
with open('src/models/random_forest_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

print("\nRandom Forest model saved as random_forest_model.pkl")