import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import the centralized data loading function
from ..utils.helpers import load_and_split_data
# --- Load and Split Data ---
# All scripts now call this single function
X_train, X_test, y_train, y_test = load_and_split_data()

# --- Load the models from the /models folder ---
# Corrected: Used relative paths to load models
try:
    with open('src/models/random_forest_model.pkl', 'rb') as f:
        rf = pickle.load(f)

    with open('src/models/xgboost_model.pkl', 'rb') as f:
        xgb = pickle.load(f)

    with open('src/models/gradient_boosting_model.pkl', 'rb') as f:
        gb = pickle.load(f)

    with open('src/models/stacking_model.pkl', 'rb') as f:
        stacking_model = pickle.load(f)
except FileNotFoundError:
    print("Error: One or more model files (.pkl) not found. Please run ensemble_model.py first.")
    exit()


# --- Make Predictions ---
y_pred_rf = rf.predict(X_test)
y_pred_xgb = xgb.predict(X_test)
y_pred_gb = gb.predict(X_test)
y_pred_stack = stacking_model.predict(X_test)

# --- Define Evaluation Metrics ---
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2

# Evaluate models
mae_rf, mse_rf, rmse_rf, r2_rf = evaluate(y_test, y_pred_rf)
mae_xgb, mse_xgb, rmse_xgb, r2_xgb = evaluate(y_test, y_pred_xgb)
mae_gb, mse_gb, rmse_gb, r2_gb = evaluate(y_test, y_pred_gb)
mae_stack, mse_stack, rmse_stack, r2_stack = evaluate(y_test, y_pred_stack)

# Print evaluation results
print("\n--- Model Evaluation Results ---")
print("Random Forest Evaluation:")
print(f"  MAE: {mae_rf:.4f}, RMSE: {rmse_rf:.4f}, R²: {r2_rf:.4f}")

print("\nXGBoost Evaluation:")
print(f"  MAE: {mae_xgb:.4f}, RMSE: {rmse_xgb:.4f}, R²: {r2_xgb:.4f}")

print("\nGradient Boosting Evaluation:")
print(f"  MAE: {mae_gb:.4f}, RMSE: {rmse_gb:.4f}, R²: {r2_gb:.4f}")

print("\nStacking Model Evaluation:")
print(f"  MAE: {mae_stack:.4f}, RMSE: {rmse_stack:.4f}, R²: {r2_stack:.4f}")

# --- Save the evaluation results to a CSV file ---
evaluation_results = pd.DataFrame({
    'Model': ['Random Forest', 'XGBoost', 'Gradient Boosting', 'Stacking'],
    'MAE': [mae_rf, mae_xgb, mae_gb, mae_stack],
    'MSE': [mse_rf, mse_xgb, mse_gb, mse_stack],
    'RMSE': [rmse_rf, rmse_xgb, rmse_gb, rmse_stack],
    'R²': [r2_rf, r2_xgb, r2_gb, r2_stack]
})

# Corrected: Used relative path to save results
evaluation_results.to_csv('src/models/model_evaluation_results.csv', index=False)
print("\nModel evaluation results saved as model_evaluation_results.csv.")