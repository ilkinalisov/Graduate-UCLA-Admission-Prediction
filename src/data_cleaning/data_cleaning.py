import pandas as pd

# Load dataset: Reference the file relative to the project root
data = pd.read_csv('data/Admission_Predict.csv')
# ... processing code ...

# Save cleaned data: Reference the file relative to the project root
data.to_csv('data/processed_data.csv', index=False)
print("Data cleaned and saved successfully.")