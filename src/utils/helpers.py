import pandas as pd

from sklearn.model_selection import train_test_split
def load_and_split_data(data_path='data/processed_data.csv', test_size=0.2, random_state=42):    
    """
    Loads processed data and splits it into training and testing sets.
    
    Args:
        data_path (str): Relative path to the processed data CSV file.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Seed used by the random number generator.
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Use the relative path provided
    data = pd.read_csv(data_path)
    data.columns = data.columns.str.strip()
    
    X = data.drop('Chance of Admit', axis=1)
    y = data['Chance of Admit']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    return X_train, X_test, y_train, y_test