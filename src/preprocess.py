import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = "./data/processed/hillstrom.npz"

def process(df):
    """
    Format the date to include only numerical features and
    corresponding labels for model training.
    
    Only 'recency', 'history', 'mens', 'womens', 'zip_code', 'newbie', 'channel'
    are chosen as features, whereby categorical columns are converted to binary
    labels with multiple columns.

    In addition we only keep data points corresponding to the segment 'Womans E-Mail'

    Args:
        df: pandas data frame of hillstorm dataset, contains following columns
        recency,history_segment,history,mens,womens,zip_code,newbie channel,segment,visit

    Returns:
        X: matrix of features of each data point
        y: a np array of the labels (visit)
        t: a np array representing the treatment received (0: E-Main, 1: No E-Mail)
    """

    file_path = Path(DATA_PATH)

    if file_path.is_file():
        print("Preprocessed data already saved, loading from directory...")
        data = np.load(DATA_PATH)
        return data['X'], data['y'], data['t']

    #  Drop the Mens E-Mail cohort to isolate the Causal Effect of the Womens E-Mail
    df_clean = df[df['segment'] != 'Mens E-Mail'].copy()

    # Define the Treatment mapping: 1 if they got the email, 0 if control
    df_clean['treatment'] = df_clean['segment'].apply(lambda x: 1 if x == 'Womens E-Mail' else 0)

    # Target Variable (y) and Treatment Vector (t)
    y = df_clean['visit'].values
    t = df_clean['treatment'].values

    # Feature Encoding (X)
    X_raw = df_clean[['recency', 'history', 'mens', 'womens', 'zip_code', 'newbie', 'channel']]
    X = pd.get_dummies(X_raw, drop_first=True).astype(float)

    print(X.head())

    X = X.values

    print(f"\nPreprocessed features shape: {X.shape}")
    print(f"Treatment group size: {sum(t == 1)} | Control group size: {sum(t == 0)}", end="\n\n\n")

    np.savez(DATA_PATH, X=X, y=y, t=t)
    return X, y, t