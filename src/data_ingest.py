import pandas as pd
from pathlib import Path
from sklift.datasets import fetch_hillstrom

RAW_DATA_PATH = "./data/raw/hillstrom.csv"

def load_data():
    file_path = Path(RAW_DATA_PATH)

    if file_path.is_file():
        print("Data already downloaded, loading from local csv...")
        df = pd.read_csv(file_path)
    else:
        print("Fetching Hillstrom dataset via scikit-uplift...")
        # The fetcher handles the download and returns a dataset object
        dataset = fetch_hillstrom(target_col='visit')

        # Reconstruct the dataframe to match our intended structure
        df = dataset.data.copy()
        df['segment'] = dataset.treatment
        df['visit'] = dataset.target

        print(f"Dataset successfully loaded. Shape: {df.shape}")

        df.to_csv(RAW_DATA_PATH, index=False)

    print("\nFirst 5 rows of data:")
    print(df.head(), end="\n\n\n")

    return df

if __name__ == "__main__":
    load_data()

