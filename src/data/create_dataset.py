import pandas as pd
from sklearn.datasets import fetch_california_housing
import os

def main():
    # Load dataset
    data = fetch_california_housing()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["PRICE"] = data.target

    # Ensure data folder exists
    os.makedirs("data", exist_ok=True)

    # Save CSV
    df.to_csv("data/house_prices.csv", index=False)
    print("Dataset saved successfully to data/house_prices.csv")

if __name__ == "__main__":
    main()
