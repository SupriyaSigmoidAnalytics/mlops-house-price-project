import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib
import os
import json


# -----------------------------
# 1. Load CSV dataset
# -----------------------------
def load_data(path):
    """
    Reads the CSV dataset from the given path.

    path: string → location of house_prices.csv
    returns: X (features), y (target)
    """
    df = pd.read_csv(path)
    X = df.drop("PRICE", axis=1)   # all columns except PRICE
    y = df["PRICE"]                # target column
    return X, y


# -----------------------------
# 2. Train Model
# -----------------------------
def train_model(X_train, y_train):
    """
    Trains a Linear Regression model.
    returns: trained model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


# -----------------------------
# 3. Save Model
# -----------------------------
def save_model(model, path):
    """
    Saves trained model to disk using joblib.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved to: {path}")


# -----------------------------
# 4. Main Pipeline
# -----------------------------
def main():

    DATA_PATH = "data/house_prices.csv"     
    MODEL_PATH = "models/model.pkl"

    # Load data
    print("📥 Loading dataset...")
    X, y = load_data(DATA_PATH)

    # Split
    print("✂️  Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    print("🏋️ Training model...")
    model = train_model(X_train, y_train)

    # Evaluate
    print("📊 Evaluating model...")
    preds = model.predict(X_test)

    # Compute MAE
    mae = mean_absolute_error(y_test, preds)
    print(f"Model MAE: {mae:.4f}")

    # ------------------------------------
    # SAVE METRICS
    # ------------------------------------
    metrics = {"mae": float(mae)}

    with open("metrics.json", "w") as f:
        json.dump(metrics, f)

    print("📄 Metrics saved to metrics.json")

    # Save model
    print("💾 Saving model...")
    save_model(model, MODEL_PATH)


if __name__ == "__main__":
    main()
