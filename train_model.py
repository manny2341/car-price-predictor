"""
Project 2: Car Price Predictor
Trains a Random Forest Regressor on car sales data and saves the model.
Run this file ONCE before starting the web app.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from joblib import dump

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading car sales data...")
url = "https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/car-sales-extended-missing-data.csv"
df = pd.read_csv(url)
print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Missing values:\n{df.isna().sum()}")

# ── 2. Drop rows where Price (target) is missing ──────────────────────────────
df.dropna(subset=["Price"], inplace=True)
print(f"\nAfter dropping missing Price rows: {len(df)} rows remaining")

# ── 3. Split into X and y ─────────────────────────────────────────────────────
X = df.drop("Price", axis=1)
y = df["Price"]

# ── 4. Train / test split ─────────────────────────────────────────────────────
np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ── 5. Build a Pipeline (fill missing values + encode + model) ────────────────
categorical_features = ["Make", "Colour"]
door_feature = ["Doors"]
numerical_feature = ["Odometer (KM)"]

# Fill missing text with "missing", doors with 4, odometer with mean
preprocessor = ColumnTransformer(transformers=[
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features),

    ("door", Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=4)),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), door_feature),

    ("num", SimpleImputer(strategy="mean"), numerical_feature),
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

# ── 6. Train ──────────────────────────────────────────────────────────────────
print("\nTraining model...")
model.fit(X_train, y_train)

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
y_preds = model.predict(X_test)
mae = mean_absolute_error(y_test, y_preds)
r2 = r2_score(y_test, y_preds)
print(f"Mean Absolute Error : ${mae:,.0f}")
print(f"R² Score            : {r2:.4f}")

# ── 8. Save ───────────────────────────────────────────────────────────────────
dump(model, "model.joblib")
print("\nModel saved as model.joblib")
print("Done! You can now run app.py")
