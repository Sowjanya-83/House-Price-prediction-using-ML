# train.py
"""
FINAL VERSION — Compatible with ALL scikit-learn versions.
Removes sparse/sparse_output issues completely.
"""

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# --------------------
# Paths
# --------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "house_data_1500_with_mangalore.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "model_pipeline.pkl"

# --------------------
# Load CSV
# --------------------
df = pd.read_csv(DATA_PATH)
print("Dataset loaded:", df.shape)

required = ["bhk", "sqft", "balcony", "location", "no_of_rooms", "floor_type", "price"]
for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df = df.dropna()

# --------------------
# Define features
# --------------------
numeric_features = ["bhk", "sqft", "balcony", "no_of_rooms"]
categorical_features = ["location", "floor_type"]

X = df[numeric_features + categorical_features]
y = df["price"]

# --------------------
# SAFE OneHotEncoder (no sparse or sparse_output)
# --------------------
categorical_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

numeric_pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False))
])

# --------------------
# Create preprocessor
# --------------------
preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])

# --------------------
# Full pipeline
# --------------------
model = Pipeline([
    ('preprocess', preprocessor),
    ('linear', LinearRegression())
])

# --------------------
# Train/test split
# --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------
# Fit model
# --------------------
model.fit(X_train, y_train)

# --------------------
# Evaluate
# --------------------
pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print("\n--- Evaluation ---")
print(f"RMSE: {rmse:,.2f}")
print(f"R²:   {r2:.4f}")

# --------------------
# Save model
# --------------------
joblib.dump(model, MODEL_PATH)
print("\nModel saved to:", MODEL_PATH)

print("\nTRAINING COMPLETE ✔")
