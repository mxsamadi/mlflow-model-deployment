import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Load the dataset.
df = pd.read_csv("data/quotes.csv")

# Separate features and target.
X = df[["premium", "competitor_premium", "tenure"]]
y = df["conversion"]

# Create the model pipeline.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(C=0.1))
])

# Train the model.
pipeline.fit(X, y)

# Create a directory for the model artifact.
Path("artifacts").mkdir(exist_ok=True)

# Save the trained pipeline.
joblib.dump(pipeline, "artifacts/model.joblib")

print("Model successfully packaged.")