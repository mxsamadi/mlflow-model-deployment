import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def test_model_prediction():

    # Load the insurance quote dataset.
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

    # Generate probabilities for five sample quotes.
    probabilities = pipeline.predict_proba(X.head())[:, 1]

    # Verify that the model returns five predictions.
    assert len(probabilities) == 10

    # Verify that all probabilities are between 0 and 1.
    assert ((probabilities >= 0) & (probabilities <= 1)).all()