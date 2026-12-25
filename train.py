import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score

# Load the synthetic insurance quote dataset.
df = pd.read_csv("data/quotes.csv")

# Separate input features from the target variable.
X = df[["premium", "competitor_premium", "tenure"]]
y = df["conversion"]

# Split the dataset into 80% training and 20% testing.
# stratify=y preserves the conversion rate in both datasets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build a pipeline that combines preprocessing and modeling.
# StandardScaler standardizes the numerical features.
# LogisticRegression estimates the probability of conversion.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    # Change the regularization strength to simulate a model update.
    # A smaller C means stronger regularization.
    ("model", LogisticRegression(C=0.1))
])

# Train the entire pipeline.
# The scaler learns the training data's mean and standard deviation.
# The logistic regression learns the model coefficients.
pipeline.fit(X_train, y_train)

# Generate binary predictions (0 or 1).
y_pred = pipeline.predict(X_test)

# Generate conversion probabilities.
# [:, 1] selects the probability of the positive class.
y_prob = pipeline.predict_proba(X_test)[:, 1]

# Evaluate model performance on unseen test data.
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

# Display evaluation metrics.
print(f"Accuracy: {accuracy:.4f}")
print(f"ROC-AUC: {auc:.4f}")

# Connect Python to the local MLflow tracking server.
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create an experiment or use it if it already exists.
# An experiment groups related model training runs.
mlflow.set_experiment("quote_conversion")

# Start a new MLflow run.
# Each run represents an individual training execution.
with mlflow.start_run(run_name="logistic_regression"):

    # Record model configuration and training parameters.
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    # Record the regularization parameter used by the model.
    mlflow.log_param("C", pipeline.named_steps["model"].C)
    
    # Record model performance metrics.
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("roc_auc", auc)

    # Infer the expected model input and output schema.
    # This helps validate inputs during deployment.
    signature = infer_signature(
        X_train,
        pipeline.predict_proba(X_train)
    )

    # Save the entire trained pipeline in MLflow.
    # This includes both StandardScaler and LogisticRegression.
    #
    # Configure MLflow to return probabilities instead
    # of binary class predictions when serving the model.
    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        signature=signature,
        input_example=X_train.head(),
        pyfunc_predict_fn="predict_proba"
    )

    # Display the URI used to retrieve the saved model.
    print("Model URI:", model_info.model_uri)

    # Display the unique identifier of this training run.
    print("Run ID:", mlflow.active_run().info.run_id)