import mlflow
from mlflow import MlflowClient

# Connect to the MLflow tracking server.
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create a client to interact with the Model Registry.
client = MlflowClient()

# Specify the registered model and version.
model_name = "quote_conversion"
model_version = "3"

# Assign the champion alias to Version 1.
# This identifies the model selected for deployment.
client.set_registered_model_alias(
    name=model_name,
    alias="champion",
    version=model_version
)

print(f"Champion model: Version {model_version}")
