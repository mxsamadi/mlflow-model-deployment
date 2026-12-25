import mlflow

# Connect to the MLflow tracking server.
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Reference the newly trained model artifact.
model_uri = "models:/m-a2da1be0e98c4b6a87cf22509bc0c92d"

# Keep the same registered model name.
model_name = "quote_conversion"

# Register the new model as another version.
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

print("Model name:", registered_model.name)
print("Model version:", registered_model.version)
print("Model status:", registered_model.status)