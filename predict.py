import requests

# Define the endpoint of our deployed MLflow model.
# Port 5001 is our inference server, not the tracking server.
url = "http://127.0.0.1:5002/invocations"

# Prepare customer information in JSON format.
# dataframe_records is an input format supported by MLflow.
payload = {
    "dataframe_records": [
        {
            "premium": 1200.0,
            "competitor_premium": 1400.0,
            "tenure": 5
        }
    ]
}

# Send an HTTP POST request to the deployed model.
# The inference server handles preprocessing and prediction.
response = requests.post(url, json=payload, timeout=30)

# Raise an exception if the HTTP request fails.
response.raise_for_status()

# Convert the JSON response into a Python dictionary.
result = response.json()

# Display the complete response from the model.
print("API response:", result)

# Extract the probability of class 1 (conversion).
# Index 0 selects the first customer.
# Index 1 selects the positive class probability.
probability = result["predictions"][0][1]

# Display the conversion probability as a percentage.
print(f"Conversion probability: {probability:.2%}")