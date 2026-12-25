import numpy as np
import pandas as pd
from pathlib import Path

# Set a random seed for reproducibility.
# Every time we run this script, we generate the same dataset.
np.random.seed(42)

# Number of insurance quotes to generate.
n = 1000

# Generate quoted insurance premiums between $500 and $2,000.
premium = np.random.uniform(500, 2000, n)

# Generate competitor premiums within the same price range.
competitor_premium = np.random.uniform(500, 2000, n)

# Generate customer tenure between 0 and 14 years.
tenure = np.random.randint(0, 15, n)

# Calculate the log-odds of quote conversion.
# The coefficients are manually selected to simulate
# realistic customer purchasing behavior.
#
# -0.5: Baseline intercept.
# -0.003: Higher premiums relative to competitors
#         decrease the likelihood of conversion.
#  0.1: Longer customer tenure increases
#       the likelihood of conversion.

logit = (
    -0.5
    - 0.003 * (premium - competitor_premium)
    + 0.1 * tenure
)

# Apply the sigmoid function to convert log-odds
# into probabilities between 0 and 1.
probability = 1 / (1 + np.exp(-logit))

# Generate binary conversion outcomes using the probabilities.
# 1 = Customer purchased the insurance policy.
# 0 = Customer did not purchase the insurance policy.
#
# For example, a customer with a probability of 0.8
# has an 80% chance of receiving a conversion value of 1.
conversion = np.random.binomial(1, probability)

# Combine the generated features and target variable
# into a Pandas DataFrame.
df = pd.DataFrame({
    "premium": premium.round(2),
    "competitor_premium": competitor_premium.round(2),
    "tenure": tenure,
    "conversion": conversion
})

# Create a data directory if it does not already exist.
# exist_ok=True prevents an error if the folder exists.
Path("data").mkdir(exist_ok=True)

# Save the generated dataset as a CSV file.
# index=False prevents Pandas from saving the row index.
df.to_csv("data/quotes.csv", index=False)

# Display the first five rows to verify the generated data.
print(df.head())

# Calculate the overall conversion rate.
# Since conversion contains only 0s and 1s,
# its mean represents the proportion of converted quotes.
print("Conversion rate:", df["conversion"].mean())