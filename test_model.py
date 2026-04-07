import pandas as pd
import joblib

# Define the same features used in training
features = [
    'policy_tenure', 'age_of_car', 'age_of_policyholder',
    'population_density', 'airbags', 'displacement',
    'cylinder', 'ncap_rating'
]

# Load the model
model = joblib.load("D:/insurance_app/model.pkl")

# Load the same train.csv or a different test.csv
df = pd.read_csv("D:/insurance_app/test.csv")

# Drop rows with missing values in required columns
df = df.dropna(subset=features)

# Prepare input data
X_test = df[features]

# Run predictions
predictions = model.predict(X_test)

# Show results
print(" Predictions for test data:")
for i, pred in enumerate(predictions[:10], start=1):  # show only first 10
    print(f"Row {i}: Predicted Claim = {pred}")
