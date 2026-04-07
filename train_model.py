# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix
# from imblearn.over_sampling import SMOTE
# import joblib

# # Load dataset
# df = pd.read_csv("D:/insurance_app/train.csv")

# # Define features and target
# features = ['policy_tenure', 'age_of_car', 'age_of_policyholder',
#             'population_density', 'airbags', 'displacement',
#             'cylinder', 'ncap_rating']
# target = 'is_claim'

# # Drop missing values
# df = df.dropna(subset=features + [target])

# # Prepare features and labels
# X = df[features]
# y = df[target]

# # Split before SMOTE to avoid data leakage
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Apply SMOTE to training data only
# print("Applying SMOTE...")
# smote = SMOTE(random_state=42)
# X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# print(f" Resampled class distribution:\n{y_train_resampled.value_counts()}")

# # Train Random Forest model
# model = RandomForestClassifier(random_state=42)
# model.fit(X_train_resampled, y_train_resampled)

# # Save the model
# joblib.dump(model, 'D:/insurance_app/model.pkl')
# print(" SMOTE-enhanced model saved as model.pkl")

# # Evaluate
# y_pred = model.predict(X_test)
# print("\n Classification Report:\n")
# print(classification_report(y_test, y_pred))

# print("\n Confusion Matrix:\n")
# print(confusion_matrix(y_test, y_pred))

# # Optional: Predict on first 10 rows of test data
# print("\n Sample Predictions:")
# for i in range(10):
#     print(f"Row {i+1}: Predicted = {y_pred[i]}")

# train_model.py

# train_model.py

# train_model.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib

# Load the actual dataset
print("Loading training data...")
df = pd.read_csv("train.csv")

# Define features and target
features = ['policy_tenure', 'age_of_car', 'age_of_policyholder',
            'population_density', 'airbags', 'displacement',
            'cylinder', 'ncap_rating']
target = 'is_claim'

# Drop missing values
df = df.dropna(subset=features + [target])
print(f"Dataset shape after cleaning: {df.shape}")

# Prepare features and labels
X = df[features]
y = df[target]

print(f"Class distribution before SMOTE: {y.value_counts()}")

# Split before SMOTE to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply SMOTE to training data only for handling class imbalance
print("Applying SMOTE for class imbalance...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"Class distribution after SMOTE: {pd.Series(y_train_resampled).value_counts()}")

# Train Random Forest model
print("Training Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_resampled, y_train_resampled)

# Save the model
joblib.dump(model, 'model.pkl')
print("✅ Random Forest model saved as model.pkl")

# Evaluate on test set
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

print("\n=== MODEL PERFORMANCE ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Sample predictions
print("\nSample Predictions:")
for i in range(min(10, len(X_test))):
    print(f"Sample {i+1}: Actual={y_test.iloc[i]}, Predicted={y_pred[i]}, Confidence={max(y_pred_proba[i]):.3f}")

print(f"\nModel trained successfully with {len(X_train_resampled)} training samples!")
