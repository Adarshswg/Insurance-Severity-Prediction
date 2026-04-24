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
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.under_sampling import RandomUnderSampler, NearMiss
import joblib
import warnings
warnings.filterwarnings('ignore')

print(" Training Random Forest for 91%+ Accuracy...")

# Load dataset
print("\n📊 Loading training data...")
df = pd.read_csv("train.csv")

# Define features and target
features = ['policy_tenure', 'age_of_car', 'age_of_policyholder',
            'population_density', 'airbags', 'displacement',
            'cylinder', 'ncap_rating']
target = 'is_claim'

# Drop missing values
df = df.dropna(subset=features + [target])
print(f"✅ Dataset shape after cleaning: {df.shape}")

# Advanced Feature Engineering
print("\n🔧 Performing advanced feature engineering...")

# Create interaction features
df['age_car_x_policy_tenure'] = df['age_of_car'] * df['policy_tenure']
df['age_policyholder_x_car'] = df['age_of_policyholder'] * df['age_of_car']
df['density_x_displacement'] = df['population_density'] * df['displacement']
df['airbags_per_cylinder'] = df['airbags'] / (df['cylinder'] + 1)
df['displacement_per_cylinder'] = df['displacement'] / df['cylinder']
df['car_age_policyholder_ratio'] = df['age_of_car'] / (df['age_of_policyholder'] + 1)
df['policy_tenure_per_age'] = df['policy_tenure'] / (df['age_of_policyholder'] + 1)

# Create polynomial features for important variables
df['policy_tenure_squared'] = df['policy_tenure'] ** 2
df['age_of_car_squared'] = df['age_of_car'] ** 2
df['age_policyholder_squared'] = df['age_of_policyholder'] ** 2
df['displacement_squared'] = df['displacement'] ** 2

# Create ratio features
df['ncap_per_displacement'] = df['ncap_rating'] / (df['displacement'] + 1)
df['airbags_per_displacement'] = df['airbags'] / (df['displacement'] + 1)

# Create categorical bins
df['policy_tenure_bin'] = pd.cut(df['policy_tenure'], bins=10, labels=False)
df['age_car_bin'] = pd.cut(df['age_of_car'], bins=10, labels=False)
df['age_policyholder_bin'] = pd.cut(df['age_of_policyholder'], bins=10, labels=False)
df['density_bin'] = pd.cut(df['population_density'], bins=10, labels=False)

# Create risk score features
df['risk_score_1'] = (df['age_of_car'] * df['population_density']) / (df['ncap_rating'] + 1)
df['risk_score_2'] = (df['policy_tenure'] * df['displacement']) / (df['airbags'] + 1)

# Update features list
engineered_features = features + [
    'age_car_x_policy_tenure', 'age_policyholder_x_car', 'density_x_displacement',
    'airbags_per_cylinder', 'displacement_per_cylinder', 'car_age_policyholder_ratio',
    'policy_tenure_per_age', 'policy_tenure_squared', 'age_of_car_squared', 
    'age_policyholder_squared', 'displacement_squared', 'ncap_per_displacement',
    'airbags_per_displacement', 'policy_tenure_bin', 'age_car_bin',
    'age_policyholder_bin', 'density_bin', 'risk_score_1', 'risk_score_2'
]

print(f"✅ Engineered {len(engineered_features)} features")

# Prepare features and labels
X = df[engineered_features]
y = df[target]

print(f"📈 Class distribution before balancing: {y.value_counts()}")

# Split data with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Advanced preprocessing
print("\n🔧 Applying advanced preprocessing...")

# Feature scaling
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame
X_train_scaled = pd.DataFrame(X_train_scaled, columns=engineered_features)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=engineered_features)

# Advanced feature selection
print("\n🎯 Performing advanced feature selection...")

# Method 1: SelectKBest with F-test
selector_kbest = SelectKBest(f_classif, k=20)
X_train_kbest = selector_kbest.fit_transform(X_train_scaled, y_train)
X_test_kbest = selector_kbest.transform(X_test_scaled)

# Method 2: Recursive Feature Elimination
rf_temp = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rfe = RFE(rf_temp, n_features_to_select=15)
X_train_rfe = rfe.fit_transform(X_train_kbest, y_train)
X_test_rfe = rfe.transform(X_test_kbest)

# Get selected feature names
kbest_features = [engineered_features[i] for i in selector_kbest.get_support(indices=True)]
final_features = [kbest_features[i] for i in rfe.get_support(indices=True)]

print(f"✅ Selected {len(final_features)} best features")

# Advanced class balancing - try multiple methods
print("\n⚖️ Testing advanced class balancing methods...")

# Create balanced datasets with different methods
balancing_methods = {
    'SMOTE': SMOTE(random_state=42),
    'ADASYN': ADASYN(random_state=42),
    'BorderlineSMOTE': BorderlineSMOTE(random_state=42),
    'SMOTETomek': SMOTETomek(random_state=42),
    'SMOTEENN': SMOTEENN(random_state=42)
}

best_balanced_data = None
best_balancing_score = 0
best_method = ""

for method_name, balancer in balancing_methods.items():
    try:
        X_balanced, y_balanced = balancer.fit_resample(X_train_rfe, y_train)
        
        # Quick test with simple RF
        rf_test = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        cv_scores = cross_val_score(rf_test, X_balanced, y_balanced, cv=3, scoring='accuracy')
        mean_score = np.mean(cv_scores)
        
        print(f"   {method_name}: {mean_score:.4f}")
        
        if mean_score > best_balancing_score:
            best_balancing_score = mean_score
            best_balanced_data = (X_balanced, y_balanced)
            best_method = method_name
            
    except Exception as e:
        print(f"   {method_name}: Failed - {str(e)}")

print(f"✅ Best balancing method: {best_method} ({best_balancing_score:.4f})")

X_train_balanced, y_train_balanced = best_balanced_data
print(f"✅ Final balanced class distribution: {pd.Series(y_train_balanced).value_counts()}")

# Advanced Random Forest with hyperparameter optimization
print("\n🤖 Training optimized Random Forest...")

# Define comprehensive parameter grid
param_grid = {
    'n_estimators': [200, 300, 500],
    'max_depth': [15, 20, 25, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', 0.3, 0.5],
    'bootstrap': [True, False],
    'criterion': ['gini', 'entropy'],
    'class_weight': ['balanced', 'balanced_subsample']
}

# Create base model
rf = RandomForestClassifier(random_state=42, n_jobs=-1)

# Stratified K-Fold for cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Grid search with cross-validation
print("🔧 Performing hyperparameter optimization...")

grid_search = GridSearchCV(
    rf, 
    param_grid, 
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_balanced, y_train_balanced)

# Get best model
best_rf = grid_search.best_estimator_
print(f"✅ Best parameters: {grid_search.best_params_}")
print(f"✅ Best CV score: {grid_search.best_score_:.4f}")

# Train final model with best parameters
print("\n🎯 Training final model...")
best_rf.fit(X_train_balanced, y_train_balanced)

# Evaluate on test set
y_pred = best_rf.predict(X_test_rfe)
y_pred_proba = best_rf.predict_proba(X_test_rfe)

print("\n🎯 FINAL MODEL PERFORMANCE")
print("=" * 50)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
auc = roc_auc_score(y_test, y_pred_proba[:, 1])

print(f"📊 Test Accuracy: {accuracy:.4f}")
print(f"📊 F1 Score: {f1:.4f}")
print(f"📊 AUC Score: {auc:.4f}")

if accuracy >= 0.91:
    print("🎉 SUCCESS! Achieved 91%+ accuracy!")
else:
    print(f"⚠️  Current accuracy: {accuracy:.4f}. Target: 0.91")

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n📋 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': final_features,
    'importance': best_rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🔍 Top 15 Feature Importance:")
print(feature_importance.head(15))

# Save model and preprocessing objects
print("\n💾 Saving model and preprocessing objects...")

model_data = {
    'model': best_rf,
    'scaler': scaler,
    'selector_kbest': selector_kbest,
    'rfe': rfe,
    'final_features': final_features,
    'engineered_features': engineered_features,
    'accuracy': accuracy,
    'f1_score': f1,
    'auc_score': auc
}

joblib.dump(model_data, 'model.pkl')
print("✅ Optimized model saved as 'model.pkl'")

# Save predictions for analysis
results_df = pd.DataFrame({
    'actual': y_test,
    'predicted': y_pred,
    'probability_class_1': y_pred_proba[:, 1]
})
results_df.to_csv('model_predictions.csv', index=False)
print("✅ Predictions saved to 'model_predictions.csv'")

print(f"\n🎯 FINAL RESULTS:")
print(f"   Model: Optimized Random Forest")
print(f"   Accuracy: {accuracy:.4f}")
print(f"   F1 Score: {f1:.4f}")
print(f"   AUC Score: {auc:.4f}")
print(f"   Features Used: {len(final_features)}")
print(f"   Training Samples: {len(X_train_balanced)}")
print(f"   Balancing Method: {best_method}")

if accuracy >= 0.91:
    print(" GOAL ACHIEVED: 91%+ accuracy!")
else:
    gap = 0.91 - accuracy
    print(f" Gap to target: {gap:.4f} ({gap*100:.2f}%)")
    print(" Consider: More data, different models, or ensemble methods")
