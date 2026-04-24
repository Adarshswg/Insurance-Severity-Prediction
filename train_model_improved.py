import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

print("🚀 Starting Advanced Model Training for 91%+ Accuracy...")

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

# Create polynomial features for important variables
df['policy_tenure_squared'] = df['policy_tenure'] ** 2
df['age_of_car_squared'] = df['age_of_car'] ** 2
df['age_policyholder_squared'] = df['age_of_policyholder'] ** 2

# Binning for non-linear relationships
df['policy_tenure_bin'] = pd.cut(df['policy_tenure'], bins=5, labels=False)
df['age_car_bin'] = pd.cut(df['age_of_car'], bins=5, labels=False)
df['age_policyholder_bin'] = pd.cut(df['age_of_policyholder'], bins=5, labels=False)

# Update features list
engineered_features = features + [
    'age_car_x_policy_tenure', 'age_policyholder_x_car', 'density_x_displacement',
    'airbags_per_cylinder', 'displacement_per_cylinder', 'car_age_policyholder_ratio',
    'policy_tenure_squared', 'age_of_car_squared', 'age_policyholder_squared',
    'policy_tenure_bin', 'age_car_bin', 'age_policyholder_bin'
]

print(f"✅ Engineered {len(engineered_features)} features")

# Prepare features and labels
X = df[engineered_features]
y = df[target]

print(f"📈 Class distribution before balancing: {y.value_counts()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Advanced preprocessing
print("\n🔧 Applying advanced preprocessing...")

# Feature scaling
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for feature selection
X_train_scaled = pd.DataFrame(X_train_scaled, columns=engineered_features)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=engineered_features)

# Feature selection
selector = SelectKBest(f_classif, k=15)
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

# Get selected feature names
selected_features = [engineered_features[i] for i in selector.get_support(indices=True)]
print(f"✅ Selected {len(selected_features)} best features")

# Advanced class balancing - try multiple methods
print("\n⚖️ Applying advanced class balancing...")

# Method 1: SMOTETomek (combination of over and under sampling)
smote_tomek = SMOTETomek(random_state=42)
X_train_balanced, y_train_balanced = smote_tomek.fit_resample(X_train_selected, y_train)

print(f"✅ Balanced class distribution: {pd.Series(y_train_balanced).value_counts()}")

# Define models to test
models = {
    'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(random_state=42, n_jobs=-1),
    'LightGBM': lgb.LGBMClassifier(random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

print("\n🤖 Testing multiple models...")

best_model = None
best_score = 0
best_name = ""

for name, model in models.items():
    print(f"\n📊 Training {name}...")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_balanced, y_train_balanced, cv=5, scoring='accuracy')
    mean_score = np.mean(cv_scores)
    
    print(f"   CV Accuracy: {mean_score:.4f} (+/- {np.std(cv_scores):.4f})")
    
    if mean_score > best_score:
        best_score = mean_score
        best_model = model
        best_name = name

print(f"\n🏆 Best model: {best_name} with CV accuracy: {best_score:.4f}")

# Hyperparameter optimization for best model
print(f"\n🔧 Optimizing hyperparameters for {best_name}...")

if best_name == 'Random Forest':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }
elif best_name == 'XGBoost':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0]
    }
elif best_name == 'LightGBM':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.1, 0.2],
        'num_leaves': [31, 50, 100]
    }
else:  # Gradient Boosting
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.1, 0.2]
    }

grid_search = GridSearchCV(
    best_model, 
    param_grid, 
    cv=3, 
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_balanced, y_train_balanced)

final_model = grid_search.best_estimator_
print(f"✅ Best parameters: {grid_search.best_params_}")

# Train final model
final_model.fit(X_train_balanced, y_train_balanced)

# Evaluate on test set
y_pred = final_model.predict(X_test_selected)
y_pred_proba = final_model.predict_proba(X_test_selected)

print("\n🎯 FINAL MODEL PERFORMANCE")
print("=" * 50)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"📊 Test Accuracy: {accuracy:.4f}")
print(f"📊 F1 Score: {f1:.4f}")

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
if hasattr(final_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': selected_features,
        'importance': final_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n🔍 Top 10 Feature Importance:")
    print(feature_importance.head(10))

# Save model and preprocessing objects
print("\n💾 Saving model and preprocessing objects...")

model_data = {
    'model': final_model,
    'scaler': scaler,
    'selector': selector,
    'selected_features': selected_features,
    'engineered_features': engineered_features
}

joblib.dump(model_data, 'model_improved.pkl')
print("✅ Improved model saved as 'model_improved.pkl'")

# Save predictions for analysis
results_df = pd.DataFrame({
    'actual': y_test,
    'predicted': y_pred,
    'probability_class_1': y_pred_proba[:, 1]
})
results_df.to_csv('model_predictions.csv', index=False)
print("✅ Predictions saved to 'model_predictions.csv'")

print(f"\n🎯 FINAL RESULTS:")
print(f"   Model: {best_name}")
print(f"   Accuracy: {accuracy:.4f}")
print(f"   F1 Score: {f1:.4f}")
print(f"   Features Used: {len(selected_features)}")
print(f"   Training Samples: {len(X_train_balanced)}")

if accuracy >= 0.91:
    print("🏆 GOAL ACHIEVED: 91%+ accuracy!")
else:
    print(f"📈 Current accuracy: {accuracy:.1%}. Need: 91%")
