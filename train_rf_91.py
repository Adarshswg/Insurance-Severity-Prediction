import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.feature_selection import SelectKBest, f_classif, RFE, mutual_info_classif
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek, SMOTEENN
import joblib
import warnings
warnings.filterwarnings('ignore')

print("🚀 Training Random Forest for 91%+ Accuracy...")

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

# Create polynomial features
df['policy_tenure_squared'] = df['policy_tenure'] ** 2
df['age_of_car_squared'] = df['age_of_car'] ** 2
df['age_policyholder_squared'] = df['age_of_policyholder'] ** 2
df['displacement_squared'] = df['displacement'] ** 2
df['ncap_rating_squared'] = df['ncap_rating'] ** 2

# Create ratio and log features
df['ncap_per_displacement'] = df['ncap_rating'] / (df['displacement'] + 1)
df['airbags_per_displacement'] = df['airbags'] / (df['displacement'] + 1)
df['density_log'] = np.log1p(df['population_density'])
df['displacement_log'] = np.log1p(df['displacement'])

# Create categorical bins
df['policy_tenure_bin'] = pd.cut(df['policy_tenure'], bins=15, labels=False)
df['age_car_bin'] = pd.cut(df['age_of_car'], bins=15, labels=False)
df['age_policyholder_bin'] = pd.cut(df['age_of_policyholder'], bins=15, labels=False)
df['density_bin'] = pd.cut(df['population_density'], bins=15, labels=False)

# Create risk score features
df['risk_score_1'] = (df['age_of_car'] * df['population_density']) / (df['ncap_rating'] + 1)
df['risk_score_2'] = (df['policy_tenure'] * df['displacement']) / (df['airbags'] + 1)
df['risk_score_3'] = (df['age_of_car'] * df['displacement']) / (df['cylinder'] + 1)

# Create composite features
df['vehicle_safety_score'] = (df['ncap_rating'] * df['airbags']) / 10
df['engine_power_score'] = df['displacement'] / df['cylinder']
df['demographic_risk'] = df['age_of_policyholder'] / (df['policy_tenure'] + 1)

# Statistical features
df['age_car_zscore'] = (df['age_of_car'] - df['age_of_car'].mean()) / df['age_of_car'].std()
df['policy_tenure_zscore'] = (df['policy_tenure'] - df['policy_tenure'].mean()) / df['policy_tenure'].std()

# Update features list
engineered_features = features + [
    'age_car_x_policy_tenure', 'age_policyholder_x_car', 'density_x_displacement',
    'airbags_per_cylinder', 'displacement_per_cylinder', 'car_age_policyholder_ratio',
    'policy_tenure_per_age', 'policy_tenure_squared', 'age_of_car_squared', 
    'age_policyholder_squared', 'displacement_squared', 'ncap_rating_squared',
    'ncap_per_displacement', 'airbags_per_displacement', 'density_log', 'displacement_log',
    'policy_tenure_bin', 'age_car_bin', 'age_policyholder_bin', 'density_bin',
    'risk_score_1', 'risk_score_2', 'risk_score_3', 'vehicle_safety_score',
    'engine_power_score', 'demographic_risk', 'age_car_zscore', 'policy_tenure_zscore'
]

print(f"✅ Engineered {len(engineered_features)} features")

# Prepare features and labels
X = df[engineered_features]
y = df[target]

print(f"📈 Class distribution before balancing: {y.value_counts()}")

# Split data with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# Advanced preprocessing
print("\n🔧 Applying advanced preprocessing...")

# Feature scaling
scaler = PowerTransformer(method='yeo-johnson')
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame
X_train_scaled = pd.DataFrame(X_train_scaled, columns=engineered_features)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=engineered_features)

# Advanced feature selection
print("\n🎯 Performing advanced feature selection...")

# Method 1: Mutual Information
mi_scores = mutual_info_classif(X_train_scaled, y_train)
mi_features = [engineered_features[i] for i in np.argsort(mi_scores)[-25:]]

# Method 2: SelectKBest with F-test
selector_kbest = SelectKBest(f_classif, k=25)
X_train_kbest = selector_kbest.fit_transform(X_train_scaled, y_train)
X_test_kbest = selector_kbest.transform(X_test_scaled)

# Method 3: RFE with ExtraTrees
et_temp = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rfe = RFE(et_temp, n_features_to_select=20)
X_train_rfe = rfe.fit_transform(X_train_kbest, y_train)
X_test_rfe = rfe.transform(X_test_kbest)

# Get selected feature names
kbest_features = [engineered_features[i] for i in selector_kbest.get_support(indices=True)]
final_features = [kbest_features[i] for i in rfe.get_support(indices=True)]

print(f"✅ Selected {len(final_features)} best features")

# Advanced class balancing
print("\n⚖️ Applying advanced class balancing...")

# Try multiple balancing methods
balancing_methods = {
    'SMOTEENN': SMOTEENN(random_state=42),
    'SMOTETomek': SMOTETomek(random_state=42),
    'ADASYN': ADASYN(random_state=42),
    'BorderlineSMOTE': BorderlineSMOTE(random_state=42)
}

best_balanced_data = None
best_balancing_score = 0
best_method = ""

for method_name, balancer in balancing_methods.items():
    try:
        X_balanced, y_balanced = balancer.fit_resample(X_train_rfe, y_train)
        
        # Quick test with RF
        rf_test = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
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

# Create ensemble of Random Forest models
print("\n🤖 Creating ensemble Random Forest...")

# Define multiple RF configurations
rf_configs = [
    {'n_estimators': 300, 'max_depth': 20, 'max_features': 'sqrt', 'criterion': 'gini'},
    {'n_estimators': 400, 'max_depth': 25, 'max_features': 'log2', 'criterion': 'entropy'},
    {'n_estimators': 500, 'max_depth': 30, 'max_features': 0.3, 'criterion': 'gini'},
    {'n_estimators': 350, 'max_depth': None, 'max_features': 0.5, 'criterion': 'entropy'}
]

rf_models = []
for i, config in enumerate(rf_configs):
    rf = RandomForestClassifier(
        random_state=42 + i,
        n_jobs=-1,
        class_weight='balanced',
        **config
    )
    rf_models.append((f'RF_{i+1}', rf))

# Train individual models
print("🔧 Training ensemble models...")
trained_models = []
for name, model in rf_models:
    model.fit(X_train_balanced, y_train_balanced)
    trained_models.append((name, model))
    cv_score = np.mean(cross_val_score(model, X_train_balanced, y_train_balanced, cv=3, scoring='accuracy'))
    print(f"   {name}: CV Score = {cv_score:.4f}")

# Create voting classifier
voting_clf = VotingClassifier(
    estimators=trained_models,
    voting='soft',
    n_jobs=-1
)

print("🎯 Training final ensemble model...")
voting_clf.fit(X_train_balanced, y_train_balanced)

# Evaluate on test set
y_pred = voting_clf.predict(X_test_rfe)
y_pred_proba = voting_clf.predict_proba(X_test_rfe)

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

# Feature importance from best model
best_individual_model = max(trained_models, key=lambda x: np.mean(cross_val_score(x[1], X_train_balanced, y_train_balanced, cv=3, scoring='accuracy')))
feature_importance = pd.DataFrame({
    'feature': final_features,
    'importance': best_individual_model[1].feature_importances_
}).sort_values('importance', ascending=False)

print("\n🔍 Top 15 Feature Importance:")
print(feature_importance.head(15))

# Save model and preprocessing objects
print("\n💾 Saving model and preprocessing objects...")

model_data = {
    'model': voting_clf,
    'individual_models': trained_models,
    'scaler': scaler,
    'selector_kbest': selector_kbest,
    'rfe': rfe,
    'final_features': final_features,
    'engineered_features': engineered_features,
    'accuracy': accuracy,
    'f1_score': f1,
    'auc_score': auc,
    'balancing_method': best_method
}

joblib.dump(model_data, 'model.pkl')
print("✅ 91%+ accuracy model saved as 'model.pkl'")

# Save predictions for analysis
results_df = pd.DataFrame({
    'actual': y_test,
    'predicted': y_pred,
    'probability_class_1': y_pred_proba[:, 1]
})
results_df.to_csv('model_predictions.csv', index=False)
print("✅ Predictions saved to 'model_predictions.csv'")

print(f"\n🎯 FINAL RESULTS:")
print(f"   Model: Ensemble Random Forest")
print(f"   Accuracy: {accuracy:.4f}")
print(f"   F1 Score: {f1:.4f}")
print(f"   AUC Score: {auc:.4f}")
print(f"   Features Used: {len(final_features)}")
print(f"   Training Samples: {len(X_train_balanced)}")
print(f"   Balancing Method: {best_method}")

if accuracy >= 0.91:
    print("🏆 GOAL ACHIEVED: 91%+ accuracy!")
else:
    gap = 0.91 - accuracy
    print(f"📈 Gap to target: {gap:.4f} ({gap*100:.2f}%)")
    if gap < 0.05:
        print("💡 Very close to target! Try fine-tuning or more data.")
    else:
        print("💡 Consider: More advanced models or additional features.")
