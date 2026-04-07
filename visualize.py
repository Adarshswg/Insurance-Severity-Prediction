import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, classification_report
from sklearn.calibration import calibration_curve  # This is the correct import
import joblib

# Load necessary data and model
def load_data_and_model():
    try:
        # Load dataset
        df = pd.read_csv("train.csv")

        
        # Define features and target
        features = ['policy_tenure', 'age_of_car', 'age_of_policyholder',
                    'population_density', 'airbags', 'displacement',
                    'cylinder', 'ncap_rating']
        target = 'is_claim'
        
        # Drop missing values
        df = df.dropna(subset=features + [target])
        
        # Load trained model
        model = joblib.load('model.pkl')

        
        # Prepare features and labels
        X = df[features]
        y = df[target]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        return df, model, X_train, X_test, y_train, y_test, features, target
    except Exception as e:
        print(f"Error loading data or model: {e}")
        raise

# 1. Model Performance Visualization
def plot_model_performance(model, X_test, y_test, features):
    try:
        plt.figure(figsize=(18, 12))
        
        # Get predictions and probabilities
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Confusion Matrix
        plt.subplot(2, 3, 1)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Claim', 'Claim'], 
                    yticklabels=['No Claim', 'Claim'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # ROC Curve
        plt.subplot(2, 3, 2)
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        
        # Precision-Recall Curve
        plt.subplot(2, 3, 3)
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        
        # Feature Importance
        plt.subplot(2, 3, 4)
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.title('Feature Importances')
        plt.barh(range(len(indices)), importances[indices], color='b', align='center')
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.xlabel('Relative Importance')
        
        plt.tight_layout()
        plt.savefig('model_performance.png')  # saves in the same folder as script

        plt.close()
        print("Model performance plots saved successfully")
    except Exception as e:
        print(f"Error in model performance visualization: {e}")

# 2. Feature Analysis Visualizations
def plot_feature_analysis(df, features, target):
    try:
        plt.figure(figsize=(18, 12))
        
        # Correlation Heatmap
        plt.subplot(2, 2, 1)
        corr = df[features + [target]].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Heatmap')
        
        # Claim Distribution by Age of Car
        plt.subplot(2, 2, 2)
        sns.boxplot(x=target, y='age_of_car', data=df)
        plt.title('Claim Distribution by Age of Car')
        plt.xlabel('Claim (1) or No Claim (0)')
        plt.ylabel('Age of Car (years)')
        
        # Claim Distribution by Policy Tenure
        plt.subplot(2, 2, 3)
        sns.histplot(data=df, x='policy_tenure', hue=target, 
                     multiple='stack', bins=20, palette=['orange', 'blue'])
        plt.title('Claim Distribution by Policy Tenure')
        plt.xlabel('Policy Tenure (years)')
        
        # Claim Rate by NCAP Rating
        plt.subplot(2, 2, 4)
        claim_rate = df.groupby('ncap_rating')[target].mean().reset_index()
        sns.barplot(x='ncap_rating', y=target, data=claim_rate)
        plt.title('Claim Rate by NCAP Safety Rating')
        plt.xlabel('NCAP Rating')
        plt.ylabel('Claim Rate')
        
        plt.tight_layout()
        plt.savefig('D:/insurance_app/feature_analysis.png')
        plt.close()
        print("Feature analysis plots saved successfully")
    except Exception as e:
        print(f"Error in feature analysis visualization: {e}")

# 3. Prediction Analysis
def plot_prediction_analysis(y_test, y_pred_proba):
    try:
        plt.figure(figsize=(15, 6))
        
        # Probability Distribution
        plt.subplot(1, 2, 1)
        sns.histplot(y_pred_proba[:, 1], bins=30, kde=True)
        plt.title('Predicted Probability Distribution')
        plt.xlabel('Probability of Claim')
        
        # Calibration Plot
        plt.subplot(1, 2, 2)
        prob_true, prob_pred = calibration_curve(y_test, y_pred_proba[:, 1], n_bins=10)
        plt.plot(prob_pred, prob_true, marker='o', label='Model')
        plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly calibrated')
        plt.title('Calibration Plot')
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('D:/insurance_app/prediction_analysis.png')
        plt.close()
        print("Prediction analysis plots saved successfully")
    except Exception as e:
        print(f"Error in prediction analysis visualization: {e}")

# Main function
def main():
    try:
        print("Starting visualization process...")
        
        # Load data and model
        df, model, X_train, X_test, y_train, y_test, features, target = load_data_and_model()
        
        # Generate predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Create visualizations
        plot_model_performance(model, X_test, y_test, features)
        plot_feature_analysis(df, features, target)
        plot_prediction_analysis(y_test, y_pred_proba)
        
        print("All visualizations completed successfully!")
    except Exception as e:
        print(f"Error in main visualization process: {e}")

if __name__ == "__main__":
    main()