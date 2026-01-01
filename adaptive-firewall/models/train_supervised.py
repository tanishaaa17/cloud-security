import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Constants
MODELS_DIR = Path("../models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = Path("../reports/figures")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

class SupervisedModelTrainer:
    def __init__(self):
        self.client = MongoClient(MONGODB_URI)
        self.db = self.client[DB_NAME]
        self.features_collection = self.db["extracted_features"]
        self.models = {}
        self.preprocessor = None
        self.feature_names = None
        
        # Load preprocessor
        self._load_preprocessor()
    
    def _load_preprocessor(self):
        """Load the preprocessor from disk"""
        preprocessor_path = MODELS_DIR / "preprocessor.joblib"
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)
            logger.info("Preprocessor loaded successfully")
            return True
        else:
            logger.error("Preprocessor not found. Please run feature extraction first.")
            return False
    
    def load_data(self):
        """Load features and labels from MongoDB"""
        logger.info("Loading data from MongoDB...")
        
        # Load features
        cursor = self.features_collection.find({}, {'_id': 0})
        df = pd.DataFrame(list(cursor))
        
        if df.empty:
            raise ValueError("No data found in the features collection. Please run feature extraction first.")
        
        # Separate features and target
        if 'is_attack' not in df.columns:
            raise ValueError("Target column 'is_attack' not found in the data")
        
        X = df.drop('is_attack', axis=1)
        y = df['is_attack']
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        logger.info(f"Data loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        logger.info(f"Class distribution - Train: {dict(y_train.value_counts())}")
        logger.info(f"Class distribution - Test: {dict(y_test.value_counts())}")
        
        return X_train, X_test, y_train, y_test
    
    def train_random_forest(self, X_train, y_train, use_grid_search=True):
        """Train a Random Forest classifier"""
        logger.info("Training Random Forest classifier...")
        
        if use_grid_search:
            # Define parameter grid
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'class_weight': ['balanced', 'balanced_subsample']
            }
            
            # Create base model
            rf = RandomForestClassifier(random_state=42, n_jobs=-1)
            
            # Grid search with cross-validation
            grid_search = GridSearchCV(
                estimator=rf,
                param_grid=param_grid,
                cv=5,
                scoring='f1',
                n_jobs=-1,
                verbose=1
            )
            
            # Fit the grid search
            grid_search.fit(X_train, y_train)
            
            # Get best model
            rf_model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            
        else:
            # Use default parameters
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            rf_model.fit(X_train, y_train)
        
        # Store the model
        self.models['random_forest'] = rf_model
        
        # Save the model
        self._save_model(rf_model, 'random_forest')
        
        return rf_model
    
    def train_logistic_regression(self, X_train, y_train):
        """Train a Logistic Regression classifier"""
        logger.info("Training Logistic Regression classifier...")
        
        # Define parameter grid
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear'],
            'class_weight': ['balanced']
        }
        
        # Create base model
        lr = LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1)
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            estimator=lr,
            param_grid=param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the grid search
        grid_search.fit(X_train, y_train)
        
        # Get best model
        lr_model = grid_search.best_estimator_
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        # Store the model
        self.models['logistic_regression'] = lr_model
        
        # Save the model
        self._save_model(lr_model, 'logistic_regression')
        
        return lr_model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate the model and return metrics"""
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
        }
        
        # Add AUC-ROC if probabilities are available
        if y_pred_proba is not None:
            auc_roc = roc_auc_score(y_test, y_pred_proba)
            metrics['auc_roc'] = auc_roc
        
        # Print classification report
        logger.info(f"\nClassification Report for {model_name}:")
        logger.info(f"{classification_report(y_test, y_pred)}")
        
        # Plot confusion matrix
        self._plot_confusion_matrix(y_test, y_pred, model_name)
        
        # Plot feature importance if available
        if hasattr(model, 'feature_importances_') and self.feature_names:
            self._plot_feature_importance(model, model_name)
        
        return metrics
    
    def _plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Attack'],
                   yticklabels=['Normal', 'Attack'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Save the figure
        filename = REPORTS_DIR / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {filename}")
    
    def _plot_feature_importance(self, model, model_name, top_n=20):
        """Plot and save feature importance"""
        if not hasattr(model, 'feature_importances_'):
            return
            
        # Get feature importances
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.title(f"Feature Importances - {model_name}")
        plt.barh(range(len(indices)), importances[indices][::-1], align='center')
        plt.yticks(range(len(indices)), [self.feature_names[i] for i in indices[::-1]])
        plt.xlabel('Relative Importance')
        
        # Save the figure
        filename = REPORTS_DIR / f"feature_importance_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        logger.info(f"Feature importance plot saved to {filename}")
    
    def _save_model(self, model, model_name):
        """Save the trained model to disk"""
        filename = MODELS_DIR / f"{model_name}_model.joblib"
        joblib.dump(model, filename)
        logger.info(f"Model saved to {filename}")
    
    def train_all_models(self):
        """Train and evaluate all models"""
        # Load data
        X_train, X_test, y_train, y_test = self.load_data()
        
        # Dictionary to store results
        results = {}
        
        # Train and evaluate Random Forest
        rf_model = self.train_random_forest(X_train, y_train, use_grid_search=True)
        rf_metrics = self.evaluate_model(rf_model, X_test, y_test, 'Random Forest')
        results['random_forest'] = rf_metrics
        
        # Train and evaluate Logistic Regression
        lr_model = self.train_logistic_regression(X_train, y_train)
        lr_metrics = self.evaluate_model(lr_model, X_test, y_test, 'Logistic Regression')
        results['logistic_regression'] = lr_metrics
        
        # Save results
        results_df = pd.DataFrame(results).T
        results_file = REPORTS_DIR / "model_results.csv"
        results_df.to_csv(results_file)
        logger.info(f"Model results saved to {results_file}")
        
        return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Train supervised models for anomaly detection")
    parser.add_argument("--model", type=str, default="all",
                       choices=["all", "random_forest", "logistic_regression"],
                       help="Model to train")
    
    args = parser.parse_args()
    
    logger.info("Starting model training...")
    trainer = SupervisedModelTrainer()
    
    try:
        if args.model == "all":
            results = trainer.train_all_models()
        elif args.model == "random_forest":
            X_train, X_test, y_train, y_test = trainer.load_data()
            model = trainer.train_random_forest(X_train, y_train)
            trainer.evaluate_model(model, X_test, y_test, 'Random Forest')
        elif args.model == "logistic_regression":
            X_train, X_test, y_train, y_test = trainer.load_data()
            model = trainer.train_logistic_regression(X_train, y_train)
            trainer.evaluate_model(model, X_test, y_test, 'Logistic Regression')
    
    except Exception as e:
        logger.error(f"Error during model training: {str(e)}")
        raise

if __name__ == "__main__":
    main()
