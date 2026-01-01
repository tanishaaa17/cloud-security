import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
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

class UnsupervisedModelTrainer:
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
    
    def load_data(self, use_ground_truth=True):
        """Load features and optionally ground truth labels from MongoDB"""
        logger.info("Loading data from MongoDB...")
        
        # Load features
        cursor = self.features_collection.find({}, {'_id': 0})
        df = pd.DataFrame(list(cursor))
        
        if df.empty:
            raise ValueError("No data found in the features collection. Please run feature extraction first.")
        
        # Separate features and target (if available)
        if use_ground_truth and 'is_attack' in df.columns:
            X = df.drop('is_attack', axis=1)
            y = df['is_attack']
            logger.info(f"Using ground truth labels. Anomaly rate: {y.mean():.2%}")
        else:
            X = df
            y = None
            logger.info("No ground truth labels available. Using unsupervised approach only.")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data (only if ground truth is available)
        if y is not None:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y if y is not None else None
            )
            logger.info(f"Data split. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
            if y is not None:
                logger.info(f"Class distribution - Train: {dict(y_train.value_counts())}")
                logger.info(f"Class distribution - Test: {dict(y_test.value_counts())}")
            return X_train, X_test, y_train, y_test
        else:
            logger.info(f"Using all data for training: {X.shape}")
            return X, None, None, None
    
    def train_isolation_forest(self, X_train, contamination=0.05):
        """Train an Isolation Forest model"""
        logger.info("Training Isolation Forest model...")
        
        # Define parameter grid for grid search
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_samples': ['auto', 0.5, 0.8],
            'contamination': [contamination, contamination*2, contamination/2],
            'random_state': [42]
        }
        
        # Create base model
        iforest = IsolationForest()
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            estimator=iforest,
            param_grid=param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the grid search
        grid_search.fit(X_train)
        
        # Get best model
        iforest_model = grid_search.best_estimator_
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        # Store the model
        self.models['isolation_forest'] = iforest_model
        
        # Save the model
        self._save_model(iforest_model, 'isolation_forest')
        
        return iforest_model
    
    def train_one_class_svm(self, X_train, nu=0.01):
        """Train a One-Class SVM model"""
        logger.info("Training One-Class SVM model...")
        
        # Define parameter grid for grid search
        param_grid = {
            'kernel': ['rbf', 'poly', 'sigmoid'],
            'gamma': ['scale', 'auto'],
            'nu': [nu, nu*2, nu/2],
            'cache_size': [200]
        }
        
        # Create base model
        ocsvm = OneClassSVM()
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            estimator=ocsvm,
            param_grid=param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the grid search
        grid_search.fit(X_train)
        
        # Get best model
        ocsvm_model = grid_search.best_estimator_
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        # Store the model
        self.models['one_class_svm'] = ocsvm_model
        
        # Save the model
        self._save_model(ocsvm_model, 'one_class_svm')
        
        return ocsvm_model
    
    def evaluate_unsupervised_model(self, model, X_test, y_test, model_name):
        """Evaluate the unsupervised model and return metrics"""
        if y_test is None:
            logger.warning("No ground truth labels available for evaluation.")
            return {}
            
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        if hasattr(model, 'decision_function'):
            y_scores = model.decision_function(X_test)
        elif hasattr(model, 'score_samples'):
            y_scores = -model.score_samples(X_test)  # Lower scores are more anomalous
        else:
            y_scores = model.predict(X_test)
        
        # For Isolation Forest and One-Class SVM, we need to convert to binary predictions
        if hasattr(model, 'predict'):
            y_pred = model.predict(X_test)
            # Convert from (-1, 1) to (0, 1) where 1 is normal and -1 is anomaly
            y_pred_binary = (y_pred == 1).astype(int)
            
            # For evaluation, we need to invert the labels if necessary
            # Since we want 1 to represent anomaly and 0 to represent normal
            y_pred_binary = 1 - y_pred_binary
        else:
            # If no predict method, use threshold on scores
            threshold = np.percentile(y_scores, 95)  # Assume top 5% are anomalies
            y_pred_binary = (y_scores > threshold).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred_binary)
        precision = precision_score(y_test, y_pred_binary, zero_division=0)
        recall = recall_score(y_test, y_pred_binary, zero_division=0)
        f1 = f1_score(y_test, y_pred_binary, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
        }
        
        # Calculate AUC-ROC if scores are available
        if y_scores is not None and len(np.unique(y_test)) > 1:
            try:
                auc_roc = roc_auc_score(y_test, y_scores)
                metrics['auc_roc'] = auc_roc
                
                # Plot ROC curve
                self._plot_roc_curve(y_test, y_scores, model_name)
                
                # Calculate and plot precision-recall curve
                precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_scores)
                avg_precision = average_precision_score(y_test, y_scores)
                metrics['average_precision'] = avg_precision
                
                self._plot_precision_recall_curve(
                    precision_curve, recall_curve, avg_precision, model_name
                )
            except Exception as e:
                logger.warning(f"Could not calculate ROC/AUC: {str(e)}")
        
        # Print classification report
        logger.info(f"\nClassification Report for {model_name}:")
        logger.info(f"{classification_report(y_test, y_pred_binary, zero_division=0)}")
        
        # Plot confusion matrix
        self._plot_confusion_matrix(y_test, y_pred_binary, model_name)
        
        return metrics
    
    def _plot_roc_curve(self, y_true, y_scores, model_name):
        """Plot and save ROC curve"""
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        
        # Save the figure
        filename = REPORTS_DIR / f"roc_curve_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        logger.info(f"ROC curve saved to {filename}")
    
    def _plot_precision_recall_curve(self, precision, recall, average_precision, model_name):
        """Plot and save precision-recall curve"""
        plt.figure(figsize=(8, 6))
        plt.step(recall, precision, where='post')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.ylim([0.0, 1.05])
        plt.xlim([0.0, 1.0])
        plt.title(f'Precision-Recall Curve - {model_name}\nAP={average_precision:0.2f}')
        
        # Save the figure
        filename = REPORTS_DIR / f"pr_curve_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        logger.info(f"Precision-Recall curve saved to {filename}")
    
    def _plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Save the figure
        filename = REPORTS_DIR / f"confusion_matrix_unsupervised_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {filename}")
    
    def _save_model(self, model, model_name):
        """Save the trained model to disk"""
        filename = MODELS_DIR / f"{model_name}_model.joblib"
        joblib.dump(model, filename)
        logger.info(f"Model saved to {filename}")
    
    def train_all_models(self, contamination=0.05):
        """Train and evaluate all unsupervised models"""
        # Load data
        X_train, X_test, y_train, y_test = self.load_data(use_ground_truth=True)
        
        # Dictionary to store results
        results = {}
        
        # Train and evaluate Isolation Forest
        iforest_model = self.train_isolation_forest(X_train, contamination=contamination)
        if y_test is not None:
            iforest_metrics = self.evaluate_unsupervised_model(
                iforest_model, X_test, y_test, 'Isolation Forest'
            )
            results['isolation_forest'] = iforest_metrics
        
        # Train and evaluate One-Class SVM
        ocsvm_model = self.train_one_class_svm(X_train, nu=contamination)
        if y_test is not None:
            ocsvm_metrics = self.evaluate_unsupervised_model(
                ocsvm_model, X_test, y_test, 'One-Class SVM'
            )
            results['one_class_svm'] = ocsvm_metrics
        
        # Save results if we have ground truth
        if results:
            results_df = pd.DataFrame(results).T
            results_file = REPORTS_DIR / "unsupervised_model_results.csv"
            results_df.to_csv(results_file)
            logger.info(f"Model results saved to {results_file}")
        
        return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Train unsupervised models for anomaly detection")
    parser.add_argument("--model", type=str, default="all",
                       choices=["all", "isolation_forest", "one_class_svm"],
                       help="Model to train")
    parser.add_argument("--contamination", type=float, default=0.05,
                       help="Expected proportion of anomalies in the data")
    
    args = parser.parse_args()
    
    logger.info("Starting unsupervised model training...")
    trainer = UnsupervisedModelTrainer()
    
    try:
        if args.model == "all":
            results = trainer.train_all_models(contamination=args.contamination)
        elif args.model == "isolation_forest":
            X_train, X_test, y_train, y_test = trainer.load_data()
            model = trainer.train_isolation_forest(X_train, contamination=args.contamination)
            if y_test is not None:
                trainer.evaluate_unsupervised_model(model, X_test, y_test, 'Isolation Forest')
        elif args.model == "one_class_svm":
            X_train, X_test, y_train, y_test = trainer.load_data()
            model = trainer.train_one_class_svm(X_train, nu=args.contamination)
            if y_test is not None:
                trainer.evaluate_unsupervised_model(model, X_test, y_test, 'One-Class SVM')
    
    except Exception as e:
        logger.error(f"Error during model training: {str(e)}")
        raise

if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    main()
