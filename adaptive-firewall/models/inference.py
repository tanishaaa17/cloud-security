import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from loguru import logger
from pymongo import MongoClient
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# Constants
MODELS_DIR = Path("../models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

class TrafficInference:
    def __init__(self, model_type="random_forest"):
        """
        Initialize the TrafficInference class.
        
        Args:
            model_type (str): Type of model to use for inference.
                             Options: 'random_forest', 'logistic_regression', 
                                     'isolation_forest', 'one_class_svm'
        """
        self.client = MongoClient(MONGODB_URI)
        self.db = self.client[DB_NAME]
        self.predictions_collection = self.db["predictions"]
        self.model_type = model_type
        self.model = None
        self.preprocessor = None
        self.feature_names = None
        
        # Load the model and preprocessor
        self._load_model()
        self._load_preprocessor()
    
    def _load_model(self):
        """Load the trained model from disk"""
        model_path = MODELS_DIR / f"{self.model_type}_model.joblib"
        if model_path.exists():
            self.model = joblib.load(model_path)
            logger.info(f"Loaded {self.model_type} model from {model_path}")
            return True
        else:
            logger.error(f"Model not found at {model_path}. Please train the model first.")
            return False
    
    def _load_preprocessor(self):
        """Load the preprocessor from disk"""
        preprocessor_path = MODELS_DIR / "preprocessor.joblib"
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)
            logger.info(f"Loaded preprocessor from {preprocessor_path}")
            return True
        else:
            logger.error("Preprocessor not found. Please run feature extraction first.")
            return False
    
    def preprocess_single_record(self, record):
        """
        Preprocess a single network traffic record for prediction.
        
        Args:
            record (dict): Dictionary containing network traffic data
            
        Returns:
            numpy.ndarray: Preprocessed features for the model
        """
        # Convert to DataFrame for consistency with training
        df = pd.DataFrame([record])
        
        # Add time-based features if timestamp exists
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Add IP prefix if source_ip exists
        if 'source_ip' in df.columns:
            df['source_ip_prefix'] = df['source_ip'].apply(lambda x: '.'.join(x.split('.')[:2]))
        
        # Make sure all required columns exist
        required_columns = [
            'packet_size', 'status_code', 'hour', 'day_of_week', 'is_weekend',
            'failed_logins', 'ports_scanned', 'request_rate', 'data_size',
            'method', 'source_ip_prefix', 'endpoint'
        ]
        
        # Add missing columns with default values
        for col in required_columns:
            if col not in df.columns:
                if col in ['method', 'source_ip_prefix', 'endpoint']:
                    df[col] = 'missing'
                else:
                    df[col] = 0
        
        # Keep only the columns that were used during training
        # This is a simplified approach - in practice, you'd want to ensure the exact same features
        # as used during training are present in the same order
        df = df[required_columns]
        
        # Apply preprocessing
        if self.preprocessor is not None:
            try:
                # Transform the data using the preprocessor
                X_transformed = self.preprocessor.transform(df)
                return X_transformed
            except Exception as e:
                logger.error(f"Error during preprocessing: {str(e)}")
                return None
        else:
            logger.error("Preprocessor not loaded")
            return None
    
    def predict(self, record):
        """
        Make a prediction on a single network traffic record.
        
        Args:
            record (dict): Dictionary containing network traffic data
            
        Returns:
            dict: Prediction result with anomaly score and class
        """
        if self.model is None:
            logger.error("Model not loaded")
            return {
                'prediction': None,
                'confidence': None,
                'is_anomaly': None,
                'error': 'Model not loaded'
            }
        
        # Preprocess the record
        X = self.preprocess_single_record(record)
        
        if X is None:
            return {
                'prediction': None,
                'confidence': None,
                'is_anomaly': None,
                'error': 'Error during preprocessing'
            }
        
        try:
            # Make prediction
            if hasattr(self.model, 'predict_proba'):
                # For supervised models with probability estimates
                pred_proba = self.model.predict_proba(X)[0]
                prediction = self.model.predict(X)[0]
                confidence = float(np.max(pred_proba))
                is_anomaly = bool(prediction == 1)  # Assuming 1 is the anomaly class
            elif hasattr(self.model, 'decision_function'):
                # For One-Class SVM and similar
                score = self.model.decision_function(X)[0]
                prediction = 1 if score < 0 else 0  # Negative scores are anomalies in One-Class SVM
                confidence = float(abs(score))
                is_anomaly = bool(prediction == 1)
            elif hasattr(self.model, 'score_samples'):
                # For Isolation Forest and similar
                score = self.model.score_samples(X)[0]
                prediction = 1 if score < 0 else 0  # Negative scores are anomalies in Isolation Forest
                confidence = float(abs(score))
                is_anomaly = bool(prediction == 1)
            else:
                # Fallback for other models
                prediction = self.model.predict(X)[0]
                confidence = 1.0  # Default confidence
                is_anomaly = bool(prediction == 1)
            
            # Prepare result
            result = {
                'prediction': int(prediction),
                'confidence': confidence,
                'is_anomaly': is_anomaly,
                'model_type': self.model_type,
                'timestamp': datetime.utcnow().isoformat(),
                'input_features': record
            }
            
            # Save prediction to database
            self._save_prediction(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            return {
                'prediction': None,
                'confidence': None,
                'is_anomaly': None,
                'error': str(e)
            }
    
    def _save_prediction(self, prediction):
        """Save prediction to MongoDB"""
        try:
            self.predictions_collection.insert_one(prediction)
            logger.debug(f"Saved prediction to database")
        except Exception as e:
            logger.error(f"Error saving prediction to database: {str(e)}")
    
    def batch_predict(self, records):
        """
        Make predictions on multiple records at once.
        
        Args:
            records (list): List of dictionaries containing network traffic data
            
        Returns:
            list: List of prediction results
        """
        if not records:
            return []
            
        results = []
        for record in records:
            result = self.predict(record)
            results.append(result)
            
        return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Run inference on network traffic data")
    parser.add_argument("--model", type=str, default="random_forest",
                       choices=["random_forest", "logistic_regression", 
                               "isolation_forest", "one_class_svm"],
                       help="Model to use for inference")
    parser.add_argument("--input", type=str, default=None,
                       help="Path to input JSON file with traffic data")
    parser.add_argument("--output", type=str, default=None,
                       help="Path to save predictions (JSON)")
    
    args = parser.parse_args()
    
    logger.info(f"Starting inference with {args.model} model...")
    
    # Initialize the inference engine
    try:
        inference = TrafficInference(model_type=args.model)
    except Exception as e:
        logger.error(f"Failed to initialize inference engine: {str(e)}")
        return
    
    # Load input data if provided
    if args.input and os.path.exists(args.input):
        try:
            with open(args.input, 'r') as f:
                if args.input.endswith('.json'):
                    data = json.load(f)
                    if isinstance(data, dict):
                        data = [data]  # Convert single record to list
                else:
                    # Assume CSV or other format
                    data = pd.read_csv(args.input).to_dict('records')
            
            logger.info(f"Loaded {len(data)} records from {args.input}")
            
            # Make predictions
            results = inference.batch_predict(data)
            
            # Save results if output path is provided
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
                logger.info(f"Saved predictions to {args.output}")
            
            # Print summary
            anomalies = sum(1 for r in results if r.get('is_anomaly', False))
            logger.info(f"Detected {anomalies} anomalies out of {len(results)} records")
            
        except Exception as e:
            logger.error(f"Error processing input file: {str(e)}")
    else:
        # Interactive mode
        logger.info("Running in interactive mode. Enter traffic data as JSON (or 'quit' to exit):")
        
        while True:
            try:
                user_input = input("\nEnter traffic record as JSON: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    break
                    
                if not user_input:
                    continue
                    
                # Parse JSON input
                try:
                    record = json.loads(user_input)
                except json.JSONDecodeError:
                    print("Invalid JSON. Please try again.")
                    continue
                
                # Make prediction
                result = inference.predict(record)
                
                # Print result
                print("\nPrediction Result:")
                print(f"Is Anomaly: {result.get('is_anomaly', 'N/A')}")
                print(f"Confidence: {result.get('confidence', 'N/A'):.4f}")
                print(f"Model: {result.get('model_type', 'N/A')}")
                
                if 'error' in result:
                    print(f"Error: {result['error']}")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
