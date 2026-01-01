import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import json
from loguru import logger
from pymongo import MongoClient
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Constants
DATA_DIR = Path("../data")
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = Path("../models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

class FeatureExtractor:
    def __init__(self):
        self.client = MongoClient(MONGODB_URI)
        self.db = self.client[DB_NAME]
        self.processed_collection = self.db["processed_traffic"]
        self.features_collection = self.db["extracted_features"]
        
        # Define feature types
        self.numerical_features = [
            'packet_size', 'status_code', 'hour', 'day_of_week', 'is_weekend',
            'failed_logins', 'ports_scanned', 'request_rate', 'data_size'
        ]
        
        self.categorical_features = [
            'method', 'source_ip_prefix', 'endpoint'
        ]
        
        self.target_column = 'is_attack'  # or 'is_anomaly' for unsupervised
        
        # Initialize transformers
        self.preprocessor = self._create_preprocessor()
    
    def _create_preprocessor(self):
        """Create the preprocessing pipeline"""
        # Numerical features pipeline
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical features pipeline
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Combine preprocessing steps
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
            
        return preprocessor
    
    def load_processed_data(self, limit=None):
        """Load processed data from MongoDB"""
        query = {} if limit is None else {}
        cursor = self.processed_collection.find(query).limit(limit) if limit else self.processed_collection.find(query)
        df = pd.DataFrame(list(cursor))
        
        if '_id' in df.columns:
            df.drop('_id', axis=1, inplace=True)
            
        return df
    
    def extract_features(self, df):
        """Extract features from the processed data"""
        logger.info("Extracting features...")
        
        # Make sure all required columns exist
        for col in self.numerical_features + self.categorical_features:
            if col not in df.columns:
                df[col] = 0 if col in self.numerical_features else 'missing'
        
        # Separate features and target
        X = df[self.numerical_features + self.categorical_features].copy()
        
        # Get target if it exists
        y = df[self.target_column].copy() if self.target_column in df.columns else None
        
        # Fit and transform the data
        if y is not None:
            X_transformed = self.preprocessor.fit_transform(X)
            
            # Save the preprocessor for later use
            self._save_preprocessor()
            
            return X_transformed, y
        else:
            # Load preprocessor if it exists, otherwise fit it
            if not self._load_preprocessor():
                X_transformed = self.preprocessor.fit_transform(X)
                self._save_preprocessor()
            else:
                X_transformed = self.preprocessor.transform(X)
                
            return X_transformed, None
    
    def _save_preprocessor(self):
        """Save the preprocessor to disk"""
        preprocessor_path = MODELS_DIR / "preprocessor.joblib"
        joblib.dump(self.preprocessor, preprocessor_path)
        logger.info(f"Preprocessor saved to {preprocessor_path}")
    
    def _load_preprocessor(self):
        """Load the preprocessor from disk"""
        preprocessor_path = MODELS_DIR / "preprocessor.joblib"
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)
            logger.info("Preprocessor loaded from disk")
            return True
        return False
    
    def save_features(self, X, y=None, feature_names=None):
        """Save extracted features"""
        # Convert sparse matrix to dense if needed
        if hasattr(X, 'toarray'):
            X_dense = X.toarray()
            
            # Get feature names from the preprocessor
            if feature_names is None:
                feature_names = self._get_feature_names()
                
            # Create DataFrame with feature names
            features_df = pd.DataFrame(X_dense, columns=feature_names)
        else:
            features_df = pd.DataFrame(X)
        
        # Add target if available
        if y is not None:
            features_df[self.target_column] = y.values if hasattr(y, 'values') else y
        
        # Save to MongoDB
        records = features_df.to_dict('records')
        
        # Clear existing data
        self.features_collection.delete_many({})
        
        # Insert new data
        if records:
            self.features_collection.insert_many(records)
            logger.info(f"Saved {len(records)} feature vectors to MongoDB")
        
        # Also save to parquet
        output_file = PROCESSED_DATA_DIR / "extracted_features.parquet"
        features_df.to_parquet(output_file, index=False)
        logger.info(f"Features saved to {output_file}")
        
        return features_df
    
    def _get_feature_names(self):
        """Get feature names from the preprocessor"""
        feature_names = []
        
        # Get numerical feature names
        if 'num' in self.preprocessor.named_transformers_:
            num_features = self.preprocessor.named_transformers_['num'].get_feature_names_out(self.numerical_features)
            feature_names.extend(num_features)
        
        # Get categorical feature names
        if 'cat' in self.preprocessor.named_transformers_:
            cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_features = []
            
            for i, name in enumerate(self.categorical_features):
                if hasattr(cat_encoder, 'categories_'):
                    categories = cat_encoder.categories_[i]
                    cat_features.extend([f"{name}_{cat}" for cat in categories])
                else:
                    # Fallback if onehot encoder doesn't have categories_
                    n_values = len(set(self.processed_collection.distinct(name)))
                    cat_features.extend([f"{name}_{j}" for j in range(n_values)])
            
            feature_names.extend(cat_features)
        
        return feature_names
    
    def feature_extraction_pipeline(self, limit=None):
        """Complete feature extraction pipeline"""
        logger.info("Starting feature extraction pipeline...")
        
        # Load processed data
        df = self.load_processed_data(limit=limit)
        
        # Extract features
        X, y = self.extract_features(df)
        
        # Save features
        features_df = self.save_features(X, y)
        
        logger.info(f"Feature extraction complete. Shape: {features_df.shape}")
        return features_df

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract features from processed data")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of records to process")
    
    args = parser.parse_args()
    
    logger.info("Starting feature extraction...")
    extractor = FeatureExtractor()
    features = extractor.feature_extraction_pipeline(limit=args.limit)
    
    # Print feature information
    logger.info(f"Extracted {features.shape[1] - 1} features")
    if 'is_attack' in features.columns:
        logger.info(f"Class distribution:\n{features['is_attack'].value_counts()}")
