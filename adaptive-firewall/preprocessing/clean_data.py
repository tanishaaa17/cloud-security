import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from loguru import logger
from pymongo import MongoClient
import os
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# Constants
DATA_DIR = Path("../data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

class DataPreprocessor:
    def __init__(self):
        self.client = MongoClient(MONGODB_URI)
        self.db = self.client[DB_NAME]
        self.traffic_collection = self.db["network_traffic"]
        self.processed_collection = self.db["processed_traffic"]
    
    def load_data_from_mongodb(self, limit=None):
        """Load data from MongoDB"""
        query = {} if limit is None else {}
        cursor = self.traffic_collection.find(query).limit(limit) if limit else self.traffic_collection.find(query)
        df = pd.DataFrame(list(cursor))
        
        if '_id' in df.columns:
            df.drop('_id', axis=1, inplace=True)
            
        return df
    
    def load_data_from_json(self, filename="network_traffic.json"):
        """Load data from JSON file"""
        filepath = RAW_DATA_DIR / filename
        with open(filepath, 'r') as f:
            data = json.load(f)
        return pd.DataFrame(data)
    
    def clean_data(self, df):
        """Clean and preprocess the raw data"""
        logger.info("Starting data cleaning...")
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Extract time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Extract IP information
        df['source_ip_prefix'] = df['source_ip'].apply(lambda x: '.'.join(x.split('.')[:2]))
        
        # Handle missing values
        df['failed_logins'] = df.get('failed_logins', 0)
        df['ports_scanned'] = df.get('ports_scanned', 0)
        df['request_rate'] = df.get('request_rate', 0)
        df['data_size'] = df.get('data_size', 0)
        
        # Fill NaN values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # Convert boolean to int
        if 'is_anomaly' in df.columns:
            df['is_anomaly'] = df['is_anomaly'].astype(int)
        
        # Create binary label for anomaly detection
        if 'label' in df.columns:
            df['is_attack'] = (df['label'] != 'normal').astype(int)
        
        logger.info(f"Data cleaned. Shape: {df.shape}")
        return df
    
    def save_processed_data(self, df, filename="processed_traffic.parquet"):
        """Save processed data to file"""
        filepath = PROCESSED_DATA_DIR / filename
        df.to_parquet(filepath, index=False)
        logger.info(f"Processed data saved to {filepath}")
    
    def save_to_mongodb(self, df, collection_name="processed_traffic"):
        """Save processed data back to MongoDB"""
        records = df.to_dict('records')
        collection = self.db[collection_name]
        
        # Clear existing data
        collection.delete_many({})
        
        # Insert new data
        if records:
            collection.insert_many(records)
            logger.info(f"Inserted {len(records)} records into MongoDB collection '{collection_name}'")
    
    def process_pipeline(self, input_source="mongodb", limit=None):
        """Complete data processing pipeline"""
        logger.info("Starting data processing pipeline...")
        
        # Load data
        if input_source == "mongodb":
            df = self.load_data_from_mongodb(limit=limit)
        else:  # json
            df = self.load_data_from_json()
        
        # Clean and preprocess
        processed_df = self.clean_data(df)
        
        # Save results
        self.save_processed_data(processed_df)
        self.save_to_mongodb(processed_df)
        
        return processed_df

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess network traffic data")
    parser.add_argument("--source", type=str, default="mongodb", 
                       choices=["mongodb", "json"],
                       help="Data source (mongodb or json)")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of records to process")
    
    args = parser.parse_args()
    
    logger.info("Starting data preprocessing...")
    preprocessor = DataPreprocessor()
    df = preprocessor.process_pipeline(input_source=args.source, limit=args.limit)
    
    # Print dataset info
    logger.info(f"Processed {len(df)} records")
    if 'is_anomaly' in df.columns:
        logger.info(f"Anomaly distribution:\n{df['is_anomaly'].value_counts()}")
    if 'is_attack' in df.columns:
        logger.info(f"Attack distribution:\n{df['is_attack'].value_counts()}")
