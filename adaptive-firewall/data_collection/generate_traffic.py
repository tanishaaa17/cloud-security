import random
import time
import json
from datetime import datetime, timedelta
import numpy as np
from pathlib import Path
import pandas as pd
from loguru import logger
import os
from dotenv import load_dotenv
from pymongo import MongoClient

# Load environment variables
load_dotenv()

# Set up logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = Path("../data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb+srv://bhumiklakhanicy22_db_user:BvyilHBvgI7QjQhe@cluster0.mfg5xwy.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

logger.info(f"Connecting to MongoDB at: {MONGODB_URI}")
logger.info(f"Using database: {DB_NAME}")

# Healthcare roles and endpoints
ROLES = ["doctor", "nurse", "admin", "service"]
ENDPOINTS = [
    "/ehr/patient/123",
    "/ehr/patient/456",
    "/reports/lab",
    "/reports/imaging",
    "/billing/invoices",
    "/billing/payments",
    "/auth/login",
    "/auth/logout"
]

# Normal working hours (9 AM to 5 PM)
WORKING_HOURS = range(9, 17)

class TrafficGenerator:
    def __init__(self):
        try:
            logger.info(f"Connecting to MongoDB at: {MONGODB_URI}")
            self.client = MongoClient(
                MONGODB_URI,
                serverSelectionTimeoutMS=5000,  # 5 second timeout
                connectTimeoutMS=10000,        # 10 second connection timeout
                socketTimeoutMS=45000           # 45 second socket timeout
            )
            
            # Test the connection
            self.client.server_info()
            logger.info("Successfully connected to MongoDB")
            
            self.db = self.client[DB_NAME]
            self.traffic_collection = self.db["network_traffic"]
            logger.info(f"Using collection: {self.traffic_collection.name}")
            
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {str(e)}")
            raise
        
    def generate_ip(self, role):
        """Generate IP address based on role"""
        base_ip = {
            "doctor": "192.168.1",
            "nurse": "192.168.2",
            "admin": "10.0.0",
            "service": "172.16.0"
        }
        return f"{base_ip[role]}.{random.randint(1, 255)}"
    
    def generate_timestamp(self, is_anomaly=False):
        """Generate timestamp, optionally outside working hours for anomalies"""
        if is_anomaly and random.random() > 0.3:  # 70% chance for non-working hours in anomalies
            hour = random.choice([x for x in range(24) if x not in WORKING_HOURS])
        else:
            hour = random.choice(WORKING_HOURS)
            
        now = datetime.now()
        return now.replace(hour=hour, minute=random.randint(0, 59), second=random.randint(0, 59))
    
    def generate_normal_traffic(self, count=1000):
        """Generate normal network traffic"""
        records = []
        for _ in range(count):
            role = random.choice(ROLES)
            timestamp = self.generate_timestamp()
            
            record = {
                "timestamp": timestamp.isoformat(),
                "source_ip": self.generate_ip(role),
                "destination_ip": "10.0.0.1",  # Healthcare server
                "port": 443 if random.random() > 0.2 else 80,  # Mostly HTTPS
                "endpoint": random.choice(ENDPOINTS),
                "method": random.choices(
                    ["GET", "POST", "PUT", "DELETE"],
                    weights=[0.5, 0.3, 0.15, 0.05]
                )[0],
                "packet_size": int(np.random.normal(1500, 500)),
                "status_code": random.choices(
                    [200, 201, 400, 401, 403, 404, 500],
                    weights=[0.7, 0.1, 0.05, 0.05, 0.05, 0.03, 0.02]
                )[0],
                "is_anomaly": False,
                "label": "normal"
            }
            records.append(record)
        
        return records
    
    def generate_attack_traffic(self, count=100):
        """Generate attack traffic"""
        attack_types = ["brute_force", "port_scan", "dos", "data_exfiltration"]
        records = []
        
        for _ in range(count):
            attack_type = random.choice(attack_types)
            
            if attack_type == "brute_force":
                record = self._generate_brute_force()
            elif attack_type == "port_scan":
                record = self._generate_port_scan()
            elif attack_type == "dos":
                record = self._generate_dos()
            else:  # data_exfiltration
                record = self._generate_data_exfiltration()
                
            records.append(record)
            
        return records
    
    def _generate_brute_force(self):
        """Generate brute force login attempts"""
        return {
            "timestamp": self.generate_timestamp(is_anomaly=True).isoformat(),
            "source_ip": self.generate_ip(random.choice(ROLES)),
            "destination_ip": "10.0.0.1",
            "port": 22,  # SSH
            "endpoint": "/auth/login",
            "method": "POST",
            "packet_size": 1000,
            "status_code": 401,
            "is_anomaly": True,
            "label": "brute_force",
            "failed_logins": random.randint(5, 20)
        }
    
    def _generate_port_scan(self):
        """Generate port scanning activity"""
        return {
            "timestamp": self.generate_timestamp(is_anomaly=True).isoformat(),
            "source_ip": self.generate_ip("service"),  # Often from external services
            "destination_ip": "10.0.0.1",
            "port": random.randint(1, 65535),  # Random port scan
            "endpoint": "/",
            "method": "GET",
            "packet_size": 64,  # Small packets for scanning
            "status_code": 200 if random.random() > 0.7 else 403,
            "is_anomaly": True,
            "label": "port_scan",
            "ports_scanned": random.randint(10, 1000)
        }
    
    def _generate_dos(self):
        """Generate Denial of Service traffic"""
        return {
            "timestamp": self.generate_timestamp(is_anomaly=True).isoformat(),
            "source_ip": ".".join(str(random.randint(1, 255)) for _ in range(4)),  # Random IP
            "destination_ip": "10.0.0.1",
            "port": 80,
            "endpoint": random.choice(["/ehr/patient/123", "/reports/lab"]),
            "method": "GET",
            "packet_size": 1500,  # Large packets
            "status_code": 200,
            "is_anomaly": True,
            "label": "dos",
            "request_rate": random.randint(100, 1000)  # Requests per second
        }
    
    def _generate_data_exfiltration(self):
        """Generate data exfiltration attempt"""
        return {
            "timestamp": self.generate_timestamp(is_anomaly=True).isoformat(),
            "source_ip": self.generate_ip(random.choice(["doctor", "nurse"])),
            "destination_ip": "192.168.100.100",  # External IP
            "port": 443,
            "endpoint": "/ehr/patient/123",
            "method": "GET",
            "packet_size": 5000,  # Large data transfer
            "status_code": 200,
            "is_anomaly": True,
            "label": "data_exfiltration",
            "data_size": random.randint(1000000, 10000000)  # 1-10 MB
        }
    
    def save_to_mongodb(self, records):
        """Save records to MongoDB with error handling and logging"""
        if not records:
            logger.warning("No records to save to MongoDB")
            return 0
            
        try:
            logger.info(f"Attempting to save {len(records)} records to MongoDB...")
            result = self.traffic_collection.insert_many(records, ordered=False)
            count = len(result.inserted_ids)
            logger.info(f"Successfully inserted {count} records into MongoDB")
            return count
            
        except Exception as e:
            # Check if it's a bulk write error and some documents were inserted
            if hasattr(e, 'details') and 'writeErrors' in e.details:
                inserted = e.details.get('nInserted', 0)
                errors = len(e.details['writeErrors'])
                logger.warning(f"Partial insert: {inserted} inserted, {errors} errors")
                return inserted
            else:
                logger.error(f"Error saving to MongoDB: {str(e)}")
                logger.error(f"Error type: {type(e).__name__}")
                if hasattr(e, 'details'):
                    logger.error(f"Error details: {e.details}")
                return 0
    
    def save_to_json(self, records, filename="traffic_data.json"):
        """Save records to a JSON file"""
        filepath = os.path.join(DATA_DIR, filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Convert ObjectId to string for JSON serialization
        def json_serial(obj):
            from bson import ObjectId
            if isinstance(obj, ObjectId):
                return str(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
        
        with open(filepath, 'w') as f:
            json.dump(records, f, indent=2, default=json_serial)
        
        logger.info(f"Saved {len(records)} records to {filepath}")
    
    def generate_dataset(self, normal_count=1000, anomaly_count=100):
        """Generate complete dataset with normal and attack traffic"""
        logger.info("Generating normal traffic...")
        normal_traffic = self.generate_normal_traffic(normal_count)
        
        logger.info("Generating attack traffic...")
        attack_traffic = self.generate_attack_traffic(anomaly_count)
        
        all_traffic = normal_traffic + attack_traffic
        
        # Save to MongoDB
        self.save_to_mongodb(all_traffic)
        
        # Also save to JSON for backup
        self.save_to_json(all_traffic)
        
        return all_traffic

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic healthcare network traffic")
    parser.add_argument("--normal", type=int, default=1000, help="Number of normal traffic records")
    parser.add_argument("--anomaly", type=int, default=100, help="Number of attack traffic records")
    parser.add_argument("--output", type=str, default="network_traffic.json", 
                       help="Output JSON file name")
    
    args = parser.parse_args()
    
    logger.info("Starting traffic generation...")
    generator = TrafficGenerator()
    traffic = generator.generate_dataset(normal_count=args.normal, anomaly_count=args.anomaly)
    
    logger.info(f"Generated {len(traffic)} total records")
    logger.info(f"Normal traffic: {len([t for t in traffic if not t['is_anomaly']])}")
    logger.info(f"Attack traffic: {len([t for t in traffic if t['is_anomaly']])}")
