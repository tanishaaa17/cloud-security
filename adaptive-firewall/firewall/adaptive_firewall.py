import os
import time
import json
import logging
import threading
import signal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union
from loguru import logger
from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection
from dotenv import load_dotenv
import pandas as pd
import numpy as np

# Load environment variables
load_dotenv()

# Constants
DEFAULT_CONFIG = {
    "risk_threshold": 0.8,  # Threshold for considering a request high risk (0-1)
    "block_duration_minutes": 60,  # How long to block an IP (minutes)
    "max_requests_per_minute": 100,  # Rate limiting threshold
    "quarantine_threshold": 3,  # Number of violations before quarantine
    "model_type": "random_forest",  # Default model to use
    "update_interval_seconds": 300,  # How often to update the model (seconds)
}

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

class AdaptiveFirewall:
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the Adaptive Firewall.
        
        Args:
            config (dict, optional): Configuration dictionary. Defaults to DEFAULT_CONFIG.
        """
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.running = False
        self.client = None
        self.db = None
        self.blocked_ips = {}  # ip: (block_until, reason)
        self.rate_limits = {}  # ip: (timestamp, count)
        self.violation_counts = {}  # ip: count
        self._init_database()
        self._load_state()
        
        # Load models and preprocessor
        self.model = None
        self.preprocessor = None
        self._load_model()
        
        # Start background tasks
        self._start_background_tasks()
        
        logger.info(f"Adaptive Firewall initialized with config: {self.config}")
    
    def _init_database(self):
        """Initialize MongoDB connection and collections"""
        try:
            self.client = MongoClient(MONGODB_URI)
            self.db = self.client[DB_NAME]
            
            # Create collections if they don't exist
            collections = self.db.list_collection_names()
            
            if 'firewall_rules' not in collections:
                self.db.create_collection('firewall_rules')
                # Create indexes
                self.db.firewall_rules.create_index([("ip", 1)], unique=True)
                self.db.firewall_rules.create_index([("expires_at", 1)], expireAfterSeconds=0)
            
            if 'traffic_logs' not in collections:
                self.db.create_collection('traffic_logs')
                self.db.traffic_logs.create_index([("timestamp", -1)])
                self.db.traffic_logs.create_index([("source_ip", 1)])
                self.db.traffic_logs.create_index([("is_anomaly", 1)])
            
            if 'firewall_events' not in collections:
                self.db.create_collection('firewall_events')
                self.db.firewall_events.create_index([("timestamp", -1)])
                self.db.firewall_events.create_index([("source_ip", 1)])
                self.db.firewall_events.create_index([("event_type", 1)])
            
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {str(e)}")
            raise
    
    def _load_state(self):
        """Load firewall state from database"""
        try:
            # Load blocked IPs
            now = datetime.utcnow()
            blocked = self.db.firewall_rules.find({
                "type": "block",
                "expires_at": {"$gt": now}
            })
            
            self.blocked_ips = {
                rule["ip"]: (rule["expires_at"], rule.get("reason", "Unknown"))
                for rule in blocked
            }
            
            logger.info(f"Loaded {len(self.blocked_ips)} blocked IPs from database")
            
        except Exception as e:
            logger.error(f"Failed to load firewall state: {str(e)}")
    
    def _load_model(self):
        """Load the ML model and preprocessor"""
        try:
            from joblib import load
            
            model_path = Path(f"../models/{self.config['model_type']}_model.joblib")
            preprocessor_path = Path("../models/preprocessor.joblib")
            
            if not model_path.exists() or not preprocessor_path.exists():
                logger.warning("Model or preprocessor not found. Running in rule-based mode only.")
                return
            
            self.model = load(model_path)
            self.preprocessor = load(preprocessor_path)
            
            logger.info(f"Loaded {self.config['model_type']} model and preprocessor")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
    
    def _start_background_tasks(self):
        """Start background tasks for maintenance"""
        self.running = True
        
        # Start cleanup thread
        self.cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self.cleanup_thread.start()
        
        # Start model update thread if enabled
        if self.config.get("auto_update_model", True):
            self.update_thread = threading.Thread(target=self._model_update_loop, daemon=True)
            self.update_thread.start()
        
        logger.info("Background tasks started")
    
    def _cleanup_loop(self):
        """Background task to clean up expired blocks and rate limits"""
        while self.running:
            try:
                now = datetime.utcnow()
                
                # Clean up expired blocks
                expired_ips = [
                    ip for ip, (expires, _) in self.blocked_ips.items() 
                    if expires <= now
                ]
                
                for ip in expired_ips:
                    self._unblock_ip(ip)
                
                # Clean up old rate limits (older than 1 minute)
                one_min_ago = now - timedelta(minutes=1)
                self.rate_limits = {
                    ip: (ts, count) 
                    for ip, (ts, count) in self.rate_limits.items()
                    if ts > one_min_ago
                }
                
                # Sleep for 30 seconds
                time.sleep(30)
                
            except Exception as e:
                logger.error(f"Error in cleanup loop: {str(e)}")
                time.sleep(60)  # Sleep longer on error
    
    def _model_update_loop(self):
        """Background task to periodically update the model"""
        while self.running:
            try:
                time.sleep(self.config["update_interval_seconds"])
                logger.info("Checking for model updates...")
                self._load_model()
                
            except Exception as e:
                logger.error(f"Error in model update loop: {str(e)}")
                time.sleep(60)  # Sleep longer on error
    
    def _log_event(self, event_type: str, source_ip: str, details: Dict):
        """Log a firewall event to the database"""
        try:
            event = {
                "timestamp": datetime.utcnow(),
                "event_type": event_type,
                "source_ip": source_ip,
                "details": details
            }
            
            self.db.firewall_events.insert_one(event)
            
        except Exception as e:
            logger.error(f"Failed to log event: {str(e)}")
    
    def _block_ip(self, ip: str, reason: str, duration_minutes: Optional[int] = None):
        """Block an IP address"""
        if duration_minutes is None:
            duration_minutes = self.config["block_duration_minutes"]
        
        expires_at = datetime.utcnow() + timedelta(minutes=duration_minutes)
        self.blocked_ips[ip] = (expires_at, reason)
        
        # Update database
        try:
            self.db.firewall_rules.update_one(
                {"ip": ip, "type": "block"},
                {
                    "$set": {
                        "ip": ip,
                        "type": "block",
                        "reason": reason,
                        "created_at": datetime.utcnow(),
                        "expires_at": expires_at
                    }
                },
                upsert=True
            )
            
            # Log the event
            self._log_event("ip_blocked", ip, {"reason": reason, "expires_at": expires_at})
            
            logger.warning(f"Blocked IP {ip} until {expires_at}. Reason: {reason}")
            
        except Exception as e:
            logger.error(f"Failed to block IP {ip}: {str(e)}")
    
    def _unblock_ip(self, ip: str):
        """Unblock an IP address"""
        if ip in self.blocked_ips:
            reason = self.blocked_ips[ip][1]
            del self.blocked_ips[ip]
            
            # Update database
            try:
                self.db.firewall_rules.delete_one({"ip": ip, "type": "block"})
                
                # Log the event
                self._log_event("ip_unblocked", ip, {"reason": "block_expired"})
                
                logger.info(f"Unblocked IP {ip}. Previous reason: {reason}")
                
            except Exception as e:
                logger.error(f"Failed to unblock IP {ip}: {str(e)}")
    
    def _check_rate_limit(self, ip: str) -> bool:
        """Check if an IP has exceeded the rate limit"""
        now = datetime.utcnow()
        one_min_ago = now - timedelta(minutes=1)
        
        # Get current count
        if ip in self.rate_limits:
            last_ts, count = self.rate_limits[ip]
            
            # If within the same minute, increment count
            if last_ts > one_min_ago:
                count += 1
                self.rate_limits[ip] = (now, count)
                
                # Check if over limit
                if count > self.config["max_requests_per_minute"]:
                    return False
                return True
        
        # Reset or initialize counter
        self.rate_limits[ip] = (now, 1)
        return True
    
    def _check_anomaly(self, traffic_data: Dict) -> Dict:
        """Check if traffic data is anomalous using the ML model"""
        if self.model is None or self.preprocessor is None:
            return {
                "is_anomaly": False,
                "confidence": 0.0,
                "error": "Model not loaded"
            }
        
        try:
            # Convert to DataFrame for preprocessing
            df = pd.DataFrame([traffic_data])
            
            # Add time-based features
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df['hour'] = df['timestamp'].dt.hour
                df['day_of_week'] = df['timestamp'].dt.dayofweek
                df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            
            # Add IP prefix
            if 'source_ip' in df.columns:
                df['source_ip_prefix'] = df['source_ip'].apply(
                    lambda x: '.'.join(x.split('.')[:2]) if isinstance(x, str) else 'unknown'
                )
            
            # Make sure all required columns exist
            required_columns = [
                'packet_size', 'status_code', 'hour', 'day_of_week', 'is_weekend',
                'failed_logins', 'ports_scanned', 'request_rate', 'data_size',
                'method', 'source_ip_prefix', 'endpoint'
            ]
            
            for col in required_columns:
                if col not in df.columns:
                    if col in ['method', 'source_ip_prefix', 'endpoint']:
                        df[col] = 'missing'
                    else:
                        df[col] = 0
            
            # Keep only the columns that were used during training
            X = df[required_columns]
            
            # Make prediction
            if hasattr(self.model, 'predict_proba'):
                # For supervised models
                X_transformed = self.preprocessor.transform(X)
                proba = self.model.predict_proba(X_transformed)
                is_anomaly = bool(self.model.predict(X_transformed)[0] == 1)
                confidence = float(np.max(proba))
            elif hasattr(self.model, 'decision_function'):
                # For One-Class SVM
                X_transformed = self.preprocessor.transform(X)
                score = self.model.decision_function(X_transformed)[0]
                is_anomaly = score < 0  # Negative scores are anomalies in One-Class SVM
                confidence = float(abs(score))
            elif hasattr(self.model, 'score_samples'):
                # For Isolation Forest
                X_transformed = self.preprocessor.transform(X)
                score = self.model.score_samples(X_transformed)[0]
                is_anomaly = score < 0  # Negative scores are anomalies in Isolation Forest
                confidence = float(abs(score))
            else:
                # Fallback
                X_transformed = self.preprocessor.transform(X)
                prediction = self.model.predict(X_transformed)[0]
                is_anomaly = bool(prediction == 1)
                confidence = 1.0
            
            return {
                "is_anomaly": is_anomaly,
                "confidence": confidence,
                "model_type": self.config["model_type"]
            }
            
        except Exception as e:
            logger.error(f"Error during anomaly detection: {str(e)}")
            return {
                "is_anomaly": False,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def process_traffic(self, traffic_data: Dict) -> Dict:
        """
        Process a network traffic request and determine if it should be allowed.
        
        Args:
            traffic_data (dict): Dictionary containing traffic data
            
        Returns:
            dict: Decision with details
        """
        # Extract basic information
        source_ip = traffic_data.get('source_ip', 'unknown')
        timestamp = traffic_data.get('timestamp', datetime.utcnow())
        
        # Initialize response
        response = {
            "allowed": True,
            "reason": "ok",
            "source_ip": source_ip,
            "timestamp": timestamp,
            "anomaly_detection": {"performed": False},
            "rules_applied": []
        }
        
        # Check if IP is blocked
        if source_ip in self.blocked_ips:
            block_until, reason = self.blocked_ips[source_ip]
            if datetime.utcnow() < block_until:
                response.update({
                    "allowed": False,
                    "reason": f"IP blocked until {block_until}",
                    "rules_applied": ["ip_block"]
                })
                
                # Log the blocked request
                try:
                    log_entry = {
                        **traffic_data,
                        "decision": "blocked",
                        "reason": f"IP blocked: {reason}",
                        "timestamp": datetime.utcnow()
                    }
                    self.db.traffic_logs.insert_one(log_entry)
                except Exception as e:
                    logger.error(f"Failed to log blocked request: {str(e)}")
                
                return response
            else:
                # Block has expired, remove it
                self._unblock_ip(source_ip)
        
        # Check rate limit
        if not self._check_rate_limit(source_ip):
            # Block the IP for exceeding rate limit
            self._block_ip(
                source_ip,
                "Rate limit exceeded",
                duration_minutes=self.config["block_duration_minutes"]
            )
            
            response.update({
                "allowed": False,
                "reason": "Rate limit exceeded",
                "rules_applied": ["rate_limit"]
            })
            
            # Log the blocked request
            try:
                log_entry = {
                    **traffic_data,
                    "decision": "blocked",
                    "reason": "Rate limit exceeded",
                    "timestamp": datetime.utcnow()
                }
                self.db.traffic_logs.insert_one(log_entry)
            except Exception as e:
                logger.error(f"Failed to log blocked request: {str(e)}")
            
            return response
        
        # Run anomaly detection if model is available
        if self.model is not None:
            anomaly_result = self._check_anomaly(traffic_data)
            response["anomaly_detection"] = {
                "performed": True,
                "is_anomaly": anomaly_result["is_anomaly"],
                "confidence": anomaly_result.get("confidence", 0.0),
                "model_type": anomaly_result.get("model_type", "unknown"),
                "error": anomaly_result.get("error")
            }
            
            # Check if the anomaly score exceeds the threshold
            if anomaly_result.get("is_anomaly", False):
                confidence = anomaly_result.get("confidence", 0.0)
                
                # Increment violation count
                self.violation_counts[source_ip] = self.violation_counts.get(source_ip, 0) + 1
                
                # Check if we should block based on violation count
                if self.violation_counts[source_ip] >= self.config["quarantine_threshold"]:
                    self._block_ip(
                        source_ip,
                        f"Multiple anomalies detected (count: {self.violation_counts[source_ip]})",
                        duration_minutes=self.config["block_duration_minutes"]
                    )
                    
                    response.update({
                        "allowed": False,
                        "reason": "Multiple anomalies detected",
                        "rules_applied": ["anomaly_detection", "quarantine"]
                    })
                    
                    # Log the blocked request
                    try:
                        log_entry = {
                            **traffic_data,
                            "decision": "blocked",
                            "reason": "Multiple anomalies detected",
                            "anomaly_confidence": confidence,
                            "timestamp": datetime.utcnow(),
                            "is_anomaly": True
                        }
                        self.db.traffic_logs.insert_one(log_entry)
                    except Exception as e:
                        logger.error(f"Failed to log blocked request: {str(e)}")
                    
                    return response
                else:
                    # Log the anomaly but allow the request
                    response.update({
                        "allowed": True,
                        "reason": "Anomaly detected but below threshold",
                        "rules_applied": ["anomaly_detection"],
                        "warning": f"Anomaly detected (confidence: {confidence:.2f})"
                    })
                    
                    # Log the anomaly
                    try:
                        log_entry = {
                            **traffic_data,
                            "decision": "allowed_with_warning",
                            "reason": "Anomaly detected but below threshold",
                            "anomaly_confidence": confidence,
                            "timestamp": datetime.utcnow(),
                            "is_anomaly": True,
                            "violation_count": self.violation_counts[source_ip]
                        }
                        self.db.traffic_logs.insert_one(log_entry)
                    except Exception as e:
                        logger.error(f"Failed to log anomaly: {str(e)}")
        
        # If we get here, the request is allowed
        if response["allowed"]:
            # Log the allowed request
            try:
                log_entry = {
                    **traffic_data,
                    "decision": "allowed",
                    "timestamp": datetime.utcnow(),
                    "is_anomaly": response["anomaly_detection"].get("is_anomaly", False),
                    "anomaly_confidence": response["anomaly_detection"].get("confidence", 0.0)
                }
                self.db.traffic_logs.insert_one(log_entry)
            except Exception as e:
                logger.error(f"Failed to log allowed request: {str(e)}")
        
        return response
    
    def get_firewall_status(self) -> Dict:
        """Get the current status of the firewall"""
        return {
            "status": "running" if self.running else "stopped",
            "blocked_ips_count": len(self.blocked_ips),
            "active_rate_limits": len(self.rate_limits),
            "model_loaded": self.model is not None,
            "model_type": self.config["model_type"],
            "config": self.config
        }
    
    def shutdown(self):
        """Shut down the firewall and clean up resources"""
        logger.info("Shutting down Adaptive Firewall...")
        self.running = False
        
        # Wait for background threads to finish
        if hasattr(self, 'cleanup_thread'):
            self.cleanup_thread.join(timeout=5)
        
        if hasattr(self, 'update_thread'):
            self.update_thread.join(timeout=5)
        
        # Close database connection
        if self.client:
            self.client.close()
        
        logger.info("Adaptive Firewall has been shut down")


def run_firewall_server(host: str = "0.0.0.0", port: int = 8080):
    """Run the firewall as a REST API server"""
    from fastapi import FastAPI, Request, HTTPException
    from fastapi.responses import JSONResponse
    import uvicorn
    
    app = FastAPI(
        title="Adaptive Firewall API",
        description="AI-powered adaptive firewall for healthcare systems",
        version="1.0.0"
    )
    
    # Initialize firewall
    firewall = None
    
    @app.on_event("startup")
    async def startup_event():
        nonlocal firewall
        try:
            firewall = AdaptiveFirewall()
            logger.info("Firewall started successfully")
        except Exception as e:
            logger.error(f"Failed to start firewall: {str(e)}")
            raise
    
    @app.on_event("shutdown")
    async def shutdown_event():
        if firewall:
            firewall.shutdown()
    
    @app.get("/")
    async def root():
        """Root endpoint with basic information"""
        if not firewall:
            raise HTTPException(status_code=503, detail="Firewall not initialized")
        
        return {
            "service": "Adaptive Firewall",
            "status": "running",
            "version": "1.0.0"
        }
    
    @app.get("/status")
    async def get_status():
        """Get firewall status"""
        if not firewall:
            raise HTTPException(status_code=503, detail="Firewall not initialized")
        
        return firewall.get_firewall_status()
    
    @app.post("/api/v1/check")
    async def check_traffic(request: Request):
        """
        Check if traffic should be allowed
        
        Request body should be a JSON object with traffic data.
        Example:
        {
            "source_ip": "192.168.1.100",
            "destination_ip": "10.0.0.1",
            "method": "GET",
            "endpoint": "/api/patient/123",
            "packet_size": 1024,
            "status_code": 200,
            "timestamp": "2023-01-01T12:00:00Z"
        }
        """
        if not firewall:
            raise HTTPException(status_code=503, detail="Firewall not initialized")
        
        try:
            data = await request.json()
            result = firewall.process_traffic(data)
            return result
            
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON")
        except Exception as e:
            logger.error(f"Error processing request: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/api/v1/blocked_ips")
    async def get_blocked_ips():
        """Get list of currently blocked IPs"""
        if not firewall:
            raise HTTPException(status_code=503, detail="Firewall not initialized")
        
        return {
            "blocked_ips": [
                {"ip": ip, "until": str(expires), "reason": reason}
                for ip, (expires, reason) in firewall.blocked_ips.items()
            ]
        }
    
    @app.post("/api/v1/block_ip/{ip}")
    async def block_ip(ip: str, reason: str = "Manual block"):
        """Manually block an IP address"""
        if not firewall:
            raise HTTPException(status_code=503, detail="Firewall not initialized")
        
        try:
            firewall._block_ip(ip, reason)
            return {"status": "success", "message": f"Blocked IP {ip}"}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    
    @app.post("/api/v1/unblock_ip/{ip}")
    async def unblock_ip(ip: str):
        """Manually unblock an IP address"""
        if not firewall:
            raise HTTPException(status_code=503, detail="Firewall not initialized")
        
        try:
            firewall._unblock_ip(ip)
            return {"status": "success", "message": f"Unblocked IP {ip}"}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    
    # Run the server
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        workers=1
    )
    
    server = uvicorn.Server(config)
    
    # Handle graceful shutdown
    def handle_shutdown(signum, frame):
        logger.info("Received shutdown signal")
        if firewall:
            firewall.shutdown()
        raise SystemExit(0)
    
    import signal
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)
    
    # Start the server
    try:
        logger.info(f"Starting Adaptive Firewall server on {host}:{port}")
        server.run()
    except Exception as e:
        logger.error(f"Server error: {str(e)}")
        if firewall:
            firewall.shutdown()
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Adaptive Firewall for Healthcare Systems")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                       help="Host to bind the server to")
    parser.add_argument("--port", type=int, default=8080,
                       help="Port to run the server on")
    
    args = parser.parse_args()
    
    # Run the firewall server
    run_firewall_server(host=args.host, port=args.port)
