import os
import time
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection
from dotenv import load_dotenv
import pandas as pd
import numpy as np
from collections import deque, defaultdict

# Load environment variables
load_dotenv()

# Constants
DEFAULT_CONFIG = {
    "anomaly_window_minutes": 5,  # Time window for anomaly detection
    "high_risk_threshold": 0.9,   # Threshold for high-risk anomalies
    "alert_cooldown_minutes": 30, # Cooldown period for alerts
    "metrics_interval_seconds": 60, # How often to calculate metrics
    "retention_days": 30,         # How long to keep metrics data
    "max_log_entries": 10000,     # Maximum number of log entries to process at once
}

# MongoDB setup
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "firewall_db")

class FirewallMonitor:
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the Firewall Monitor.
        
        Args:
            config (dict, optional): Configuration dictionary. Defaults to DEFAULT_CONFIG.
        """
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.running = False
        self.client = None
        self.db = None
        self._init_database()
        
        # State for rate limiting and cooldowns
        self.last_alert_time = {}
        self.alert_counts = defaultdict(int)
        
        # Initialize metrics
        self.metrics = {
            "total_requests": 0,
            "blocked_requests": 0,
            "allowed_requests": 0,
            "anomalies_detected": 0,
            "anomaly_rate": 0.0,
            "block_rate": 0.0,
            "top_blocked_ips": [],
            "top_anomalous_ips": [],
            "request_rate": 0.0,  # requests per second
            "last_updated": None
        }
        
        # Start background tasks
        self._start_background_tasks()
        
        logger.info(f"Firewall Monitor initialized with config: {self.config}")
    
    def _init_database(self):
        """Initialize MongoDB connection and collections"""
        try:
            self.client = MongoClient(MONGODB_URI)
            self.db = self.client[DB_NAME]
            
            # Create collections if they don't exist
            collections = self.db.list_collection_names()
            
            if 'monitoring_metrics' not in collections:
                self.db.create_collection('monitoring_metrics')
                # Create TTL index for metrics retention
                self.db.monitoring_metrics.create_index(
                    [("timestamp", 1)],
                    expireAfterSeconds=self.config["retention_days"] * 24 * 3600
                )
            
            if 'alerts' not in collections:
                self.db.create_collection('alerts')
                self.db.alerts.create_index([("timestamp", -1)])
                self.db.alerts.create_index([("resolved", 1)])
            
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {str(e)}")
            raise
    
    def _start_background_tasks(self):
        """Start background tasks for monitoring"""
        self.running = True
        
        # Start metrics collection thread
        self.metrics_thread = threading.Thread(target=self._metrics_collection_loop, daemon=True)
        self.metrics_thread.start()
        
        # Start alert processing thread
        self.alert_thread = threading.Thread(target=self._alert_processing_loop, daemon=True)
        self.alert_thread.start()
        
        logger.info("Background tasks started")
    
    def _metrics_collection_loop(self):
        """Background task to collect and calculate metrics"""
        while self.running:
            try:
                self._calculate_metrics()
                time.sleep(self.config["metrics_interval_seconds"])
            except Exception as e:
                logger.error(f"Error in metrics collection: {str(e)}")
                time.sleep(60)  # Sleep longer on error
    
    def _alert_processing_loop(self):
        """Background task to process alerts"""
        while self.running:
            try:
                self._check_for_alerts()
                time.sleep(30)  # Check for alerts every 30 seconds
            except Exception as e:
                logger.error(f"Error in alert processing: {str(e)}")
                time.sleep(60)  # Sleep longer on error
    
    def _calculate_metrics(self):
        """Calculate and store monitoring metrics"""
        try:
            now = datetime.utcnow()
            time_window = now - timedelta(minutes=5)  # Look at last 5 minutes of data
            
            # Get traffic logs from network_traffic collection
            logs = list(self.db.network_traffic.find(
                {"timestamp": {"$gte": time_window.isoformat()}},
                {"_id": 0, "source_ip": 1, "is_anomaly": 1, "status_code": 1, "timestamp": 1}
            ).sort("timestamp", -1).limit(self.config["max_log_entries"]))
            
            if not logs:
                logger.debug("No traffic logs found for metrics calculation")
                return
            
            # Convert to DataFrame for easier analysis
            df = pd.DataFrame(logs)
            
            # Convert timestamp strings to datetime objects
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Calculate basic metrics
            total_requests = len(df)
            # Consider status code 4xx/5xx as blocked
            blocked_requests = len(df[df["status_code"].astype(str).str.startswith(('4', '5'))]) if "status_code" in df.columns else 0
            allowed_requests = total_requests - blocked_requests
            anomalies_detected = df["is_anomaly"].sum() if "is_anomaly" in df.columns else 0
            
            # Calculate rates
            anomaly_rate = anomalies_detected / total_requests if total_requests > 0 else 0
            block_rate = blocked_requests / total_requests if total_requests > 0 else 0
            
            # Calculate request rate (requests per second)
            if len(df) > 1:
                time_span = (df["timestamp"].max() - df["timestamp"].min()).total_seconds()
                request_rate = total_requests / time_span if time_span > 0 else 0
            else:
                request_rate = 0
            
            # Get top blocked IPs (considering 4xx/5xx as blocked)
            top_blocked_ips = []
            if "source_ip" in df.columns and "status_code" in df.columns:
                blocked_ips = df[df["status_code"].astype(str).str.startswith(('4', '5'))]["source_ip"].value_counts()
                top_blocked_ips = [{"ip": ip, "count": int(count)} 
                                 for ip, count in blocked_ips.head(10).items()]
            
            # Get top anomalous IPs
            top_anomalous_ips = []
            if "source_ip" in df.columns and "is_anomaly" in df.columns:
                anomalous_ips = df[df["is_anomaly"] == True]["source_ip"].value_counts()
                top_anomalous_ips = [{"ip": ip, "count": int(count)} 
                                   for ip, count in anomalous_ips.head(10).items()]
            
            # Update metrics
            self.metrics = {
                "total_requests": int(total_requests),
                "blocked_requests": int(blocked_requests),
                "allowed_requests": int(allowed_requests),
                "anomalies_detected": int(anomalies_detected),
                "anomaly_rate": float(anomaly_rate),
                "block_rate": float(block_rate),
                "top_blocked_ips": top_blocked_ips,
                "top_anomalous_ips": top_anomalous_ips,
                "request_rate": float(request_rate),
                "last_updated": now
            }
            
            # Save metrics to database
            metrics_doc = {
                "timestamp": now,
                "metrics": self.metrics
            }
            self.db.monitoring_metrics.insert_one(metrics_doc)
            
            logger.debug(f"Updated metrics: {json.dumps(self.metrics, default=str)}")
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
            raise
    
    def _check_for_alerts(self):
        """Check for conditions that should trigger alerts"""
        try:
            now = datetime.utcnow()
            
            # Check for high anomaly rate
            if self.metrics["anomaly_rate"] > 0.3:  # 30% anomaly rate is high
                self._create_alert(
                    "high_anomaly_rate",
                    f"High anomaly rate detected: {self.metrics['anomaly_rate']:.1%}",
                    severity="high",
                    details={
                        "anomaly_rate": self.metrics["anomaly_rate"],
                        "anomalies_detected": self.metrics["anomalies_detected"],
                        "total_requests": self.metrics["total_requests"]
                    }
                )
            
            # Check for high block rate
            if self.metrics["block_rate"] > 0.5:  # 50% block rate is high
                self._create_alert(
                    "high_block_rate",
                    f"High block rate detected: {self.metrics['block_rate']:.1%}",
                    severity="high",
                    details={
                        "block_rate": self.metrics["block_rate"],
                        "blocked_requests": self.metrics["blocked_requests"],
                        "total_requests": self.metrics["total_requests"]
                    }
                )
            
            # Check for excessive request rate
            if self.metrics["request_rate"] > 100:  # More than 100 requests per second
                self._create_alert(
                    "high_request_rate",
                    f"High request rate detected: {self.metrics['request_rate']:.1f} req/s",
                    severity="medium",
                    details={
                        "request_rate": self.metrics["request_rate"],
                        "total_requests": self.metrics["total_requests"]
                    }
                )
            
            # Check for repeated anomalies from the same IP
            for ip_info in self.metrics["top_anomalous_ips"]:
                ip = ip_info["ip"]
                count = ip_info["count"]
                
                if count > 10:  # More than 10 anomalies from the same IP
                    self._create_alert(
                        "repeated_anomalies",
                        f"Repeated anomalies from IP {ip}: {count} anomalies detected",
                        severity="medium",
                        details={
                            "ip": ip,
                            "anomaly_count": count,
                            "time_window_minutes": 5
                        }
                    )
            
            # Check for repeated blocks for the same IP
            for ip_info in self.metrics["top_blocked_ips"]:
                ip = ip_info["ip"]
                count = ip_info["count"]
                
                if count > 5:  # More than 5 blocks for the same IP
                    self._create_alert(
                        "repeated_blocks",
                        f"Repeated blocks for IP {ip}: {count} blocks in the last 5 minutes",
                        severity="high",
                        details={
                            "ip": ip,
                            "block_count": count,
                            "time_window_minutes": 5
                        }
                    )
            
        except Exception as e:
            logger.error(f"Error checking for alerts: {str(e)}")
            raise
    
    def _create_alert(self, alert_type: str, message: str, severity: str = "medium", 
                     details: Optional[Dict] = None):
        """
        Create a new alert if not in cooldown.
        
        Args:
            alert_type (str): Type of alert (e.g., 'high_anomaly_rate')
            message (str): Human-readable alert message
            severity (str): Alert severity ('low', 'medium', 'high', 'critical')
            details (dict, optional): Additional alert details
        """
        try:
            now = datetime.utcnow()
            alert_key = f"{alert_type}:{message}"
            
            # Check cooldown
            last_alert_time = self.last_alert_time.get(alert_key)
            if last_alert_time and (now - last_alert_time).total_seconds() < self.config["alert_cooldown_minutes"] * 60:
                logger.debug(f"Alert in cooldown: {message}")
                return
            
            # Check if similar alert already exists and is unresolved
            existing_alert = self.db.alerts.find_one({
                "alert_type": alert_type,
                "resolved": False,
                "message": message
            })
            
            if existing_alert:
                # Update existing alert
                self.db.alerts.update_one(
                    {"_id": existing_alert["_id"]},
                    {
                        "$set": {
                            "last_updated": now,
                            "count": existing_alert.get("count", 1) + 1
                        }
                    }
                )
                logger.debug(f"Updated existing alert: {message}")
            else:
                # Create new alert
                alert = {
                    "timestamp": now,
                    "last_updated": now,
                    "alert_type": alert_type,
                    "message": message,
                    "severity": severity,
                    "details": details or {},
                    "resolved": False,
                    "count": 1
                }
                
                self.db.alerts.insert_one(alert)
                logger.warning(f"New alert created: {message}")
                
                # Notify administrators (in a real system, this would send an email, SMS, etc.)
                self._notify_administrators(alert)
            
            # Update last alert time
            self.last_alert_time[alert_key] = now
            
        except Exception as e:
            logger.error(f"Error creating alert: {str(e)}")
    
    def _notify_administrators(self, alert: Dict):
        """
        Notify administrators about a new alert.
        In a real system, this would send an email, SMS, or other notification.
        
        Args:
            alert (dict): Alert details
        """
        try:
            # In a real implementation, this would send an actual notification
            logger.info(f"[NOTIFICATION] {alert['severity'].upper()}: {alert['message']}")
            
            # For demo purposes, we'll just log the notification
            notification = {
                "timestamp": datetime.utcnow(),
                "alert_id": str(alert.get("_id", "unknown")),
                "alert_type": alert.get("alert_type", "unknown"),
                "message": alert.get("message", ""),
                "severity": alert.get("severity", "medium"),
                "delivered": True,
                "delivery_method": "console"
            }
            
            # Store notification in database
            if "notifications" not in self.db.list_collection_names():
                self.db.create_collection("notifications")
            
            self.db.notifications.insert_one(notification)
            
        except Exception as e:
            logger.error(f"Error sending notification: {str(e)}")
    
    def get_metrics(self, time_window_minutes: int = 5) -> Dict:
        """
        Get current metrics.
        
        Args:
            time_window_minutes (int): Time window for metrics in minutes
            
        Returns:
            dict: Current metrics
        """
        # If metrics are fresh, return cached version
        if self.metrics["last_updated"] and \
           (datetime.utcnow() - self.metrics["last_updated"]) < timedelta(minutes=1):
            return self.metrics
        
        # Otherwise, calculate fresh metrics
        self._calculate_metrics()
        return self.metrics
    
    def get_alerts(self, resolved: bool = False, limit: int = 100) -> List[Dict]:
        """
        Get alerts from the database.
        
        Args:
            resolved (bool): Whether to include resolved alerts
            limit (int): Maximum number of alerts to return
            
        Returns:
            list: List of alerts
        """
        try:
            query = {"resolved": resolved} if not resolved else {}
            alerts = list(self.db.alerts
                         .find(query, {"_id": 0})
                         .sort("last_updated", -1)
                         .limit(limit))
            
            return alerts
            
        except Exception as e:
            logger.error(f"Error getting alerts: {str(e)}")
            return []
    
    def resolve_alert(self, alert_id: str, resolution_notes: str = ""):
        """
        Mark an alert as resolved.
        
        Args:
            alert_id (str): ID of the alert to resolve
            resolution_notes (str, optional): Notes about the resolution
        """
        try:
            self.db.alerts.update_one(
                {"_id": alert_id},
                {
                    "$set": {
                        "resolved": True,
                        "resolved_at": datetime.utcnow(),
                        "resolution_notes": resolution_notes
                    }
                }
            )
            logger.info(f"Resolved alert {alert_id}")
            
        except Exception as e:
            logger.error(f"Error resolving alert {alert_id}: {str(e)}")
            raise
    
    def shutdown(self):
        """Shut down the monitor and clean up resources"""
        logger.info("Shutting down Firewall Monitor...")
        self.running = False
        
        # Wait for background threads to finish
        if hasattr(self, 'metrics_thread'):
            self.metrics_thread.join(timeout=5)
        
        if hasattr(self, 'alert_thread'):
            self.alert_thread.join(timeout=5)
        
        # Close database connection
        if self.client:
            self.client.close()
        
        logger.info("Firewall Monitor has been shut down")


def run_monitor_server(host: str = "0.0.0.0", port: int = 8081):
    """Run the monitor as a REST API server"""
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
    
    app = FastAPI(
        title="Firewall Monitor API",
        description="Monitoring and alerting for the Adaptive Firewall",
        version="1.0.0"
    )
    
    # Enable CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Initialize monitor
    monitor = None
    
    @app.on_event("startup")
    async def startup_event():
        nonlocal monitor
        try:
            monitor = FirewallMonitor()
            logger.info("Firewall Monitor started successfully")
        except Exception as e:
            logger.error(f"Failed to start monitor: {str(e)}")
            raise
    
    @app.on_event("shutdown")
    async def shutdown_event():
        if monitor:
            monitor.shutdown()
    
    @app.get("/")
    async def root():
        """Root endpoint with basic information"""
        if not monitor:
            raise HTTPException(status_code=503, detail="Monitor not initialized")
        
        return {
            "service": "Firewall Monitor",
            "status": "running",
            "version": "1.0.0"
        }
    
    @app.get("/api/v1/metrics")
    async def get_metrics(
        time_window: int = Query(5, description="Time window in minutes", ge=1, le=60)
    ):
        """Get current metrics"""
        if not monitor:
            raise HTTPException(status_code=503, detail="Monitor not initialized")
        
        try:
            return monitor.get_metrics(time_window_minutes=time_window)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/api/v1/alerts")
    async def get_alerts(
        resolved: bool = Query(False, description="Include resolved alerts"),
        limit: int = Query(100, description="Maximum number of alerts to return", ge=1, le=1000)
    ):
        """Get alerts"""
        if not monitor:
            raise HTTPException(status_code=503, detail="Monitor not initialized")
        
        try:
            return monitor.get_alerts(resolved=resolved, limit=limit)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/api/v1/alerts/{alert_id}/resolve")
    async def resolve_alert(
        alert_id: str,
        resolution_notes: str = ""
    ):
        """Mark an alert as resolved"""
        if not monitor:
            raise HTTPException(status_code=503, detail="Monitor not initialized")
        
        try:
            monitor.resolve_alert(alert_id, resolution_notes)
            return {"status": "success", "message": f"Alert {alert_id} resolved"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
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
        if monitor:
            monitor.shutdown()
        raise SystemExit(0)
    
    import signal
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)
    
    # Start the server
    try:
        logger.info(f"Starting Firewall Monitor server on {host}:{port}")
        server.run()
    except Exception as e:
        logger.error(f"Server error: {str(e)}")
        if monitor:
            monitor.shutdown()
        raise


if __name__ == "__main__":
    import argparse
    import threading
    
    parser = argparse.ArgumentParser(description="Firewall Monitor for Adaptive Firewall")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                       help="Host to bind the server to")
    parser.add_argument("--port", type=int, default=8081,
                       help="Port to run the server on")
    
    args = parser.parse_args()
    
    # Run the monitor server
    run_monitor_server(host=args.host, port=args.port)
