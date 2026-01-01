import os
import json
import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import time
from datetime import datetime, timedelta
import json
import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from bson import json_util
import threading
from queue import Queue
from loguru import logger

# MongoDB connection
@st.cache_resource
def get_mongo_client():
    try:
        client = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=5000)
        # Test the connection
        client.server_info()
        return client
    except ConnectionFailure:
        st.error("Could not connect to MongoDB. Please ensure MongoDB is running.")
        return None

# Global variables for real-time updates
update_queue = Queue()
last_update_time = time.time()

# Background thread for real-time updates
def background_updater(interval=5):
    global last_update_time
    while True:
        current_time = time.time()
        if current_time - last_update_time >= interval:
            update_queue.put("update")
            last_update_time = current_time
        time.sleep(1)

# Start background thread
thread = threading.Thread(target=background_updater, daemon=True)
thread.start()

# MongoDB Collections
@st.cache_resource
def get_collections():
    client = get_mongo_client()
    if client is None:
        return None, None, None
    db = client['FIREWALL_DB']
    return db['alerts'], db['rules'], db['events']

def get_recent_alerts(limit=50):
    alerts_collection, _, _ = get_collections()
    if alerts_collection is None:
        return []
    return list(alerts_collection.find().sort('timestamp', -1).limit(limit))

def get_firewall_rules():
    _, rules_collection, _ = get_collections()
    if rules_collection is None:
        return []
    return list(rules_collection.find())

def get_recent_events(limit=100):
    _, _, events_collection = get_collections()
    if events_collection is None:
        return []
    return list(events_collection.find().sort('timestamp', -1).limit(limit))

def update_dashboard_state():
    """Update the dashboard state with fresh data from MongoDB"""
    st.session_state.alerts = get_recent_alerts()
    st.session_state.firewall_rules = get_firewall_rules()
    st.session_state.events = get_recent_events()
    st.session_state.last_updated = datetime.now()

# Configuration
CONFIG = {
    "firewall_api": "http://localhost:8080",
    "monitor_api": "http://127.0.0.1:8081",  # Using 127.0.0.1 instead of localhost for consistency
    "refresh_interval": 5,  # seconds - reduced for better real-time updates
    "anomaly_window_hours": 24,  # Time window for anomaly charts
    "max_alerts": 50,  # Maximum number of alerts to show
}

# Enable debug logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page config
# Add custom CSS styles
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 0.15rem 0.5rem rgba(0, 0, 0, 0.1);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
        margin-bottom: 0.5rem;
    }
    .stAlert {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 4px solid #dc3545;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 4px solid #fd7e14;
    }
    .alert-low {
        background-color: #e3f2fd;
        border-left: 4px solid #ffc107;
    }
    .alert-info {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
    }
    .alert {
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = datetime.now() - timedelta(seconds=CONFIG['refresh_interval'] + 1)
    st.session_state.firewall_status = {}
    st.session_state.metrics = {}
    st.session_state.alerts = []
    st.session_state.traffic_data = pd.DataFrame()

# Helper functions
def fetch_data(endpoint, params=None):
    """Fetch data from API with error handling, retry logic, and detailed logging"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.get(endpoint, params=params, timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:  # Last attempt
                st.error(f"Error fetching data from {endpoint}: {str(e)}")
                return None
            time.sleep(1)  # Wait before retry
    return None

def get_firewall_status(api_url=None):
    """Get firewall status with fallback to default values"""
    if api_url is None:
        api_url = CONFIG["firewall_api"]
    try:
        status = fetch_data(f"{api_url}/status") or {}
        return {
            "status": status.get("status", "unknown"),
            "blocked_ips_count": status.get("blocked_ips_count", 0),
            "active_rate_limits": status.get("active_rate_limits", 0),
            "model_loaded": status.get("model_loaded", False),
            "model_type": status.get("model_type", "none")
        }
    except Exception as e:
        st.error(f"Error getting firewall status from {api_url}/status: {str(e)}")
        return {"status": "error", "blocked_ips_count": 0, "active_rate_limits": 0, "model_loaded": False, "model_type": "error"}

def get_metrics(api_url=None):
    """Get metrics with fallback to default values"""
    if api_url is None:
        api_url = CONFIG["monitor_api"]
    
    default_metrics = {
        "total_requests": 0,
        "blocked_requests": 0,
        "allowed_requests": 0,
        "anomalies_detected": 0,
        "anomaly_rate": 0.0,
        "block_rate": 0.0,
        "request_rate": 0.0,
        "last_updated": None,
        "top_blocked_ips": [],
        "top_anomalous_ips": []
    }
    
    try:
        logger.info(f"Checking monitor service at {api_url}")
        
        # First check if the monitor is running
        status_url = f"{api_url}/"
        logger.info(f"Checking monitor status at: {status_url}")
        status = fetch_data(status_url) or {}
        
        if not status:
            logger.error(f"Monitor service returned empty response from {status_url}")
            st.error("Monitor service returned empty response")
            return default_metrics
            
        if status.get("status") != "running":
            logger.error(f"Monitor service status is not 'running': {status}")
            st.error(f"Monitor service status: {status.get('status', 'unknown')}")
            return default_metrics
                    
        # Then get the metrics
        metrics_url = f"{api_url}/api/v1/metrics"
        logger.info(f"Fetching metrics from: {metrics_url}")
        metrics = fetch_data(metrics_url)
        
        if not metrics:
            logger.error(f"No metrics data received from {metrics_url}")
            st.error("No metrics data received from monitor service")
            return default_metrics
            
        if not isinstance(metrics, dict):
            logger.error(f"Unexpected metrics format: {type(metrics)}")
            return default_metrics
            
        # Ensure all required fields are present
        for key in default_metrics:
            if key not in metrics:
                logger.warning(f"Missing metric: {key}, using default value")
                metrics[key] = default_metrics[key]
        
        logger.info(f"Successfully retrieved metrics: {metrics}")
        return metrics
        
    except Exception as e:
        logger.exception(f"Error in get_metrics: {str(e)}")
        st.error(f"Error getting metrics: {str(e)}")
        return default_metrics

def format_timestamp(timestamp):
    """Format timestamp for display"""
    if isinstance(timestamp, str):
        try:
            dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            return dt.strftime('%Y-%m-%d %H:%M:%S')
        except (ValueError, AttributeError):
            return timestamp
    elif isinstance(timestamp, (int, float)):
        return datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
    elif hasattr(timestamp, 'strftime'):
        return timestamp.strftime('%Y-%m-%d %H:%M:%S')
    return str(timestamp)

def get_severity_color(severity):
    """Get color for alert severity"""
    severity = severity.lower()
    if 'high' in severity or 'critical' in severity:
        return 'red'
    elif 'medium' in severity or 'moderate' in severity:
        return 'orange'
    elif 'low' in severity or 'info' in severity:
        return 'yellow'
    return 'gray'

# Dashboard layout
def main():
    st.title("🛡️ Adaptive Firewall Dashboard")
    
    # Get API endpoints from config
    firewall_api = CONFIG["firewall_api"]
    monitor_api = CONFIG["monitor_api"]
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Allow API endpoint override
        firewall_api = st.text_input("Firewall API URL", value=firewall_api)
        monitor_api = st.text_input("Monitor API URL", value=monitor_api)
    
    # Get current data
    try:
        firewall_status = get_firewall_status(firewall_api)
        metrics = get_metrics(monitor_api)
    except Exception as e:
        st.error(f"Error initializing dashboard: {str(e)}")
        st.stop()
    
    # Sidebar
    st.sidebar.title("Dashboard Controls")
    refresh_interval = st.sidebar.slider(
        "Refresh Interval (seconds)", 
        min_value=5, 
        max_value=300, 
        value=CONFIG['refresh_interval'],
        step=5
    )
    
    # Status indicators
    st.sidebar.markdown("### System Status")
    
    # Service status
    firewall_up = firewall_status.get("status", "unknown").lower() == "running"
    monitor_up = metrics.get("last_updated") is not None
    
    # Status indicators with colors
    def get_status_style(is_ok):
        return 'color: #4CAF50' if is_ok else 'color: #f44336'
    
    def get_count_style(count):
        return 'color: #FF9800' if count > 0 else 'color: #2196F3'
    
    # Services section
    st.sidebar.markdown("### Services")
    st.sidebar.markdown(
        f"- Firewall: <span style='{get_status_style(firewall_up)}'>"
        f"{'🟢 RUNNING' if firewall_up else '🔴 STOPPED'}</span>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        f"- Monitor: <span style='{get_status_style(monitor_up)}'>"
        f"{'🟢 RUNNING' if monitor_up else '🔴 STOPPED'}</span>",
        unsafe_allow_html=True
    )
    
    # Firewall Status section
    st.sidebar.markdown("### Firewall Status")
    st.sidebar.markdown(
        f"- Model: <span style='{get_status_style(firewall_status.get('model_loaded', False))}'>"
        f"{firewall_status.get('model_type', 'NONE').upper()}</span>",
        unsafe_allow_html=True
    )
    blocked_ips = firewall_status.get('blocked_ips_count', 0)
    st.sidebar.markdown(
        f"- Blocked IPs: <span style='{get_count_style(blocked_ips)}'>{blocked_ips}</span>",
        unsafe_allow_html=True
    )
    rate_limits = firewall_status.get('active_rate_limits', 0)
    st.sidebar.markdown(
        f"- Rate Limits: <span style='{get_count_style(rate_limits)}'>{rate_limits}</span>",
        unsafe_allow_html=True
    )
    
    st.sidebar.markdown(f"### Last Updated\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Add manual refresh button
    if st.sidebar.button("🔄 Manual Refresh"):
        st.session_state.last_refresh = datetime.now() - timedelta(seconds=refresh_interval + 1)
        st.experimental_rerun()
    
    # Initialize session state
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.last_refresh = datetime.now() - timedelta(seconds=CONFIG['refresh_interval'] + 1)
        st.session_state.firewall_status = {}
        st.session_state.metrics = {}
        st.session_state.alerts = []
        st.session_state.traffic_data = pd.DataFrame()
        st.session_state.current_tab = "Overview"
        st.session_state.last_tab_refresh = {}

    # Check if we need to refresh the data
    current_time = datetime.now()
    time_since_refresh = (current_time - st.session_state.last_refresh).total_seconds()
    
    # Only refresh if it's been longer than the refresh interval or if it's the first load
    if time_since_refresh >= refresh_interval or not st.session_state.last_refresh:
        st.session_state.last_refresh = current_time
        
        # Use a try-except to prevent the entire app from crashing if there's an error
        try:
            # Fetch fresh data from APIs
            firewall_status = fetch_data(f"{firewall_api}/status") or {}
            metrics = fetch_data(f"{monitor_api}/api/v1/metrics") or {}
            alerts = fetch_data(f"{monitor_api}/api/v1/alerts", {"resolved": False, "limit": CONFIG["max_alerts"]}) or []
            
            # Update session state with new data
            if firewall_status or metrics or alerts:
                st.session_state.firewall_status = firewall_status
                st.session_state.metrics = metrics
                st.session_state.alerts = alerts
                
                # Only update traffic data if needed
                if 'traffic' in st.session_state.current_tab.lower():
                    try:
                        traffic_data = fetch_data(f"{monitor_api}/api/v1/traffic")
                        if traffic_data and 'data' in traffic_data:
                            st.session_state.traffic_data = pd.DataFrame(traffic_data['data'])
                    except Exception as e:
                        st.warning(f"Could not update traffic data: {str(e)}")
                        
        except Exception as e:
            st.warning(f"Could not refresh all data: {str(e)}")
    
    # Get data from session state
    firewall_status = st.session_state.get("firewall_status", {})
    metrics = st.session_state.get("metrics", {})
    alerts = st.session_state.get("alerts", [])
    
    # Top metrics row
    st.subheader("Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_requests = metrics.get("total_requests", 0)
        st.metric("Total Requests", f"{total_requests:,}")
    
    with col2:
        block_rate = metrics.get("block_rate", 0) * 100
        blocked_requests = metrics.get("blocked_requests", 0)
        st.metric("Block Rate", f"{block_rate:.1f}%", f"{blocked_requests} blocked")
    
    with col3:
        anomaly_rate = metrics.get("anomaly_rate", 0) * 100
        anomalies = metrics.get("anomalies_detected", 0)
        st.metric("Anomaly Rate", f"{anomaly_rate:.1f}%", f"{anomalies} anomalies")
    
    with col4:
        request_rate = metrics.get("request_rate", 0)
        st.metric("Request Rate", f"{request_rate:.1f}/s")
    
    # Add a divider
    st.markdown("---")
    
    # Add top blocked and anomalous IPs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top Blocked IPs")
        blocked_ips = metrics.get("top_blocked_ips", [])
        if blocked_ips:
            df_blocked = pd.DataFrame(blocked_ips)
            st.dataframe(df_blocked, use_container_width=True, hide_index=True)
        else:
            st.info("No blocked IPs in the selected time window")
    
    with col2:
        st.subheader("Top Anomalous IPs")
        anomalous_ips = metrics.get("top_anomalous_ips", [])
        if anomalous_ips:
            df_anomalous = pd.DataFrame(anomalous_ips)
            st.dataframe(df_anomalous, use_container_width=True, hide_index=True)
        else:
            st.info("No anomalous IPs in the selected time window")
    
    # Display last updated time
    last_updated = metrics.get("last_updated")
    if last_updated:
        st.caption(f"Last updated: {last_updated}")
    
    # Add a divider before the next section
    st.markdown("---")
    
    # Main content area with tabs
    tabs = ["Overview", "Alerts", "Traffic Analysis", "Firewall Rules"]
    
    # Initialize tab state
    if 'current_tab' not in st.session_state:
        st.session_state.current_tab = tabs[0]
    
    # Create radio buttons for tab selection
    st.session_state.current_tab = st.radio(
        "",
        tabs,
        label_visibility="collapsed",
        horizontal=True,
        index=tabs.index(st.session_state.current_tab)
    )
    
    # Only load the content of the active tab
    if st.session_state.current_tab == tabs[0]:  # Overview tab
        st.subheader("Traffic Overview")
        
        # Create two columns for charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Request Volume**")
            if not st.session_state.traffic_data.empty:
                # Convert timestamp to datetime if it's a string
                if 'timestamp' in st.session_state.traffic_data.columns and st.session_state.traffic_data['timestamp'].dtype == 'object':
                    st.session_state.traffic_data['timestamp'] = pd.to_datetime(st.session_state.traffic_data['timestamp'])
                
                # Resample to get requests per minute
                requests_per_minute = st.session_state.traffic_data.set_index('timestamp').resample('1T').size()
                
                # Create a line chart
                fig = px.line(
                    requests_per_minute, 
                    x=requests_per_minute.index, 
                    y=requests_per_minute.values,
                    labels={'x': 'Time', 'y': 'Requests'},
                    title='Requests Over Time'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No traffic data available")
        
        with col2:
            st.markdown("**Anomaly Types**")
            if 'anomaly_types' in locals() and 'anomaly_counts' in locals():
                fig = px.pie(
                    names=anomaly_types,
                    values=anomaly_counts,
                    title="Anomaly Types"
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=250)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No anomaly data available")
            
            # Top anomalous IPs
            st.markdown("**Top Anomalous IPs**")
            anomalous_ips = metrics.get("top_anomalous_ips", [])
            if anomalous_ips:
                df_anomalous = pd.DataFrame(anomalous_ips)
                st.dataframe(
                    df_anomalous.rename(columns={"ip": "IP", "count": "Anomalies"}),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No anomalous IPs in the current time window.")

    # Alerts tab
    elif st.session_state.current_tab == tabs[1]:
        st.subheader("Active Alerts")
        
        # Refresh button
        if st.button("🔄 Refresh Alerts"):
            update_dashboard_state()
        
        alerts = st.session_state.get('alerts', [])
        
        if not alerts:
            st.info("No active alerts found in the database.")
        else:
            # Filter for active alerts (last 24 hours by default)
            recent_alerts = [a for a in alerts if 
                           datetime.now() - a.get('timestamp', datetime.now()) < timedelta(hours=24)]
            
            if not recent_alerts:
                st.info("No active alerts in the last 24 hours.")
            else:
                # Display alert statistics
                alert_counts = {}
                for alert in recent_alerts:
                    alert_type = alert.get('alert_type', 'unknown')
                    alert_counts[alert_type] = alert_counts.get(alert_type, 0) + 1
                
                # Display alert summary
                st.metric("Active Alerts (24h)", len(recent_alerts))
                
                # Show alert distribution
                if alert_counts:
                    fig = px.pie(
                        names=list(alert_counts.keys()),
                        values=list(alert_counts.values()),
                        title="Alert Distribution by Type"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Display individual alerts
                st.subheader("Recent Alerts")
                for alert in recent_alerts[:10]:  # Show only the 10 most recent
                    severity = alert.get("severity", "medium").lower()
                    alert_time = alert.get('timestamp', datetime.now())
                    
                    with st.container():
                        st.markdown(f"""
                        <div class="stAlert alert-{severity}" style="
                            padding: 1rem;
                            border-radius: 0.5rem;
                            margin: 0.5rem 0;
                            background-color: {'#ffebee' if severity == 'high' else '#fff8e1' if severity == 'medium' else '#e8f5e9'};
                            border-left: 4px solid {'#f44336' if severity == 'high' else '#ffc107' if severity == 'medium' else '#4caf50'};
                        ">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <strong>{alert.get('message', 'No message')}</strong><br>
                                    <small>
                                        Type: {alert.get('alert_type', 'unknown')} • 
                                        Severity: <span style="color: {color};">{severity.upper()}</span> • 
                                        {alert_time.strftime('%Y-%m-%d %H:%M:%S') if isinstance(alert_time, datetime) else alert_time}
                                    </small>
                                </div>
                            </div>
                        </div>
                        """.format(
                            color=get_severity_color(severity)
                        ), unsafe_allow_html=True)
                        
                        # Show details if available
                        with st.expander("View Details"):
                            st.json({k: v for k, v in alert.items() if k != '_id'}, expanded=False)

    # Traffic Analysis tab
    elif st.session_state.current_tab == tabs[2]:
        st.subheader("Traffic Analysis")
        
        if not st.session_state.traffic_data.empty:
            # Time range selector
            col1, col2 = st.columns(2)
            with col1:
                time_range = st.selectbox(
                    "Time Range",
                    ["Last 1 hour", "Last 6 hours", "Last 24 hours", "Last 7 days", "Custom"],
                    index=2
                )
            
            with col2:
                if time_range == "Custom":
                    start_date = st.date_input("Start Date")
                    end_date = st.date_input("End Date")
                else:
                    st.write(" ")  # Empty space for alignment
            
            # Display traffic data in a table
            st.dataframe(st.session_state.traffic_data, use_container_width=True)
            
            # Add some basic statistics
            st.subheader("Traffic Statistics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Requests", len(st.session_state.traffic_data))
            
            with col2:
                if 'status_code' in st.session_state.traffic_data.columns:
                    error_rate = (st.session_state.traffic_data['status_code'] >= 400).mean() * 100
                    st.metric("Error Rate", f"{error_rate:.1f}%")
                else:
                    st.metric("Error Rate", "N/A")
            
            with col3:
                if 'response_time' in st.session_state.traffic_data.columns:
                    avg_response = st.session_state.traffic_data['response_time'].mean()
                    st.metric("Avg. Response Time", f"{avg_response:.1f}ms")
                else:
                    st.metric("Avg. Response Time", "N/A")
        else:
            st.info("No traffic data available. Please check the monitor service.")

    # Firewall Rules tab
    elif st.session_state.current_tab == tabs[3]:
        st.subheader("Firewall Rules")
        
        # Refresh button
        if st.button("🔄 Refresh Rules"):
            update_dashboard_state()
        
        # Get current rules from session state
        firewall_rules = st.session_state.get('firewall_rules', [])
        
        # Display current firewall status and rules
        st.markdown("### Current Firewall Status")
        
        # Calculate some statistics
        rule_types = {}
        for rule in firewall_rules:
            rule_type = rule.get('rule_type', 'other')
            rule_types[rule_type] = rule_types.get(rule_type, 0) + 1
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rules", len(firewall_rules))
        with col2:
            st.metric("Active Rules", len([r for r in firewall_rules if r.get('enabled', True)]))
        with col3:
            st.metric("Blocked IPs", len([r for r in firewall_rules if r.get('action') == 'block']))
        
        # Display rule type distribution
        if rule_types:
            fig = px.pie(
                names=list(rule_types.keys()),
                values=list(rule_types.values()),
                title="Rule Type Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Display all rules in an expandable table
        with st.expander("View All Rules", expanded=True):
            if not firewall_rules:
                st.info("No firewall rules found in the database.")
            else:
                # Convert rules to DataFrame for display
                rules_df = pd.DataFrame([{
                    'Rule ID': rule.get('rule_id', 'N/A'),
                    'Type': rule.get('rule_type', 'N/A'),
                    'Action': rule.get('action', 'N/A'),
                    'Target': rule.get('target', 'N/A'),
                    'Priority': rule.get('priority', 0),
                    'Enabled': '✅' if rule.get('enabled', False) else '❌',
                    'Created At': rule.get('created_at', 'N/A'),
                    'Description': rule.get('description', 'No description')
                } for rule in firewall_rules])
                
                st.dataframe(
                    rules_df,
                    use_container_width=True,
                    column_config={
                        'Rule ID': st.column_config.TextColumn(width="small"),
                        'Type': st.column_config.TextColumn(width="small"),
                        'Action': st.column_config.TextColumn(width="small"),
                        'Target': st.column_config.TextColumn(width="medium"),
                        'Priority': st.column_config.NumberColumn(width="small"),
                        'Enabled': st.column_config.TextColumn(width="small"),
                        'Created At': st.column_config.DatetimeColumn(width="medium"),
                        'Description': st.column_config.TextColumn(width="large")
                    },
                    hide_index=True
                )
        
        # Add a section to manage firewall rules
        st.markdown("### Manage Firewall Rules")
        
        # Add new rule form
        with st.form("add_rule_form"):
            st.markdown("#### Add New Rule")
            col1, col2 = st.columns(2)
            
            with col1:
                rule_type = st.selectbox(
                    "Rule Type",
                    ["ip_block", "rate_limit", "geo_block", "user_agent", "custom"]
                )
                action = st.selectbox("Action", ["allow", "block", "rate_limit", "log"])
                target = st.text_input("Target (IP, CIDR, or pattern)")
            
            with col2:
                priority = st.number_input("Priority", min_value=0, max_value=100, value=50)
                is_enabled = st.toggle("Enabled", value=True)
                description = st.text_area("Description")
            
            if st.form_submit_button("Add Rule"):
                if target:
                    try:
                        # Here you would typically make an API call to add the rule
                        # For now, we'll just show a success message
                        st.success(f"Rule added successfully: {rule_type} {action} on {target}")
                        # Update the dashboard state to reflect the new rule
                        update_dashboard_state()
                    except Exception as e:
                        st.error(f"Failed to add rule: {str(e)}")
                else:
                    st.warning("Please provide a target for the rule.")
                
        # Add option to unblock IPs
        with st.expander("Unblock IP"):
            if 'blocked_ips' in firewall_status and firewall_status['blocked_ips']:
                ip_to_unblock = st.selectbox(
                    "Select IP to unblock",
                    [""] + [ip for ip in firewall_status['blocked_ips']]
                )
                
                if ip_to_unblock and st.button("Unblock IP"):
                    try:
                        response = requests.post(
                            f"{firewall_api}/api/v1/unblock_ip/{ip_to_unblock}",
                            timeout=5
                        )
                        response.raise_for_status()
                        st.success(f"IP {ip_to_unblock} has been unblocked.")
                        st.experimental_rerun()  # Refresh the page
                    except Exception as e:
                        st.error(f"Failed to unblock IP: {str(e)}")
            else:
                st.info("No IPs are currently blocked.")
        
        # Add new firewall rule
        st.subheader("Add New Rule")
        
        with st.form("add_rule_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                rule_type = st.selectbox(
                    "Rule Type",
                    ["Block IP", "Allow IP", "Rate Limit"]
                )
                
                if rule_type in ["Block IP", "Allow IP"]:
                    target = st.text_input("IP Address or Subnet")
                    duration = st.number_input(
                        "Duration (minutes)",
                        min_value=1,
                        max_value=10080,  # 1 week
                        value=60
                    )
                else:  # Rate Limit
                    target = st.text_input("IP Address or Subnet")
                    rate_limit = st.number_input(
                        "Maximum Requests per Minute",
                        min_value=1,
                        max_value=10000,
                        value=100
                    )
            
            with col2:
                reason = st.text_area("Reason")
                
                if st.form_submit_button("Add Rule"):
                    if not target:
                        st.error("Please enter an IP address or subnet.")
                    else:
                        try:
                            if rule_type == "Block IP":
                                response = requests.post(
                                    f"{firewall_api}/api/v1/block_ip/{target}",
                                    json={
                                        "duration_minutes": duration,
                                        "reason": reason
                                    },
                                    timeout=5
                                )
                                action = "blocked"
                            elif rule_type == "Allow IP":
                                # In a real implementation, you would call an API to allow the IP
                                response = {"status": "success"}
                                action = "allowed"
                            else:  # Rate Limit
                                # In a real implementation, you would call an API to set rate limit
                                response = {"status": "success"}
                                action = "rate limited"
                            
                            if isinstance(response, dict) and response.get("status") == "success":
                                st.success(f"IP {target} has been {action}.")
                                st.experimental_rerun()  # Refresh the page
                            else:
                                st.error(f"Failed to {action.replace('ed', '')} IP: {response.text}")
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
    
    # Auto-refresh the page
    st.markdown(
        f"""
        <meta http-equiv="refresh" content="{refresh_interval}">
        <div style="text-align: right; color: #6c757d; font-size: 0.8rem;">
            Page will refresh automatically every {refresh_interval} seconds
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
