#!/usr/bin/env python3
import time
import random
import subprocess
from datetime import datetime

def generate_traffic():
    """Generate traffic with random intervals"""
    while True:
        try:
            # Generate between 10-30 normal requests and 1-5 anomalous ones
            normal = random.randint(10, 30)
            anomaly = random.randint(1, 5)
            
            print(f"\n[{datetime.now()}] Generating {normal} normal and {anomaly} anomalous requests...")
            
            # Run the traffic generator
            cmd = ["python3", "data_collection/generate_traffic.py", 
                   "--normal", str(normal), 
                   "--anomaly", str(anomaly)]
            
            result = subprocess.run(cmd, cwd="/Users/tanishaagarwal/Desktop/projects/cloud-security/adaptive-firewall", 
                                  capture_output=True, text=True)
            
            if result.returncode == 0:
                print("Successfully generated traffic")
            else:
                print(f"Error generating traffic: {result.stderr}")
            
            # Wait for 5-15 seconds before next batch
            wait_time = random.randint(5, 15)
            print(f"Waiting for {wait_time} seconds...")
            time.sleep(wait_time)
            
        except KeyboardInterrupt:
            print("\nStopping traffic generation...")
            break
        except Exception as e:
            print(f"Error: {str(e)}")
            time.sleep(5)  # Wait before retrying

if __name__ == "__main__":
    print("Starting continuous traffic generation. Press Ctrl+C to stop.")
    generate_traffic()
