#!/usr/bin/env python3
"""
Simple main file to start the email monitor.
This script initializes the EmailMonitor and starts monitoring emails.
"""

import os
import sys
import signal
import logging
from pathlib import Path

# # Add the src directory to the Python path
# sys.path.insert(0, str(Path(__file__).parent))

from monitor.email_monitor import EmailMonitor
from core.logger_utils import get_logger

# Configure logging
logger = get_logger(__name__)

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    logger.info(f"Received signal {signum}, shutting down gracefully...")
    sys.exit(0)

def main():
    """Main function to start the email monitor."""
    try:
        # Set up signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        logger.info("Starting Email Monitor...")
        
        # Initialize the email monitor with default paths
        monitor = EmailMonitor(
            model_path="models/email_classifier/best_model",
            credentials_path="config/gmail_credentials.json",
            token_path="config/gmail_token.json"
        )
        
        logger.info("Email Monitor initialized successfully")
        
        # Start monitoring with 5-minute intervals and 0.5 confidence threshold
        logger.info("Starting email monitoring...")
        monitor.start_monitoring(
            interval_seconds=10,  # 10 seconds
            confidence_threshold=0.8
        )
        
    except KeyboardInterrupt:
        logger.info("Email Monitor stopped by user")
    except Exception as e:
        logger.error(f"Error starting Email Monitor: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
