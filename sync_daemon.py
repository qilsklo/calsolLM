import time
import sys
import os
import datetime

# Add confluence-llm to sys.path since it contains a hyphen
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "confluence-llm"))
from confluence_ingest import sync_confluence_space

# Add root for gdrive module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from gdrive.gdrive_ingest import sync_drive_changes

POLL_INTERVAL_SECONDS = 30

def start_polling():
    print(f"Starting Unified Sync Daemon. Interval: {POLL_INTERVAL_SECONDS} seconds.")
    print("Press Ctrl+C to stop.")
    
    try:
        while True:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{current_time}] Waking up to poll for changes...")
            
            # Sync Google Drive
            print("--- Checking Google Drive ---")
            sync_drive_changes()
            
            # Sync Confluence (CG Space)
            print("--- Checking Confluence ---")
            sync_confluence_space("CG")
            
            print(f"Sleeping for {POLL_INTERVAL_SECONDS} seconds...")
            time.sleep(POLL_INTERVAL_SECONDS)
            
    except KeyboardInterrupt:
        print("\nUnified Sync Daemon stopped.")

if __name__ == "__main__":
    start_polling()
