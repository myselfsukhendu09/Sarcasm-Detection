import os
import requests
import zipfile
from io import BytesIO
import json
from src.core.config import DATA_DIR, RAW_DATA_PATH

def setup():
    """
    Downloads and extracts the Sarcasm News Headlines Dataset.
    Uses a standard public archive to bypass Kaggle auth requirements for the demonstration.
    """
    print("Initiating Dataset Acquisition Sequence...")
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    # Mirror link for Sarcasm Headlines Dataset (V1)
    url = "https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json"
    
    if os.path.exists(RAW_DATA_PATH):
        print(f"[INFO] Raw dataset already exists at {RAW_DATA_PATH}")
        return

    try:
        response = requests.get(url)
        response.raise_for_status()
        
        with open(RAW_DATA_PATH, "wb") as f:
            f.write(response.content)
            
        print(f"[SUCCESS] Dataset synchronized natively at {RAW_DATA_PATH}")
        
    except Exception as e:
        print(f"[ERROR] Failed to fetch dataset: {e}")
        print("Please manually download Sarcasm_Headlines_Dataset.json and place it in the data/ folder.")

if __name__ == "__main__":
    setup()
