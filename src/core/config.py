import os
import torch

# Project Architecture Mapping
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Global Constants
RANDOM_SEED = 42
TRAIN_SPLIT = 0.8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# Dataset Logic
RAW_DATA_PATH = os.path.join(DATA_DIR, "Sarcasm_Headlines_Dataset.json")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_sarcasm.csv")

# Model Training Config
# Using DistilBERT for production speed & high accuracy tradeoff
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
EPOCHS = 3
