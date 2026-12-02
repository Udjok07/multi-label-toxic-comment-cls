import os
import torch

# PROJECT PATH
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoint_baseline")
FINAL_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "checkpoint_epoch_3.pt")

# DATASET PATH
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_toxic_split.csv")
VALIDATION_DATA_PATH = os.path.join(DATA_DIR, "validation_toxic_split.csv")
TEST_DATA_PATH = os.path.join(DATA_DIR, "toxic_test.csv")

# MODEL CONFIGURATION
MODEL_NAME = "distilroberta-base"
MAX_LENGTH = 257
NUM_LABELS = 6
LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]
TEXT_COLUMN = "comment_text"

# TRAINING CONFIGURATION
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
EPOCHS = 3
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42

# INFERENCE CONFIGURATION
THRESHOLD = 0.5

# DEVICE
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)