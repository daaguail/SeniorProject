import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CLEAN_DATASET_DIR = os.path.join(BASE_DIR, "dataset_clean")

# Class names
CLASSES = ["Bug", "Dubas", "Healthy", "Honey"]

# Image parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
VAL_SPLIT = 0.2
