"""
config.py

Central Configuration for DBSANet / DSCF-LDNet
Landslide Segmentation Project

Project : DBSANet - Landslide Segmentation

This file contains all configuration parameters used by:

    - dataset.py
    - model
    - train.py
    - loss.py
    - metrics.py
    - evaluate.py
    - Streamlit application

Keep project-wide settings here so that other files do not contain
hard-coded paths or training values.
"""

import os
import random

import numpy as np
import torch

# 1. PROJECT ROOT

ROOT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# EXPERIMENT 4 — PROPOSED MODEL + BALANCING + AUGMENTATION
# This experiment uses isolated output folders so prior baseline/proposed runs
# and their checkpoints/evaluation results remain untouched.
EXPERIMENT_NAME = "proposed_balanced_aug"
EXPERIMENT_ROOT = os.path.join(ROOT_DIR, "experiments", EXPERIMENT_NAME)

BALANCE_TRAIN = True
AUGMENT_LANDSLIDE = True

# Run the full configured epoch count for this experiment.
RESUME_TRAINING = True
ENABLE_EARLY_STOPPING = False

# 2. DATASET PATHS

DATASET_DIR = os.path.join(
    ROOT_DIR,
    "dataset",
)

LANDSLIDE_DIR = os.path.join(
    DATASET_DIR,
    "landslide",
)

NON_LANDSLIDE_DIR = os.path.join(
    DATASET_DIR,
    "non-landslide",
)

# 3. LANDSLIDE DATA

LANDSLIDE_IMAGE_DIR = os.path.join(
    LANDSLIDE_DIR,
    "image",
)

LANDSLIDE_DEM_DIR = os.path.join(
    LANDSLIDE_DIR,
    "dem",
)

LANDSLIDE_MASK_DIR = os.path.join(
    LANDSLIDE_DIR,
    "mask",
)

LANDSLIDE_POLYGON_DIR = os.path.join(
    LANDSLIDE_DIR,
    "polygon_coordinate",
)

# 4. NON-LANDSLIDE DATA

NON_LANDSLIDE_IMAGE_DIR = os.path.join(
    NON_LANDSLIDE_DIR,
    "image",
)

NON_LANDSLIDE_DEM_DIR = os.path.join(
    NON_LANDSLIDE_DIR,
    "dem",
)
# Compatibility aliases used by dataset.py
NON_IMAGE_DIR = NON_LANDSLIDE_IMAGE_DIR
NON_DEM_DIR = NON_LANDSLIDE_DEM_DIR

# 5. OUTPUT DIRECTORIES

MODEL_DIR = os.path.join(
    EXPERIMENT_ROOT,
    "saved_model",
)

OUTPUT_DIR = os.path.join(
    EXPERIMENT_ROOT,
    "outputs",
)

LOG_DIR = os.path.join(
    EXPERIMENT_ROOT,
    "logs",
)

EVALUATION_DIR = os.path.join(
    EXPERIMENT_ROOT,
    "evaluation",
)

PREDICTION_DIR = os.path.join(
    EXPERIMENT_ROOT,
    "prediction",
)

# 6. CREATE REQUIRED DIRECTORIES

os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)

os.makedirs(
    LOG_DIR,
    exist_ok=True,
)

os.makedirs(
    EVALUATION_DIR,
    exist_ok=True,
)

os.makedirs(
    PREDICTION_DIR,
    exist_ok=True,
)
# 7. IMAGE AND INPUT SETTINGS

# Target spatial resolution
IMAGE_SIZE = 256

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

# Input channels

# Current dataset:
#
#   RGB = 3 channels
#   DEM = 1 channel
#
#   Total = 4 channels
#
# The dataset.py currently constructs:
#
#   [R, G, B, DEM]
#
# Therefore the model input is currently 4 channels.

RGB_CHANNELS = 3
DEM_CHANNELS = 1

INPUT_CHANNELS = (
    RGB_CHANNELS
    + DEM_CHANNELS
)

# Output channels

# Binary landslide segmentation:
#
#   0 → Non-landslide
#   1 → Landslide
#
# Therefore the model produces one output channel.

OUTPUT_CHANNELS = 1

# Expected tensor shapes

EXPECTED_IMAGE_SHAPE = (
    INPUT_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
)

EXPECTED_MASK_SHAPE = (
    OUTPUT_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
)
# 8. TRAINING SETTINGS
# Training Resume

# RESUME_TRAINING is defined in the Experiment 4 settings above.

# Number of training epochs

EPOCHS = 200

# Batch size

# Number of samples processed together in one iteration.

BATCH_SIZE = 4

# DataLoader settings

NUM_WORKERS = 4

PIN_MEMORY = True

# Optimizer settings

LEARNING_RATE = 1e-5

WEIGHT_DECAY = 1e-4

# Dataset split

VALIDATION_SPLIT = 0.20

TEST_SPLIT = 0.10

# Random seed

SEED = 42
# 9. DEVICE / GPU SETTINGS

# Use NVIDIA CUDA GPU when available.
# Otherwise, automatically fall back to CPU.

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# GPU / CPU information

USE_CUDA = torch.cuda.is_available()

# Mixed Precision Training

# AMP reduces GPU memory usage and can speed up training on
# compatible NVIDIA GPUs.

USE_AMP = USE_CUDA

# CUDA settings

if USE_CUDA:

    CUDA_DEVICE_INDEX = 0

    torch.cuda.set_device(
        CUDA_DEVICE_INDEX
    )

else:

    CUDA_DEVICE_INDEX = None
# 10. LOSS FUNCTION SETTINGS

# Loss function

# We use a combined Dice + Binary Cross Entropy loss for
# binary landslide segmentation.

LOSS_NAME = "DiceBCELoss"

# Loss weights

# Dice Loss helps the model learn the shape/overlap of the
# landslide region, while BCE provides pixel-level supervision.

DICE_WEIGHT = 0.5

BCE_WEIGHT = 0.5

MASK_THRESHOLD = 0.30
# 11. MODEL ARCHITECTURE SETTINGS

# Base feature channels

BASE_FILTERS = 64

# Encoder

ENCODER_DEPTH = 4

# LSTM branch

# The LSTM branch in our current implementation receives
# 512-dimensional CNN features.

LSTM_INPUT_SIZE = 512

LSTM_HIDDEN = 512

LSTM_LAYERS = 3

FUSION_CHANNELS = 512

# Dropout

DROPOUT = 0.30

# Model input/output

MODEL_INPUT_CHANNELS = INPUT_CHANNELS

MODEL_OUTPUT_CHANNELS = OUTPUT_CHANNELS
# 12. CHECKPOINT SETTINGS

# Early stopping

# Stop training when validation Dice does not improve for
# the specified number of consecutive epochs.

EARLY_STOPPING_PATIENCE = 20

# Checkpoint filenames

# Best model:
# Stores the checkpoint with the highest validation Dice score.

BEST_MODEL_NAME = "best_model.pth"

# Latest model:
# Stores the most recent training checkpoint and can be used
# when resuming interrupted training.

LATEST_MODEL_NAME = "latest_model.pth"

# Checkpoint paths

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    BEST_MODEL_NAME,
)

LATEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    LATEST_MODEL_NAME,
)

# Primary model filename

MODEL_NAME = "dbsanet.pth"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    MODEL_NAME,
)
# RANDOM SEED / REPRODUCIBILITY

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)
    