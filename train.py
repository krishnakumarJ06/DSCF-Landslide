"""
train.py

Training Pipeline for DSCF-LDNet

Project : DBSANet - Landslide Segmentation

"""

import os
import time
import random
import logging
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

# Project Imports

import config

from dataset import LandslideDataset

from models.dscf_ldnet import DSCFLDNet

from loss import DiceBCELoss

from metrics import (
    DiceScore,
    IoUScore,
    PixelAccuracy,
    Precision,
    Recall,
    F1Score,
    MetricTracker,
)

# Logger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("DSCF_LDNet")

# Random Seed

def set_seed(seed: int) -> None:
    """
    Make experiments reproducible.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False

    torch.backends.cudnn.benchmark = True

# Trainer

class Trainer:
    """
    Complete training pipeline for DSCF-LDNet.
    """

    def __init__(self):

        logger.info("=" * 70)
        logger.info("Initializing Trainer...")
        logger.info("=" * 70)

        # Reproducibility

        set_seed(config.SEED)

# Device

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info(
            f"Device : {self.device}"
        )

# AMP

        self.amp_enabled = (
            self.device.type == "cuda"
        )

        logger.info(
            f"Mixed Precision : {self.amp_enabled}"
        )

        # Runtime Variables

        self.current_epoch = 0

        self.best_dice = 0.0

        self.best_loss = float("inf")

        self.history = []

        # Dataset

        self.train_dataset = None

        self.validation_dataset = None

        self.train_loader = None

        self.validation_loader = None

        # Model

        self.model = None

        # Loss

        self.criterion = None

        # Optimizer

        self.optimizer = None

        # Scheduler

        self.scheduler = None

        # Metrics

        self.dice = None
        self.iou = None
        self.pixel_accuracy = None
        self.precision = None
        self.recall = None
        self.f1 = None

        # AMP GradScaler

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.amp_enabled,
        )

        # TensorBoard

        Path(config.LOG_DIR).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.writer = SummaryWriter(
            log_dir=config.LOG_DIR,
        )

        # Required Directories

        Path(config.MODEL_DIR).mkdir(
            parents=True,
            exist_ok=True,
        )

        Path(config.OUTPUT_DIR).mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            "Trainer initialized successfully."
        )
    # Dataset

    def build_datasets(self):
        """
        Build training and validation datasets.
        """

        logger.info("=" * 70)
        logger.info("Building datasets...")
        logger.info("=" * 70)

        logger.info(f"Experiment Name      : {config.EXPERIMENT_NAME}")
        logger.info(f"Training Balancing   : {config.BALANCE_TRAIN}")
        logger.info(f"Landslide Augmentation: {config.AUGMENT_LANDSLIDE}")

        self.train_dataset = LandslideDataset(
            mode="train",
            balance_train=config.BALANCE_TRAIN,
            augment_landslide=config.AUGMENT_LANDSLIDE,
            validation_split=config.VALIDATION_SPLIT,
            test_split=config.TEST_SPLIT,
            seed=config.SEED,
        )

        self.validation_dataset = LandslideDataset(
            mode="validation",
            balance_train=False,
            augment_landslide=False,
            validation_split=config.VALIDATION_SPLIT,
            test_split=config.TEST_SPLIT,
            seed=config.SEED,
        )

        logger.info(
            f"Training Samples   : {len(self.train_dataset)}"
        )

        logger.info(
            f"Validation Samples : {len(self.validation_dataset)}"
        )

    # DataLoader

    def build_dataloaders(self):
        """
        Build training and validation DataLoaders.
        """

        logger.info("Building dataloaders...")

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
            drop_last=True,
        )

        self.validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
            drop_last=False,
        )

        logger.info(
            "Dataloaders created successfully."
        )

    # Verify DataLoader

    def verify_dataloader(self):
        """
        Verify one training batch.
        """

        logger.info("Verifying dataloader...")

        batch = next(iter(self.train_loader))

        if isinstance(batch, dict):

            images = batch["image"]

            masks = batch["mask"]

        else:

            images, masks = batch

        logger.info(
            f"Image Shape : {tuple(images.shape)}"
        )

        logger.info(
            f"Mask Shape  : {tuple(masks.shape)}"
        )

        if images.ndim != 4:
            raise ValueError(
                f"Expected image tensor with 4 dimensions, "
                f"got {images.ndim}"
            )

        if masks.ndim != 4:
            raise ValueError(
                f"Expected mask tensor with 4 dimensions, "
                f"got {masks.ndim}"
            )

        if images.shape[1] != config.INPUT_CHANNELS:
            raise ValueError(
                f"Expected {config.INPUT_CHANNELS} input channels, "
                f"got {images.shape[1]}"
            )

        if masks.shape[1] != config.OUTPUT_CHANNELS:
            raise ValueError(
                f"Expected {config.OUTPUT_CHANNELS} mask channel, "
                f"got {masks.shape[1]}"
            )

        logger.info(
            "DataLoader verification passed."
        )

    # Dataset Statistics

    def dataset_statistics(self):

        logger.info("=" * 70)
        logger.info("Dataset Statistics")
        logger.info("=" * 70)

        logger.info(
            f"Training Samples   : {len(self.train_dataset)}"
        )

        logger.info(
            f"Validation Samples : {len(self.validation_dataset)}"
        )

        logger.info(
            f"Batch Size         : {config.BATCH_SIZE}"
        )

        logger.info(
            f"Workers            : {config.NUM_WORKERS}"
        )

        logger.info(
            f"Image Size         : {config.IMAGE_SIZE}"
        )

        logger.info(
            f"Input Channels     : {config.INPUT_CHANNELS}"
        )

        logger.info(
            f"Output Channels    : {config.OUTPUT_CHANNELS}"
        )

    # Inspect Batch

    def inspect_batch(self):

        logger.info(
            "Inspecting one training batch..."
        )

        batch = next(
            iter(self.train_loader)
        )

        if isinstance(batch, dict):

            image = batch["image"]

            mask = batch["mask"]

        else:

            image, mask = batch

        logger.info(
            f"Image Shape : {tuple(image.shape)}"
        )

        logger.info(
            f"Mask Shape  : {tuple(mask.shape)}"
        )

        logger.info(
            f"Image dtype : {image.dtype}"
        )

        logger.info(
            f"Mask dtype  : {mask.dtype}"
        )

        logger.info(
            f"Image Min   : {image.min().item():.4f}"
        )

        logger.info(
            f"Image Max   : {image.max().item():.4f}"
        )

        logger.info(
            f"Mask Min    : {mask.min().item():.4f}"
        )

        logger.info(
            f"Mask Max    : {mask.max().item():.4f}"
        )

    # Initialize Dataset

    def initialize_dataset(self):

        self.build_datasets()

        self.build_dataloaders()

        self.verify_dataloader()

        self.dataset_statistics()

        self.inspect_batch()

        logger.info(
            "Dataset initialization completed."
        )
    # Model

    def build_model(self):
        """
        Build DSCF-LDNet.
        """

        logger.info("=" * 70)
        logger.info("Building DSCF-LDNet...")
        logger.info("=" * 70)

        self.model = DSCFLDNet(
            in_channels=config.INPUT_CHANNELS,
            base_channels=config.BASE_FILTERS,
            lstm_hidden=config.LSTM_HIDDEN,
            lstm_layers=config.LSTM_LAYERS,
            fusion_channels=config.FUSION_CHANNELS,
            dropout=config.DROPOUT,
        ).to(
            self.device
        )

        total_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

        logger.info(
            f"Total Parameters      : {total_parameters:,}"
        )

        logger.info(
            f"Trainable Parameters  : {trainable_parameters:,}"
        )

        logger.info(
            "Model created successfully."
        )

    # Loss

    def build_loss(self):
        """
        Build Dice + BCE loss using config values.
        """

        logger.info(
            "Building loss function..."
        )

        self.criterion = DiceBCELoss(
            dice_weight=config.DICE_WEIGHT,
            bce_weight=config.BCE_WEIGHT,
        )

        logger.info(
            f"Dice Weight : {config.DICE_WEIGHT}"
        )

        logger.info(
            f"BCE Weight  : {config.BCE_WEIGHT}"
        )

        logger.info(
            "Loss function initialized."
        )

    # Metrics

    def build_metrics(self):

        logger.info(
            "Initializing metrics..."
        )

        self.dice = DiceScore(
            threshold=config.MASK_THRESHOLD
        )

        self.iou = IoUScore(
            threshold=config.MASK_THRESHOLD
        )

        self.pixel_accuracy = PixelAccuracy(
            threshold=config.MASK_THRESHOLD
        )

        self.precision = Precision(
            threshold=config.MASK_THRESHOLD
        )

        self.recall = Recall(
            threshold=config.MASK_THRESHOLD
        )

        self.f1 = F1Score(
            threshold=config.MASK_THRESHOLD
        )

        logger.info(
            f"Mask Threshold : {config.MASK_THRESHOLD}"
        )

        logger.info(
            "Metrics initialized."
        )

    # Optimizer

    def build_optimizer(self):

        logger.info(
            "Building optimizer..."
        )

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )

        logger.info(
            f"Learning Rate : {config.LEARNING_RATE}"
        )

        logger.info(
            f"Weight Decay  : {config.WEIGHT_DECAY}"
        )

    # Scheduler

    def build_scheduler(self):

        logger.info(
            "Building scheduler..."
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
        )

        logger.info(
            "Scheduler initialized."
        )

    # Initialize Training

    def initialize_training(self):

        self.initialize_dataset()

        self.build_model()

        self.build_loss()

        self.build_metrics()

        self.build_optimizer()

        self.build_scheduler()

        logger.info("=" * 70)
        logger.info(
            "Training initialization completed."
        )
        logger.info("=" * 70)
    # Save Checkpoint

    def save_checkpoint(
        self,
        epoch: int,
        best: bool = False,
    ):
        """
        Save the complete training state.

        The checkpoint contains:
        - Current epoch
        - Model parameters
        - Optimizer state
        - Scheduler state
        - AMP scaler state
        - Best Dice score
        - Best validation loss
        - Training history
        """

        checkpoint = {
            # Training state

            "epoch": epoch,

            # Model

            "model_state_dict":
                self.model.state_dict(),

            # Optimizer

            "optimizer_state_dict":
                self.optimizer.state_dict(),

            # Learning-rate scheduler

            "scheduler_state_dict":
                self.scheduler.state_dict(),

            # Mixed Precision

            "scaler_state_dict":
                self.scaler.state_dict(),

            # Best validation results

            "best_dice":
                self.best_dice,

            "best_loss":
                self.best_loss,

            # Training history

            "history":
                self.history,

            # Important configuration

            "config": {
                "image_size":
                    config.IMAGE_SIZE,

                "input_channels":
                    config.INPUT_CHANNELS,

                "output_channels":
                    config.OUTPUT_CHANNELS,

                "batch_size":
                    config.BATCH_SIZE,

                "learning_rate":
                    config.LEARNING_RATE,

                "weight_decay":
                    config.WEIGHT_DECAY,

                "dice_weight":
                    config.DICE_WEIGHT,

                "bce_weight":
                    config.BCE_WEIGHT,

                "mask_threshold":
                    config.MASK_THRESHOLD,

                "experiment_name":
                    config.EXPERIMENT_NAME,

                "balance_train":
                    config.BALANCE_TRAIN,

                "augment_landslide":
                    config.AUGMENT_LANDSLIDE,

                "enable_early_stopping":
                    config.ENABLE_EARLY_STOPPING,
            },
        }

        # Latest checkpoint

        latest_path = config.LATEST_MODEL_PATH

        torch.save(
            checkpoint,
            latest_path,
        )

        # Best checkpoint

        if best:

            best_path = config.BEST_MODEL_PATH

            torch.save(
                checkpoint,
                best_path,
            )

            logger.info(
                f"Best model saved: {best_path}"
            )

        logger.info(
            f"Latest checkpoint saved: {latest_path}"
        )

    # Load Checkpoint

    def load_checkpoint(
        self,
        checkpoint_path,
    ):
        """
        Load a complete training checkpoint and resume training.
        """

        logger.info("=" * 70)
        logger.info("Loading checkpoint...")
        logger.info("=" * 70)

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            logger.warning(
                f"Checkpoint not found: {checkpoint_path}"
            )
            logger.warning(
                "Starting training from epoch 1."
            )
            return False

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        # Check checkpoint configuration

        saved_config = checkpoint.get("config", {})

        if saved_config:

            if saved_config.get("image_size") != config.IMAGE_SIZE:
                raise ValueError(
                    "Checkpoint image size does not match current configuration."
                )

            if saved_config.get("input_channels") != config.INPUT_CHANNELS:
                raise ValueError(
                    "Checkpoint input channels do not match current configuration."
                )

            if saved_config.get("output_channels") != config.OUTPUT_CHANNELS:
                raise ValueError(
                    "Checkpoint output channels do not match current configuration."
                )

        # Model

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Optimizer

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        # Scheduler

        self.scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        # AMP Scaler

        if "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(
                checkpoint["scaler_state_dict"]
            )

        # Best Metrics

        self.best_dice = checkpoint.get(
            "best_dice",
            0.0,
        )

        self.best_loss = checkpoint.get(
            "best_loss",
            float("inf"),
        )

        # Epoch

        self.current_epoch = checkpoint.get(
            "epoch",
            0,
        )

        # History

        self.history = checkpoint.get(
            "history",
            [],
        )

        logger.info(
            "Checkpoint loaded successfully."
        )

        logger.info(
            f"Resume Epoch : {self.current_epoch}"
        )

        logger.info(
            f"Next Epoch   : {self.current_epoch + 1}"
        )

        logger.info(
            f"Best Dice    : {self.best_dice:.4f}"
        )

        logger.info(
            f"Best Loss    : {self.best_loss:.4f}"
        )

        return True
    # Train One Epoch

    def train_one_epoch(
        self,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Train the model for one complete epoch.

        Steps:
            1. Load batch
            2. Move data to device
            3. Forward pass
            4. Calculate loss
            5. Backpropagation
            6. Gradient clipping
            7. Optimizer update
            8. Calculate metrics
            9. Update TensorBoard
        """

        # Training Mode

        self.model.train()

        # Metric Tracker

        tracker = MetricTracker(
            "loss",
            "dice",
            "iou",
            "pixel_accuracy",
            "precision",
            "recall",
            "f1",
        )

        # Progress Bar

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch [{epoch}/{config.EPOCHS}]",
            leave=False,
        )

        # Iterate Through Training Batches

        for batch_index, batch in enumerate(
            progress_bar
        ):

            # Get Images and Masks

            if isinstance(batch, dict):

                images = batch["image"]

                masks = batch["mask"]

            else:

                images, masks = batch

            # Move Data to Device

            images = images.to(
                self.device,
                non_blocking=True,
            )

            masks = masks.to(
                self.device,
                non_blocking=True,
            )

            # Clear Previous Gradients

            self.optimizer.zero_grad(
                set_to_none=True
            )

            # Forward Pass

            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=self.amp_enabled,
            ):

                outputs = self.model(
                    images
                )

                # Handle Different Model Output Formats

                if isinstance(
                    outputs,
                    tuple,
                ):

                    predictions = outputs[0]

                else:

                    predictions = outputs

                # Calculate Loss

                loss = self.criterion(
                    predictions,
                    masks,
                )

            # Backward Pass

            self.scaler.scale(
                loss
            ).backward()

            # Unscale Gradients

            self.scaler.unscale_(
                self.optimizer
            )

            # Gradient Clipping

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0,
            )

            # Optimizer Step

            self.scaler.step(
                self.optimizer
            )

            self.scaler.update()

            # Calculate Metrics

            with torch.no_grad():

                dice = self.dice(
                    predictions,
                    masks,
                )

                iou = self.iou(
                    predictions,
                    masks,
                )

                pixel_accuracy = self.pixel_accuracy(
                    predictions,
                    masks,
                )

                precision = self.precision(
                    predictions,
                    masks,
                )

                recall = self.recall(
                    predictions,
                    masks,
                )

                f1 = self.f1(
                    predictions,
                    masks,
                )

            # Update Metric Tracker

            tracker.update(
                loss=loss.item(),

                dice=dice.item(),

                iou=iou.item(),

                pixel_accuracy=pixel_accuracy.item(),

                precision=precision.item(),

                recall=recall.item(),

                f1=f1.item(),
            )

            # TensorBoard

            global_step = (
                (epoch - 1)
                * len(self.train_loader)
                + batch_index
            )

            self.writer.add_scalar(
                "Train/Loss",
                loss.item(),
                global_step,
            )

            self.writer.add_scalar(
                "Train/Dice",
                dice.item(),
                global_step,
            )

            self.writer.add_scalar(
                "Train/IoU",
                iou.item(),
                global_step,
            )

            # Progress Bar

            progress_bar.set_postfix(
                {
                    "Loss":
                        f"{tracker['loss']:.4f}",

                    "Dice":
                        f"{tracker['dice']:.4f}",

                    "IoU":
                        f"{tracker['iou']:.4f}",
                }
            )

        # Epoch Results

        epoch_metrics = tracker.results()

        logger.info(
            f"Epoch {epoch}"
            f" | Loss {epoch_metrics['loss']:.4f}"
            f" | Dice {epoch_metrics['dice']:.4f}"
            f" | IoU {epoch_metrics['iou']:.4f}"
        )

        return epoch_metrics
    # Validation One Epoch

    def validate_one_epoch(
        self,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Validate the model for one complete epoch.

        Validation does NOT:
        - Calculate gradients
        - Update model weights
        - Update optimizer

        It only:
        - Runs inference
        - Calculates validation loss
        - Calculates validation metrics
        - Records TensorBoard values
        """

        # Evaluation Mode

        self.model.eval()

        # Metric Tracker

        tracker = MetricTracker(
            "loss",
            "dice",
            "iou",
            "pixel_accuracy",
            "precision",
            "recall",
            "f1",
        )

        # Progress Bar

        progress_bar = tqdm(
            self.validation_loader,
            desc=f"Validation [{epoch}/{config.EPOCHS}]",
            leave=False,
        )

        # Disable Gradient Calculation

        with torch.no_grad():

            # Validation Batches

            for batch_index, batch in enumerate(
                progress_bar
            ):

                # Get Images and Masks

                if isinstance(batch, dict):

                    images = batch["image"]

                    masks = batch["mask"]

                else:

                    images, masks = batch

                # Move Data to Device

                images = images.to(
                    self.device,
                    non_blocking=True,
                )

                masks = masks.to(
                    self.device,
                    non_blocking=True,
                )

                # Forward Pass

                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=self.amp_enabled,
                ):

                    outputs = self.model(
                        images
                    )

                    # Handle Model Output

                    if isinstance(
                        outputs,
                        tuple,
                    ):

                        predictions = outputs[0]

                    else:

                        predictions = outputs

                    # Validation Loss

                    loss = self.criterion(
                        predictions,
                        masks,
                    )

                # Calculate Metrics

                dice = self.dice(
                    predictions,
                    masks,
                )

                iou = self.iou(
                    predictions,
                    masks,
                )

                pixel_accuracy = self.pixel_accuracy(
                    predictions,
                    masks,
                )

                precision = self.precision(
                    predictions,
                    masks,
                )

                recall = self.recall(
                    predictions,
                    masks,
                )

                f1 = self.f1(
                    predictions,
                    masks,
                )

                # Update Metric Tracker

                tracker.update(
                    loss=loss.item(),

                    dice=dice.item(),

                    iou=iou.item(),

                    pixel_accuracy=pixel_accuracy.item(),

                    precision=precision.item(),

                    recall=recall.item(),

                    f1=f1.item(),
                )

                # TensorBoard

                global_step = (
                    (epoch - 1)
                    * len(self.validation_loader)
                    + batch_index
                )

                self.writer.add_scalar(
                    "Validation/Loss",
                    loss.item(),
                    global_step,
                )

                self.writer.add_scalar(
                    "Validation/Dice",
                    dice.item(),
                    global_step,
                )

                self.writer.add_scalar(
                    "Validation/IoU",
                    iou.item(),
                    global_step,
                )

                # Progress Bar

                progress_bar.set_postfix(
                    {
                        "Loss":
                            f"{tracker['loss']:.4f}",

                        "Dice":
                            f"{tracker['dice']:.4f}",

                        "IoU":
                            f"{tracker['iou']:.4f}",
                    }
                )

        # Validation Results

        epoch_metrics = tracker.results()

        logger.info(
            f"Validation {epoch}"
            f" | Loss {epoch_metrics['loss']:.4f}"
            f" | Dice {epoch_metrics['dice']:.4f}"
            f" | IoU {epoch_metrics['iou']:.4f}"
        )

        return epoch_metrics
    # Training Loop

    def fit(self):
        """
        Complete DSCF-LDNet training loop.

        Flow:

            Initialize training
                    ↓
              Training epoch
                    ↓
             Validation epoch
                    ↓
              Scheduler step
                    ↓
             Save checkpoint
                    ↓
            Check best Dice
                    ↓
             Early stopping
                    ↓
                Next epoch
        """

        logger.info("=" * 70)

        logger.info(
            "Starting DSCF-LDNet Training"
        )

        logger.info("=" * 70)

        # Initialize Complete Training Pipeline

        self.initialize_training()

        # Early Stopping Counter

        patience_counter = 0

        # Starting Epoch
        #
        # For a fresh training run:
        #
        #     current_epoch = 0
        #     start_epoch = 1
        #
        # If resume() is used:
        #
        #     current_epoch = last saved epoch
        #     start_epoch = last epoch + 1
        #

        # Resume Training

        if config.RESUME_TRAINING:

            checkpoint_loaded = self.load_checkpoint(
                config.LATEST_MODEL_PATH
            )

            if checkpoint_loaded:

                start_epoch = self.current_epoch + 1

                logger.info(
                    f"Resuming training from epoch {start_epoch}"
                )

            else:

                start_epoch = 1

                logger.info(
                    "No checkpoint loaded. Starting from epoch 1."
                )

        else:

            start_epoch = 1

            logger.info(
                "Resume training disabled. Starting from epoch 1."
            )

        # Check if training is already completed

        if start_epoch > config.EPOCHS:

            logger.info(
                "Training already completed."
            )

            logger.info(
                f"Last Epoch : {self.current_epoch}"
            )

            logger.info(
                f"Best Dice  : {self.best_dice:.4f}"
            )

            return
    
        # Epoch Loop

        for epoch in range(
            start_epoch,
            config.EPOCHS + 1,
        ):

            self.current_epoch = epoch

            logger.info("")

            logger.info(
                "-" * 70
            )

            logger.info(
                f"Epoch {epoch}/{config.EPOCHS}"
            )

            logger.info(
                "-" * 70
            )

            # Training

            train_metrics = self.train_one_epoch(
                epoch
            )

            # Validation

            validation_metrics = self.validate_one_epoch(
                epoch
            )

            # Extract Validation Metrics

            current_dice = validation_metrics[
                "dice"
            ]

            current_loss = validation_metrics[
                "loss"
            ]

            current_iou = validation_metrics[
                "iou"
            ]

            # Learning Rate Scheduler
            #
            # ReduceLROnPlateau is configured with:
            #
            #     mode="max"
            #
            # Therefore, higher Dice is better.
            #
            # We pass validation Dice to the scheduler.
            #

            self.scheduler.step(
                current_dice
            )

            # Save Training History

            epoch_record = {
                "epoch": epoch,

                "train": train_metrics,

                "validation": validation_metrics,
            }

            self.history.append(
                epoch_record
            )

            # TensorBoard - Epoch Metrics

            self.writer.add_scalar(
                "Epoch/Train_Loss",
                train_metrics["loss"],
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Train_Dice",
                train_metrics["dice"],
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Train_IoU",
                train_metrics["iou"],
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_Loss",
                current_loss,
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_Dice",
                current_dice,
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_IoU",
                current_iou,
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_Pixel_Accuracy",
                validation_metrics["pixel_accuracy"],
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_Precision",
                validation_metrics["precision"],
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_Recall",
                validation_metrics["recall"],
                epoch,
            )

            self.writer.add_scalar(
                "Epoch/Validation_F1",
                validation_metrics["f1"],
                epoch,
            )

            self.writer.add_scalar(
                "Learning_Rate",
                self.optimizer.param_groups[0]["lr"],
                epoch,
            )

            # Check for Best Model

            if current_dice > self.best_dice:

                # New Best Dice

                self.best_dice = current_dice

                self.best_loss = current_loss

                # Reset Early Stopping Counter

                patience_counter = 0

                # Save Best + Latest Checkpoint

                self.save_checkpoint(
                    epoch,
                    best=True,
                )

                logger.info(
                    f"Best Dice Improved : "
                    f"{self.best_dice:.4f}"
                )

            else:

                # No Improvement

                patience_counter += 1

                # Save Latest Checkpoint

                self.save_checkpoint(
                    epoch,
                    best=False,
                )

                logger.info(
                    f"No Improvement "
                    f"({patience_counter}/"
                    f"{config.EARLY_STOPPING_PATIENCE})"
                )

            # Epoch Summary

            logger.info("")

            logger.info(
                f"Train Loss      : "
                f"{train_metrics['loss']:.4f}"
            )

            logger.info(
                f"Validation Loss : "
                f"{current_loss:.4f}"
            )

            logger.info(
                f"Validation Dice : "
                f"{current_dice:.4f}"
            )

            logger.info(
                f"Validation IoU  : "
                f"{current_iou:.4f}"
            )

            logger.info(
                f"Pixel Accuracy  : "
                f"{validation_metrics['pixel_accuracy']:.4f}"
            )

            logger.info(
                f"Precision       : "
                f"{validation_metrics['precision']:.4f}"
            )

            logger.info(
                f"Recall          : "
                f"{validation_metrics['recall']:.4f}"
            )

            logger.info(
                f"F1-Score        : "
                f"{validation_metrics['f1']:.4f}"
            )

            logger.info(
                f"Learning Rate   : "
                f"{self.optimizer.param_groups[0]['lr']:.7f}"
            )

            # Early Stopping

            if (
                config.ENABLE_EARLY_STOPPING
                and patience_counter >= config.EARLY_STOPPING_PATIENCE
            ):

                logger.info("")

                logger.info(
                    "Early stopping triggered."
                )

                break

        # Training Finished

        logger.info("=" * 70)

        logger.info(
            "Training Finished"
        )

        logger.info(
            f"Best Dice : "
            f"{self.best_dice:.4f}"
        )

        logger.info("=" * 70)
if __name__ == "__main__":
    trainer = Trainer()
    trainer.fit()