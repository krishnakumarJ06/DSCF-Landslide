"""
evaluate.py

DBSANet Evaluation Script

Evaluates the trained DSCF-LDNet model on the test dataset.

Features
--------
✔ Load trained model
✔ Load test dataset
✔ GPU / CPU evaluation
✔ Compute Dice Score
✔ Compute IoU
✔ Compute Precision
✔ Compute Recall
✔ Compute F1 Score
✔ Compute Pixel Accuracy
✔ Save evaluation report

"""
import os
import csv
import torch
import logging
import numpy as np

from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

import config

from dataset import LandslideDataset
from models.dscf_ldnet import DSCFLDNet

# Logger

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s : %(message)s"
)

logger = logging.getLogger(__name__)

# Evaluator

class Evaluator:

    """
    DSCF-LDNet Evaluator
    """

    def __init__(self):

        logger.info("=" * 70)
        logger.info("Initializing Evaluator...")
        logger.info("=" * 70)

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        logger.info(f"Device : {self.device}")

        self.threshold = config.MASK_THRESHOLD

        self.model = None

        self.dataset = None

        self.dataloader = None

        self.output_dir = Path(config.EVALUATION_DIR)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            f"Evaluation folder : {self.output_dir}"
        )
# Load Trained Model

    def load_model(
        self,
        checkpoint_path=None,
    ):
        """
        Load trained DSCF-LDNet model.
        """

        if checkpoint_path is None:

            checkpoint_path = os.path.join(
                config.MODEL_DIR,
                "best_model.pth",
            )

        if not os.path.exists(checkpoint_path):

            raise FileNotFoundError(
                f"Checkpoint not found:\n{checkpoint_path}"
            )

        logger.info("=" * 70)
        logger.info("Loading trained model...")
        logger.info("=" * 70)

        # Build Model

        self.model = DSCFLDNet(
            in_channels=config.INPUT_CHANNELS,
            base_channels=config.BASE_FILTERS,
            lstm_hidden=config.LSTM_HIDDEN,
            lstm_layers=config.LSTM_LAYERS,
            fusion_channels=config.FUSION_CHANNELS,
            dropout=config.DROPOUT,
        ).to(self.device)

        # Load Checkpoint

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        # Load Weights

        if isinstance(checkpoint, dict):

            if "model_state_dict" in checkpoint:

                self.model.load_state_dict(
                    checkpoint["model_state_dict"]
                )

            elif "state_dict" in checkpoint:

                self.model.load_state_dict(
                    checkpoint["state_dict"]
                )

            else:

                self.model.load_state_dict(
                    checkpoint
                )

        else:

            self.model.load_state_dict(
                checkpoint
            )

        self.model.eval()

        logger.info(
            "Model loaded successfully."
        )

        logger.info(
            f"Checkpoint : {checkpoint_path}"
        )

        total_params = sum(
            p.numel()
            for p in self.model.parameters()
        )

        logger.info(
            f"Total Parameters : {total_params:,}"
        )
# Build Test Dataset

    def build_dataset(self):
        """
        Build test dataset.
        """

        logger.info("=" * 70)
        logger.info("Building Test Dataset...")
        logger.info("=" * 70)

        self.dataset = LandslideDataset(
            mode="test",
            validation_split=config.VALIDATION_SPLIT,
            test_split=config.TEST_SPLIT,
            seed=config.SEED,
            balance_train=False,
            augment_landslide=False,
        )

        logger.info(
            f"Test Samples : {len(self.dataset)}"
        )

# Build DataLoader

    def build_dataloader(self):
        """
        Build evaluation dataloader.
        """

        logger.info("=" * 70)
        logger.info("Building Test DataLoader...")
        logger.info("=" * 70)

        self.dataloader = DataLoader(
            dataset=self.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )

        logger.info(
            "Test DataLoader created successfully."
        )

        logger.info(
            f"Total Batches : {len(self.dataloader)}"
        )

        # Verify one batch

        sample = next(iter(self.dataloader))

        logger.info(
            f"Image Shape : {tuple(sample['image'].shape)}"
        )

        logger.info(
            f"Mask Shape : {tuple(sample['mask'].shape)}"
        )

        logger.info(
            f"Image dtype : {sample['image'].dtype}"
        )

        logger.info(
            f"Mask dtype : {sample['mask'].dtype}"
        )

        logger.info("=" * 70)
        logger.info("Test DataLoader verification passed.")
        logger.info("=" * 70)
# Evaluate Model

    @torch.no_grad()
    def evaluate(self):
        """
        Evaluate the model using dataset-level confusion-matrix metrics.

        TP/FP/FN/TN are accumulated over every pixel in the complete test
        set before the final metrics are calculated.
        """

        logger.info("=" * 70)
        logger.info("Starting Model Evaluation...")
        logger.info("=" * 70)

        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_tn = 0

        progress_bar = tqdm(
            self.dataloader,
            desc="Evaluating",
            ncols=100,
        )

        for batch in progress_bar:

            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            outputs = self.model(images)

            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            probabilities = torch.sigmoid(outputs)
            predictions = (probabilities >= self.threshold).float()

            prediction = predictions.view(-1).bool()
            ground_truth = masks.view(-1).bool()

            total_tp += int((prediction & ground_truth).sum().item())
            total_fp += int((prediction & ~ground_truth).sum().item())
            total_fn += int((~prediction & ground_truth).sum().item())
            total_tn += int((~prediction & ~ground_truth).sum().item())

            tp = total_tp
            fp = total_fp
            fn = total_fn

            dice_den = 2 * tp + fp + fn
            iou_den = tp + fp + fn

            running_dice = (
                2.0 * tp / dice_den if dice_den > 0 else 1.0
            )
            running_iou = (
                tp / iou_den if iou_den > 0 else 1.0
            )

            progress_bar.set_postfix(
                Dice=f"{running_dice:.4f}",
                IoU=f"{running_iou:.4f}",
            )

        tp = total_tp
        fp = total_fp
        fn = total_fn
        tn = total_tn

        dice_den = 2 * tp + fp + fn
        iou_den = tp + fp + fn
        precision_den = tp + fp
        recall_den = tp + fn
        total_pixels = tp + tn + fp + fn

        dice = 2.0 * tp / dice_den if dice_den > 0 else 1.0
        iou = tp / iou_den if iou_den > 0 else 1.0
        precision = tp / precision_den if precision_den > 0 else 1.0
        recall = tp / recall_den if recall_den > 0 else 1.0

        # For binary segmentation, F1 is identical to Dice when calculated
        # from the same aggregate TP/FP/FN counts.
        f1 = 2.0 * tp / dice_den if dice_den > 0 else 1.0

        pixel_accuracy = (
            (tp + tn) / total_pixels
            if total_pixels > 0
            else 1.0
        )

        self.results = {
            "Dice": float(dice),
            "IoU": float(iou),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1-Score": float(f1),
            "Pixel Accuracy": float(pixel_accuracy),
        }

        self.confusion_matrix = {
            "True Positive (TP)": tp,
            "False Positive (FP)": fp,
            "False Negative (FN)": fn,
            "True Negative (TN)": tn,
        }

        logger.info("=" * 70)
        logger.info("Evaluation Completed")
        logger.info("=" * 70)
        logger.info(
            f"TP : {tp:,} | FP : {fp:,} | FN : {fn:,} | TN : {tn:,}"
        )

        for metric, value in self.results.items():
            logger.info(f"{metric:<20}: {value:.6f}")

    def save_results(self):
        """
        Save evaluation results to CSV and TXT files.
        """

        logger.info("=" * 70)
        logger.info("Saving Evaluation Results...")
        logger.info("=" * 70)

        # CSV File

        csv_path = self.output_dir / "results.csv"

        with open(
            csv_path,
            "w",
            newline="",
        ) as file:

            writer = csv.writer(file)

            writer.writerow(
                [
                    "Metric",
                    "Value",
                ]
            )

            for metric, value in self.results.items():

                writer.writerow(
                    [
                        metric,
                        f"{value:.6f}",
                    ]
                )

            writer.writerow([])
            writer.writerow(["Confusion Matrix", "Count"])

            for metric, value in self.confusion_matrix.items():
                writer.writerow([metric, value])

        # TXT Report

        report_path = self.output_dir / "report.txt"

        with open(
            report_path,
            "w",
        ) as file:

            file.write("=" * 70 + "\n")
            file.write("DBSANet Evaluation Report\n")
            file.write("=" * 70 + "\n\n")

            for metric, value in self.results.items():

                file.write(
                    f"{metric:<20}: {value:.6f}\n"
                )

            file.write("\n")
            file.write("Confusion Matrix\n")
            file.write("-" * 70 + "\n")

            for metric, value in self.confusion_matrix.items():
                file.write(f"{metric:<20}: {value:,}\n")

            file.write("\n")
            file.write("=" * 70 + "\n")

        # Print Summary

        logger.info("=" * 70)
        logger.info("Evaluation Summary")
        logger.info("=" * 70)

        for metric, value in self.results.items():

            logger.info(
                f"{metric:<20}: {value:.6f}"
            )

        logger.info("-" * 70)
        for metric, value in self.confusion_matrix.items():
            logger.info(f"{metric:<20}: {value:,}")

        logger.info("=" * 70)

        logger.info(
            f"CSV Report : {csv_path}"
        )

        logger.info(
            f"TXT Report : {report_path}"
        )
# Run Evaluation

    def run(
        self,
        checkpoint_path=None,
    ):
        """
        Complete evaluation pipeline.
        """

        logger.info("=" * 70)
        logger.info("DSCF-LDNet Evaluation")
        logger.info("=" * 70)

        # Load Model

        self.load_model(
            checkpoint_path=checkpoint_path,
        )

        # Build Dataset

        self.build_dataset()

        # Build DataLoader

        self.build_dataloader()

        # Evaluate

        self.evaluate()

        # Save Results

        self.save_results()

        logger.info("=" * 70)
        logger.info("Evaluation Finished Successfully")
        logger.info("=" * 70)
# Main

def main():
    """
    Main function.
    """

    logger.info("=" * 70)
    logger.info("Starting DSCF-LDNet Evaluation")
    logger.info("=" * 70)

    evaluator = Evaluator()

    evaluator.run()

# Entry Point

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        logger.info("")
        logger.info("Evaluation interrupted by user.")

    except Exception as error:

        logger.exception(error)

    finally:

        logger.info("=" * 70)
        logger.info("Evaluation Completed")
        logger.info("=" * 70)

        

