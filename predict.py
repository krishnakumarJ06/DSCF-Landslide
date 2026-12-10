"""
predict.py

DBSANet Prediction Script

Predicts Landslide Segmentation using a trained DSCF-LDNet model.

Features
--------
✔ Load trained model
✔ GPU / CPU inference
✔ RGB + DEM input
✔ Generate binary mask
✔ Generate probability map
✔ Overlay prediction
✔ Save outputs

"""

import os
import cv2
import torch
import logging
import numpy as np

from pathlib import Path

import config

from models.dscf_ldnet import DSCFLDNet
from dataset import LandslideDataset, _load_rgb, _load_dem

# Logger

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s : %(message)s"
)

logger = logging.getLogger(__name__)

# Predictor Class

class Predictor:

    """
    DSCF-LDNet Predictor
    """

    def __init__(self):

        logger.info("=" * 70)
        logger.info("Initializing Predictor...")
        logger.info("=" * 70)

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        logger.info(f"Device : {self.device}")

        self.image_size = config.IMAGE_SIZE

        self.threshold = config.MASK_THRESHOLD

        self.model = None

        self.output_dir = Path(config.PREDICTION_DIR)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        logger.info(
            "Prediction folder ready."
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

        # Create Model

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
        )

        # Load Model Weights

        if "model_state_dict" in checkpoint:

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        else:

            self.model.load_state_dict(
                checkpoint
            )

        self.model.eval()

        logger.info("Model loaded successfully.")
        logger.info(f"Checkpoint : {checkpoint_path}")

# Load RGB Image

    def load_rgb_image(
        self,
        image_path: str,
    ) -> np.ndarray:
        """
        Load RGB image.
        """

        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR,
        )

        if image is None:

            raise RuntimeError(
                f"Unable to read image:\n{image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        image = cv2.resize(
            image,
            (
                self.image_size,
                self.image_size,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        image = image.astype(np.float32) / 255.0

        return image

# Load DEM Image

    def load_dem(
        self,
        dem_path: str,
    ) -> np.ndarray:
        """
        Load DEM image.
        """

        dem = cv2.imread(
            dem_path,
            cv2.IMREAD_UNCHANGED,
        )

        if dem is None:

            raise RuntimeError(
                f"Unable to read DEM:\n{dem_path}"
            )

        if len(dem.shape) == 3:

            dem = cv2.cvtColor(
                dem,
                cv2.COLOR_BGR2GRAY,
            )

        dem = cv2.resize(
            dem,
            (
                self.image_size,
                self.image_size,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        dem = dem.astype(np.float32)

        minimum = np.min(dem)

        maximum = np.max(dem)

        if maximum - minimum > 1e-6:

            dem = (dem - minimum) / (maximum - minimum)

        else:

            dem = np.zeros_like(dem)

        return dem.astype(np.float32)

# Prepare Input Tensor

    def prepare_input(
        self,
        image_path: str,
        dem_path: str,
    ) -> torch.Tensor:
        """
        Build 4-channel tensor.

        RGB + DEM
        """

        # Reuse the exact preprocessing helpers used by training/evaluation.
        # This keeps RGB resize/interpolation and DEM normalization consistent.
        rgb_tensor = _load_rgb(
            Path(image_path),
            image_size=self.image_size,
        )
        dem_tensor = _load_dem(
            Path(dem_path),
            image_size=self.image_size,
        )

        image = torch.cat(
            (rgb_tensor, dem_tensor),
            dim=0,
        ).unsqueeze(0).to(self.device)

        return image
# Predict

    @torch.no_grad()
    def predict(
        self,
        image_path: str,
        dem_path: str,
    ):
        """
        Predict landslide segmentation mask.

        Returns
        -------
        probability_map : ndarray
            Float values in range [0,1]

        binary_mask : ndarray
            Binary segmentation mask
        """

        if self.model is None:

            raise RuntimeError(
                "Model is not loaded. Call load_model() first."
            )

        logger.info("=" * 70)
        logger.info("Running inference...")
        logger.info("=" * 70)

        # Prepare Input

        image = self.prepare_input(
            image_path,
            dem_path,
        )

        # Forward Pass

        prediction = self.model(image)

        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]

        # Apply Sigmoid

        probability = torch.sigmoid(
            prediction
        )

        probability = probability.squeeze()

        probability = probability.cpu().numpy()

        # Binary Mask

        binary_mask = (
            probability >= self.threshold
        ).astype(np.uint8)

        logger.info(
            f"Prediction completed."
        )

        logger.info(
            f"Probability Shape : {probability.shape}"
        )

        logger.info(
            f"Binary Mask Shape : {binary_mask.shape}"
        )

        return probability, binary_mask
# Save Results

    def save_results(
        self,
        image_path: str,
        probability_map: np.ndarray,
        binary_mask: np.ndarray,
        ground_truth: np.ndarray = None,
        sample_id: str = "sample",
    ):
        """
        Save prediction visualization results.

        Saved files:
            original.png
            probability_map.png
            ground_truth.png       (when ground truth is supplied)
            predicted_mask.png
            overlay.png
        """

        logger.info("=" * 70)
        logger.info(f"Saving prediction results for: {sample_id}")
        logger.info("=" * 70)

        sample_dir = self.output_dir / "test_visualizations" / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        original = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR,
        )

        if original is None:
            raise RuntimeError(
                f"Unable to read image:\n{image_path}"
            )

        original = cv2.cvtColor(
            original,
            cv2.COLOR_BGR2RGB,
        )

        original = cv2.resize(
            original,
            (
                self.image_size,
                self.image_size,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

        probability_uint8 = (
            np.clip(probability_map, 0.0, 1.0) * 255
        ).astype(np.uint8)

        mask_uint8 = (
            binary_mask * 255
        ).astype(np.uint8)

        # Predicted-landslide overlay.
        color_mask = np.zeros_like(original)
        color_mask[:, :, 0] = mask_uint8

        overlay = cv2.addWeighted(
            original,
            0.70,
            color_mask,
            0.30,
            0,
        )

        cv2.imwrite(
            str(sample_dir / "original.png"),
            cv2.cvtColor(
                original,
                cv2.COLOR_RGB2BGR,
            ),
        )

        cv2.imwrite(
            str(sample_dir / "probability_map.png"),
            probability_uint8,
        )

        cv2.imwrite(
            str(sample_dir / "predicted_mask.png"),
            mask_uint8,
        )

        cv2.imwrite(
            str(sample_dir / "overlay.png"),
            cv2.cvtColor(
                overlay,
                cv2.COLOR_RGB2BGR,
            ),
        )

        if ground_truth is not None:
            gt_uint8 = (
                (ground_truth > 0.5).astype(np.uint8) * 255
            )

            cv2.imwrite(
                str(sample_dir / "ground_truth.png"),
                gt_uint8,
            )

        logger.info(
            f"Prediction saved to: {sample_dir}"
        )

    # Test-set visualization generation

    def generate_test_visualizations(
        self,
        num_landslide: int = 3,
        num_non_landslide: int = 2,
    ):
        """
        Generate representative prediction visualizations from the exact
        deterministic test split used by the evaluation pipeline.

        The selected samples are saved under:
            prediction/test_visualizations/<sample_id>/
        """

        logger.info("=" * 70)
        logger.info("Generating Test-Set Visualizations")
        logger.info("=" * 70)

        test_dataset = LandslideDataset(
            mode="test",
            validation_split=config.VALIDATION_SPLIT,
            test_split=config.TEST_SPLIT,
            seed=config.SEED,
            balance_train=False,
            augment_landslide=False,
        )

        landslide_samples = [
            sample
            for sample in test_dataset.samples
            if int(sample.get("label", 0)) == 1
        ]

        non_landslide_samples = [
            sample
            for sample in test_dataset.samples
            if int(sample.get("label", 0)) == 0
        ]

        selected_samples = (
            landslide_samples[:num_landslide]
            + non_landslide_samples[:num_non_landslide]
        )

        logger.info(
            f"Selected {len(selected_samples)} test samples "
            f"({num_landslide} landslide, "
            f"{num_non_landslide} non-landslide)."
        )

        for index, sample in enumerate(selected_samples, start=1):

            sample_id = sample["id"]
            image_path = sample["image"]
            dem_path = sample["dem"]

            logger.info(
                f"[{index}/{len(selected_samples)}] "
                f"Processing {sample_id}"
            )

            probability_map, binary_mask = self.predict(
                image_path=image_path,
                dem_path=dem_path,
            )

            # Load ground-truth mask directly.
            # LandslideDataset does not expose a _load_mask() method.
            mask_path = sample.get("mask")

            if mask_path is not None and Path(mask_path).exists():
                gt = cv2.imread(
                    str(mask_path),
                    cv2.IMREAD_GRAYSCALE,
                )

                if gt is None:
                    raise RuntimeError(
                        f"Unable to read ground-truth mask:\n{mask_path}"
                    )

                gt = cv2.resize(
                    gt,
                    (
                        test_dataset.image_size,
                        test_dataset.image_size,
                    ),
                    interpolation=cv2.INTER_NEAREST,
                )

                ground_truth = (gt > 127).astype(np.float32)

            else:
                # Non-landslide samples have an all-zero ground truth.
                ground_truth = np.zeros(
                    (
                        test_dataset.image_size,
                        test_dataset.image_size,
                    ),
                    dtype=np.float32,
                )

            self.save_results(
                image_path=image_path,
                probability_map=probability_map,
                binary_mask=binary_mask,
                ground_truth=ground_truth,
                sample_id=sample_id,
            )

        logger.info("=" * 70)
        logger.info("Test-Set Visualizations Completed")
        logger.info(
            f"Output folder: {self.output_dir / 'test_visualizations'}"
        )
        logger.info("=" * 70)

# Main

if __name__ == "__main__":

    logger.info("=" * 70)
    logger.info("DSCF-LDNet Test-Set Prediction")
    logger.info("=" * 70)

    predictor = Predictor()

    # Always use the best validation checkpoint.
    predictor.load_model()

    # Generate representative examples from the exact test split.
    predictor.generate_test_visualizations(
        num_landslide=3,
        num_non_landslide=2,
    )

    logger.info("=" * 70)
    logger.info("Prediction Finished")
    logger.info("=" * 70)
