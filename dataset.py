"""
dataset.py

Dataset Pipeline for DSCF-LDNet
Landslide Segmentation

Input:
    RGB  : 3 channels
    DEM  : 1 channel
    ----------------
    Total: 4 channels

Output:
    Mask : 1 channel

Dataset structure:

dataset/
│
├── landslide/
│   ├── image/
│   ├── dem/
│   ├── mask/
│   └── polygon_coordinate/
│
└── non-landslide/
    ├── image/
    └── dem/
"""

# PART 1 — IMPORTS

import os
import random

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from PIL import Image

from torch.utils.data import Dataset

import config

# PART 1.1 — CONSTANTS

IMAGE_SIZE = config.IMAGE_SIZE

RGB_CHANNELS = 3

DEM_CHANNELS = 1

INPUT_CHANNELS = (
    RGB_CHANNELS
    + DEM_CHANNELS
)

MASK_CHANNELS = 1

SUPPORTED_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
)

# PART 1.2 — PROJECT ROOT

ROOT_DIR = Path(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# PART 1.3 — DATASET PATHS

DATASET_DIR = (
    ROOT_DIR
    / "dataset"
)

LANDSLIDE_DIR = (
    DATASET_DIR
    / "landslide"
)

NON_LANDSLIDE_DIR = (
    DATASET_DIR
    / "non-landslide"
)

# PART 1.4 — LANDSLIDE PATHS

LANDSLIDE_IMAGE_DIR = (
    LANDSLIDE_DIR
    / "image"
)

LANDSLIDE_DEM_DIR = (
    LANDSLIDE_DIR
    / "dem"
)

LANDSLIDE_MASK_DIR = (
    LANDSLIDE_DIR
    / "mask"
)

LANDSLIDE_POLYGON_DIR = (
    LANDSLIDE_DIR
    / "polygon_coordinate"
)

# PART 1.5 — NON-LANDSLIDE PATHS

NON_LANDSLIDE_IMAGE_DIR = (
    NON_LANDSLIDE_DIR
    / "image"
)

NON_LANDSLIDE_DEM_DIR = (
    NON_LANDSLIDE_DIR
    / "dem"
)
# PART 2 — FILE DISCOVERY

def _get_files(
    folder: Path,
    extensions: Tuple[str, ...] = SUPPORTED_EXTENSIONS,
) -> List[Path]:
    """
    Return all supported image files from a directory.

    Parameters
    ----------
    folder : Path
        Directory containing image files.

    extensions : tuple
        Supported file extensions.

    Returns
    -------
    List[Path]
        Sorted list of image file paths.
    """

    # Check directory

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset directory not found:\n{folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, but found:\n{folder}"
        )

    # Find supported files

    files = [
        path
        for path in folder.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in extensions
        )
    ]

    # Sort for deterministic ordering

    return sorted(
        files,
        key=lambda path: path.name.lower(),
    )

# PART 2.1 — SAMPLE ID

def _get_sample_id(
    path: Path,
) -> str:
    """
    Extract the sample ID from a filename.

    Example
    -------
    df002.png -> df002
    """

    return path.stem

# PART 2.2 — CREATE FILE MAP

def _create_file_map(
    files: List[Path],
) -> Dict[str, Path]:
    """
    Create a mapping:

        sample_id -> file path

    Example
    -------
    df002.png

    becomes:

        {
            "df002": Path(".../df002.png")
        }
    """

    file_map: Dict[str, Path] = {}

    for path in files:

        sample_id = _get_sample_id(
            path
        )

        # Detect duplicate sample IDs

        if sample_id in file_map:
            raise RuntimeError(
                "Duplicate sample ID detected:\n"
                f"Sample ID : {sample_id}\n"
                f"File 1    : {file_map[sample_id]}\n"
                f"File 2    : {path}"
            )

        file_map[sample_id] = path

    return file_map

# PART 2.3 — BUILD LANDSLIDE SAMPLES

def _build_landslide_samples() -> List[dict]:
    """
    Build landslide samples by matching:

        RGB image
        DEM
        segmentation mask

    using the filename/sample ID.

    Only IDs present in all three directories
    are accepted.
    """

    # Discover files

    image_files = _get_files(
        LANDSLIDE_IMAGE_DIR
    )

    dem_files = _get_files(
        LANDSLIDE_DEM_DIR
    )

    mask_files = _get_files(
        LANDSLIDE_MASK_DIR
    )

    # Create lookup maps

    image_map = _create_file_map(
        image_files
    )

    dem_map = _create_file_map(
        dem_files
    )

    mask_map = _create_file_map(
        mask_files
    )

    # Find IDs common to all three

    image_ids = set(
        image_map.keys()
    )

    dem_ids = set(
        dem_map.keys()
    )

    mask_ids = set(
        mask_map.keys()
    )

    common_ids = sorted(
        image_ids
        & dem_ids
        & mask_ids
    )

    # Report unmatched files

    missing_dem = sorted(
        image_ids - dem_ids
    )

    missing_mask = sorted(
        image_ids - mask_ids
    )

    if missing_dem:
        print(
            f"Warning: {len(missing_dem)} "
            "landslide image(s) have no DEM."
        )

    if missing_mask:
        print(
            f"Warning: {len(missing_mask)} "
            "landslide image(s) have no mask."
        )

    # Build samples

    samples: List[dict] = []

    for sample_id in common_ids:

        samples.append(
            {
                "id": sample_id,

                "image": str(
                    image_map[sample_id]
                ),

                "dem": str(
                    dem_map[sample_id]
                ),

                "mask": str(
                    mask_map[sample_id]
                ),

                "label": 1,
            }
        )

    return samples

# PART 2.4 — BUILD NON-LANDSLIDE SAMPLES

def _build_non_landslide_samples() -> List[dict]:
    """
    Build non-landslide samples by matching:

        RGB image
        DEM

    Non-landslide samples do not have segmentation masks.

    Their mask will be generated as an all-zero mask
    later during data loading.
    """

    # Discover files

    image_files = _get_files(
        NON_LANDSLIDE_IMAGE_DIR
    )

    dem_files = _get_files(
        NON_LANDSLIDE_DEM_DIR
    )

    # Create lookup maps

    image_map = _create_file_map(
        image_files
    )

    dem_map = _create_file_map(
        dem_files
    )

    # Find IDs common to image and DEM

    image_ids = set(
        image_map.keys()
    )

    dem_ids = set(
        dem_map.keys()
    )

    common_ids = sorted(
        image_ids
        & dem_ids
    )

    # Report unmatched files

    missing_dem = sorted(
        image_ids - dem_ids
    )

    if missing_dem:
        print(
            f"Warning: {len(missing_dem)} "
            "non-landslide image(s) have no DEM."
        )

    # Build samples

    samples: List[dict] = []

    for sample_id in common_ids:

        samples.append(
            {
                "id": sample_id,

                "image": str(
                    image_map[sample_id]
                ),

                "dem": str(
                    dem_map[sample_id]
                ),

                "mask": None,

                "label": 0,
            }
        )

    return samples

# PART 2.5 — BUILD COMPLETE DATASET

def build_samples() -> List[dict]:
    """
    Build the complete dataset.

    Returns
    -------
    List[dict]
        Combined landslide and non-landslide samples.
    """

    # Build landslide samples

    landslide_samples = (
        _build_landslide_samples()
    )

    # Build non-landslide samples

    non_landslide_samples = (
        _build_non_landslide_samples()
    )

    # Combine

    samples = (
        landslide_samples
        + non_landslide_samples
    )

    # Dataset statistics

    print()
    print("=" * 70)
    print("DATASET FILE DISCOVERY")
    print("=" * 70)

    print(
        f"Landslide samples     : "
        f"{len(landslide_samples)}"
    )

    print(
        f"Non-landslide samples : "
        f"{len(non_landslide_samples)}"
    )

    print(
        f"Total samples         : "
        f"{len(samples)}"
    )

    print("=" * 70)
    print()

    return samples
# PART 3 — FILE LOADING

def _load_rgb(
    path: Path,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """
    Load an RGB image.

    Returns
    -------
    torch.Tensor
        Shape: (3, H, W)
        dtype: float32
        range: 0.0 - 1.0
    """

    # Check file

    if not path.exists():

        raise FileNotFoundError(
            f"RGB image not found:\n{path}"
        )

    # Open image

    image = Image.open(
        path
    ).convert("RGB")

    # Resize

    image = image.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )

    # Convert to NumPy

    image_array = np.asarray(
        image,
        dtype=np.float32,
    )

    # Normalize RGB

    image_array /= 255.0

    # HWC -> CHW

    image_tensor = torch.from_numpy(
        image_array
    ).permute(
        2,
        0,
        1,
    ).contiguous()

    # Final validation

    expected_shape = (
        3,
        image_size,
        image_size,
    )

    if tuple(image_tensor.shape) != expected_shape:

        raise RuntimeError(
            f"Invalid RGB image shape for "
            f"{path.name}: "
            f"{tuple(image_tensor.shape)}. "
            f"Expected {expected_shape}."
        )

    return image_tensor

# PART 3.1 — LOAD DEM

def _load_dem(
    path: Path,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """
    Load a DEM image.

    Returns
    -------
    torch.Tensor
        Shape: (1, H, W)
        dtype: float32
        range: 0.0 - 1.0
    """

    # Check file

    if not path.exists():

        raise FileNotFoundError(
            f"DEM file not found:\n{path}"
        )

    # Open DEM

    dem = Image.open(
        path
    )

    # Convert to grayscale

    dem = dem.convert("F")

    # Resize

    dem = dem.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )

    # Convert to NumPy

    dem_array = np.asarray(
        dem,
        dtype=np.float32,
    )

    # Handle invalid values

    dem_array = np.nan_to_num(
        dem_array,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # Normalize DEM

    dem_min = float(
        dem_array.min()
    )

    dem_max = float(
        dem_array.max()
    )

    if dem_max > dem_min:

        dem_array = (
            dem_array - dem_min
        ) / (
            dem_max - dem_min
        )

    else:

        dem_array = np.zeros_like(
            dem_array,
            dtype=np.float32,
        )

    # H,W -> 1,H,W

    dem_tensor = torch.from_numpy(
        dem_array
    ).unsqueeze(0).contiguous()

    # Final validation

    expected_shape = (
        1,
        image_size,
        image_size,
    )

    if tuple(dem_tensor.shape) != expected_shape:

        raise RuntimeError(
            f"Invalid DEM shape for "
            f"{path.name}: "
            f"{tuple(dem_tensor.shape)}. "
            f"Expected {expected_shape}."
        )

    return dem_tensor

# PART 3.2 — LOAD MASK

def _load_mask(
    path: Optional[Path],
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """
    Load a segmentation mask.

    If path is None, an all-zero mask is returned.
    This is used for non-landslide samples.

    Returns
    -------
    torch.Tensor
        Shape: (1, H, W)
        dtype: float32
        values: 0.0 or 1.0
    """

    # No mask

    if path is None:

        return torch.zeros(
            (
                1,
                image_size,
                image_size,
            ),
            dtype=torch.float32,
        )

    # Check file

    if not path.exists():

        raise FileNotFoundError(
            f"Mask file not found:\n{path}"
        )

    # Open mask

    mask = Image.open(
        path
    ).convert("L")

    # Resize
    #
    # IMPORTANT:
    # Use NEAREST for segmentation masks.
    # We must not use bilinear interpolation because
    # it can create intermediate mask values.

    mask = mask.resize(
        (image_size, image_size),
        Image.Resampling.NEAREST,
    )

    # Convert to NumPy

    mask_array = np.asarray(
        mask,
        dtype=np.float32,
    )

    # Convert to binary mask

    mask_array = (
        mask_array > 0
    ).astype(
        np.float32
    )

    # H,W -> 1,H,W

    mask_tensor = torch.from_numpy(
        mask_array
    ).unsqueeze(0).contiguous()

    # Final validation

    expected_shape = (
        1,
        image_size,
        image_size,
    )

    if tuple(mask_tensor.shape) != expected_shape:

        raise RuntimeError(
            f"Invalid mask shape for "
            f"{path.name}: "
            f"{tuple(mask_tensor.shape)}. "
            f"Expected {expected_shape}."
        )

    return mask_tensor
# PART 4 — FINAL INPUT CONSTRUCTION

def _prepare_input(
    image: torch.Tensor,
    dem: torch.Tensor,
) -> torch.Tensor:
    """
    Combine RGB image and DEM into the final 4-channel input.

    Parameters
    ----------
    image : torch.Tensor
        RGB tensor with shape:
            (3, H, W)

    dem : torch.Tensor
        DEM tensor with shape:
            (1, H, W)

    Returns
    -------
    torch.Tensor
        Combined tensor with shape:
            (4, H, W)

    Channel layout
    --------------
    Channel 0 : Red
    Channel 1 : Green
    Channel 2 : Blue
    Channel 3 : DEM
    """

    # Validate RGB

    if image.ndim != 3:

        raise ValueError(
            "Expected RGB image with shape "
            f"(3,H,W), got {tuple(image.shape)}"
        )

    if image.shape[0] != RGB_CHANNELS:

        raise ValueError(
            "Expected RGB image to have "
            f"{RGB_CHANNELS} channels, "
            f"got {image.shape[0]}"
        )

    # Validate DEM

    if dem.ndim == 2:

        dem = dem.unsqueeze(0)

    if dem.ndim != 3:

        raise ValueError(
            "Expected DEM with shape "
            f"(1,H,W), got {tuple(dem.shape)}"
        )

    if dem.shape[0] != DEM_CHANNELS:

        raise ValueError(
            "Expected DEM to have "
            f"{DEM_CHANNELS} channel, "
            f"got {dem.shape[0]}"
        )

    # Validate spatial dimensions

    if image.shape[1:] != dem.shape[1:]:

        raise ValueError(
            "RGB image and DEM spatial dimensions "
            "do not match: "
            f"RGB={tuple(image.shape[1:])}, "
            f"DEM={tuple(dem.shape[1:])}"
        )

    # Concatenate RGB + DEM

    input_tensor = torch.cat(
        [
            image,
            dem,
        ],
        dim=0,
    )

    # Convert to float32

    input_tensor = input_tensor.float()

    # Final channel validation

    if input_tensor.shape[0] != INPUT_CHANNELS:

        raise ValueError(
            "Invalid input channel count: "
            f"expected {INPUT_CHANNELS}, "
            f"got {input_tensor.shape[0]}"
        )

    # Final spatial validation

    expected_shape = (
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    if tuple(input_tensor.shape) != expected_shape:

        raise ValueError(
            "Invalid final input shape: "
            f"got {tuple(input_tensor.shape)}, "
            f"expected {expected_shape}"
        )

    return input_tensor
# PART 5 — LANDSLIDE DATASET

def _augment_spatial(
    input_tensor: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply synchronized spatial augmentation to an RGB+DEM tensor and mask.

    input_tensor: (4, H, W), with RGB and DEM channels together.
    mask:         (1, H, W).

    Horizontal/vertical flips and 90-degree rotations preserve segmentation
    labels and keep all input modalities aligned with the mask.
    """
    if random.random() < 0.5:
        input_tensor = torch.flip(input_tensor, dims=(2,))
        mask = torch.flip(mask, dims=(2,))

    if random.random() < 0.5:
        input_tensor = torch.flip(input_tensor, dims=(1,))
        mask = torch.flip(mask, dims=(1,))

    k = random.randint(0, 3)
    if k:
        input_tensor = torch.rot90(input_tensor, k=k, dims=(1, 2))
        mask = torch.rot90(mask, k=k, dims=(1, 2))

    return input_tensor.contiguous(), mask.contiguous()

class LandslideDataset(Dataset):
    """
    PyTorch Dataset for landslide segmentation.

    Each sample contains:

        RGB image
        DEM
        segmentation mask
        sample ID
        landslide label

    Input
    -----

        RGB + DEM

    Shape
    -----

        (4, 256, 256)

    Output
    ------

        image : (4, 256, 256)
        mask  : (1, 256, 256)
        label : scalar
        id    : sample ID
    """

    # PART 5.1 — INITIALIZATION

    def __init__(
        self,
        mode: str = "train",
        samples: Optional[List[dict]] = None,
        validation_split: float = 0.20,
        test_split: float = 0.10,
        seed: int = 42,
        balance_train: bool = False,
        augment_landslide: bool = False,
    ) -> None:

        super().__init__()

        # Configuration

        self.mode = mode.lower()

        self.validation_split = validation_split

        self.test_split = test_split

        self.seed = seed

        self.balance_train = bool(balance_train)
        self.augment_landslide = bool(augment_landslide)

        # Balancing/augmentation are intentionally restricted to the training
        # split. Validation and test samples remain unmodified.
        if self.mode != "train":
            self.balance_train = False

        # Validate mode

        valid_modes = (
            "train",
            "validation",
            "val",
            "test",
        )

        if self.mode not in valid_modes:

            raise ValueError(
                f"Invalid mode: {self.mode}. "
                f"Expected one of {valid_modes}."
            )

        # Validate split values

        if not 0.0 <= self.validation_split < 1.0:

            raise ValueError(
                "validation_split must be between 0.0 and 1.0."
            )

        if not 0.0 <= self.test_split < 1.0:

            raise ValueError(
                "test_split must be between 0.0 and 1.0."
            )

        if (
            self.validation_split
            + self.test_split
            >= 1.0
        ):

            raise ValueError(
                "validation_split + test_split "
                "must be less than 1.0."
            )

        # Dataset paths

        self._check_dataset_directories()

        # Build complete sample list

        if samples is None:

            samples = build_samples()

        self.all_samples = list(
            samples
        )

        # Check total samples

        if len(self.all_samples) == 0:

            raise RuntimeError(
                "No dataset samples were found."
            )

        # Split dataset

        self.samples = self._split_samples(
            self.all_samples
        )

        # Balance TRAIN only by oversampling the minority image-level class.
        # This is done after splitting to prevent duplicate samples leaking
        # into validation or test sets.
        if self.mode == "train" and self.balance_train:
            landslide_samples = [
                sample for sample in self.samples
                if int(sample.get("label", 0)) == 1
            ]
            non_landslide_samples = [
                sample for sample in self.samples
                if int(sample.get("label", 0)) == 0
            ]

            if not landslide_samples or not non_landslide_samples:
                raise RuntimeError(
                    "Cannot balance training data: both landslide and "
                    "non-landslide samples must be present."
                )

            target_count = max(
                len(landslide_samples),
                len(non_landslide_samples),
            )
            balance_rng = random.Random(self.seed + 1)

            balanced_landslide = list(landslide_samples)
            balanced_non_landslide = list(non_landslide_samples)

            if len(balanced_landslide) < target_count:
                balanced_landslide.extend(
                    balance_rng.choices(
                        landslide_samples,
                        k=target_count - len(balanced_landslide),
                    )
                )

            if len(balanced_non_landslide) < target_count:
                balanced_non_landslide.extend(
                    balance_rng.choices(
                        non_landslide_samples,
                        k=target_count - len(balanced_non_landslide),
                    )
                )

            self.samples = balanced_landslide + balanced_non_landslide
            balance_rng.shuffle(self.samples)

            print(
                "Image-level balancing enabled for TRAIN only: "
                f"{len(balanced_landslide)} landslide, "
                f"{len(balanced_non_landslide)} non-landslide."
            )

        if self.mode == "train" and self.augment_landslide:
            print(
                "Landslide-only spatial augmentation enabled for TRAIN: "
                "horizontal/vertical flips and 90-degree rotations."
            )

        # Final check

        if len(self.samples) == 0:

            raise RuntimeError(
                f"No samples found for mode: {self.mode}"
            )
# Dataset Distribution Check

        landslide_count = 0
        non_landslide_count = 0

        for sample in self.samples:

    # Check the sample label
            label = sample.get("label", 0)

            if int(label) == 1:
                landslide_count += 1
            else:
                non_landslide_count += 1

        print(
            f"{self.mode.capitalize()} distribution:"
        )

        print(
            f"  Landslide     : {landslide_count}"
        )

        print(
            f"  Non-landslide : {non_landslide_count}"
        )

        print(
            f"  Total         : {len(self.samples)}"
        )
        # Image size

        self.image_size = config.IMAGE_SIZE

        # Dataset information

        print(
            f"{self.mode.capitalize()} dataset "
            f"initialized with "
            f"{len(self.samples)} samples."
        )

    # PART 5.2 — DIRECTORY VALIDATION

    def _check_dataset_directories(
        self,
    ) -> None:
        """
        Verify that all required dataset directories exist.
        """

        required_directories = (
            (
                LANDSLIDE_IMAGE_DIR,
                "Landslide image",
            ),
            (
                LANDSLIDE_DEM_DIR,
                "Landslide DEM",
            ),
            (
                LANDSLIDE_MASK_DIR,
                "Landslide mask",
            ),
            (
                NON_LANDSLIDE_IMAGE_DIR,
                "Non-landslide image",
            ),
            (
                NON_LANDSLIDE_DEM_DIR,
                "Non-landslide DEM",
            ),
        )

        for directory, description in (
            required_directories
        ):

            if not directory.exists():

                raise FileNotFoundError(
                    f"{description} directory "
                    f"not found:\n{directory}"
                )

            if not directory.is_dir():

                raise NotADirectoryError(
                    f"{description} path is not "
                    f"a directory:\n{directory}"
                )

    # PART 5.3 — DATASET SPLIT

    def _split_samples(
        self,
        samples: List[dict],
    ) -> List[dict]:
        """
        Deterministically split the complete dataset.

        Split
        -----

            Test       : 10%
            Validation : 20%
            Train      : remaining 70%
        """

        # Copy samples

        samples = list(
            samples
        )

        # Deterministic shuffle

        rng = random.Random(
            self.seed
        )

        rng.shuffle(
            samples
        )

        # Calculate split sizes

        total = len(
            samples
        )

        test_count = int(
            total
            * self.test_split
        )

        validation_count = int(
            total
            * self.validation_split
        )

        # Test range

        test_start = 0

        test_end = test_count

        # Validation range

        validation_start = test_end

        validation_end = (
            validation_start
            + validation_count
        )

        # Train range

        train_start = validation_end

        # Select split

        if self.mode == "test":

            return samples[
                test_start:test_end
            ]

        if self.mode in (
            "validation",
            "val",
        ):

            return samples[
                validation_start:validation_end
            ]

        return samples[
            train_start:
        ]

    # PART 5.4 — DATASET LENGTH

    def __len__(
        self,
    ) -> int:
        """
        Return the number of samples in the selected split.
        """

        return len(
            self.samples
        )
    # PART 6 — GET ONE SAMPLE

    def __getitem__(
        self,
        index: int,
    ) -> dict:
        """
        Load and return one dataset sample.

        Returns
        -------
        dict

            {
                "image": (4, 256, 256),
                "mask":  (1, 256, 256),
                "label": scalar tensor,
                "id":    sample ID
            }
        """

        # Validate index

        if index < 0:

            index += len(
                self.samples
            )

        if index < 0 or index >= len(self.samples):

            raise IndexError(
                f"Dataset index out of range: "
                f"{index}"
            )

        # Get sample information

        sample = self.samples[index]

        sample_id = sample["id"]

        image_path = Path(
            sample["image"]
        )

        dem_path = Path(
            sample["dem"]
        )

        mask_path = sample.get(
            "mask"
        )

        if mask_path is not None:

            mask_path = Path(
                mask_path
            )

        # Load RGB

        image = _load_rgb(
            image_path,
            image_size=self.image_size,
        )

        # Load DEM

        dem = _load_dem(
            dem_path,
            image_size=self.image_size,
        )

        # Load mask
        #
        # For non-landslide samples:
        #
        # mask_path = None
        #
        # _load_mask() will create an all-zero mask.

        mask = _load_mask(
            mask_path,
            image_size=self.image_size,
        )

        # Combine RGB + DEM

        input_tensor = _prepare_input(
            image=image,
            dem=dem,
        )

        # Validate final input

        expected_image_shape = (
            INPUT_CHANNELS,
            self.image_size,
            self.image_size,
        )

        expected_mask_shape = (
            MASK_CHANNELS,
            self.image_size,
            self.image_size,
        )

        if tuple(input_tensor.shape) != expected_image_shape:

            raise RuntimeError(
                f"Invalid image shape for "
                f"{sample_id}: "
                f"{tuple(input_tensor.shape)}. "
                f"Expected {expected_image_shape}."
            )

        if tuple(mask.shape) != expected_mask_shape:

            raise RuntimeError(
                f"Invalid mask shape for "
                f"{sample_id}: "
                f"{tuple(mask.shape)}. "
                f"Expected {expected_mask_shape}."
            )

        # Convert to float32

        input_tensor = input_tensor.float()

        mask = mask.float()

        # Online augmentation: called whenever a landslide training sample is
        # fetched, including oversampled copies. RGB, DEM and mask receive the
        # exact same spatial transformation.
        if (
            self.mode == "train"
            and self.balance_train
            and self.augment_landslide
            and int(sample.get("label", 0)) == 1
        ):
            input_tensor, mask = _augment_spatial(input_tensor, mask)

        # Final value validation

        if not torch.isfinite(
            input_tensor
        ).all():

            raise RuntimeError(
                f"Input contains NaN or Inf "
                f"for sample: {sample_id}"
            )

        if not torch.isfinite(
            mask
        ).all():

            raise RuntimeError(
                f"Mask contains NaN or Inf "
                f"for sample: {sample_id}"
            )

        # Binary mask validation

        mask = (
            mask > 0.5
        ).float()

        # Label

        label = torch.tensor(
            sample.get(
                "label",
                0,
            ),
            dtype=torch.long,
        )

        # Final return

        return {
            "image": input_tensor,
            "mask": mask,
            "label": label,
            "id": sample_id,
        }
# PART 7 — DATASET SELF TEST

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("TESTING LANDSLIDE DATASET")
    print("=" * 70)

    train_dataset = LandslideDataset(
        mode="train"
    )

    validation_dataset = LandslideDataset(
        mode="validation"
    )

    test_dataset = LandslideDataset(
        mode="test"
    )

    print()
    print("Dataset sizes:")
    print(
        f"Train       : {len(train_dataset)}"
    )
    print(
        f"Validation  : {len(validation_dataset)}"
    )
    print(
        f"Test        : {len(test_dataset)}"
    )

    print()
    print("Loading one training sample...")

    sample = train_dataset[0]

    print(
        "Image shape :",
        tuple(
            sample["image"].shape
        ),
    )

    print(
        "Mask shape  :",
        tuple(
            sample["mask"].shape
        ),
    )

    print(
        "Image dtype :",
        sample["image"].dtype,
    )

    print(
        "Mask dtype  :",
        sample["mask"].dtype,
    )

    print(
        "Image min   :",
        float(
            sample["image"].min()
        ),
    )

    print(
        "Image max   :",
        float(
            sample["image"].max()
        ),
    )

    print(
        "Mask min    :",
        float(
            sample["mask"].min()
        ),
    )

    print(
        "Mask max    :",
        float(
            sample["mask"].max()
        ),
    )

    print(
        "Sample ID   :",
        sample["id"],
    )

    print()
    print("=" * 70)
    print("DATASET TEST PASSED")
    print("=" * 70)
    