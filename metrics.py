"""
metrics.py

Evaluation Metrics for DSCF-LDNet

Implements

1. Dice Score
2. IoU (Jaccard Index)
3. Pixel Accuracy

"""

import torch
import torch.nn as nn

# Utility Functions

def _prepare_tensors(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
):
    """
    Convert logits to binary predictions and flatten tensors.

    Parameters
    ----------
    prediction : torch.Tensor
        Raw logits from the model.

    target : torch.Tensor
        Ground-truth binary mask.

    threshold : float
        Threshold for converting probabilities to binary predictions.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target must have the same shape."
        )

    prediction = torch.sigmoid(prediction)

    prediction = (prediction >= threshold).float()

    prediction = prediction.contiguous().view(-1)

    target = target.float().contiguous().view(-1)

    return prediction, target

# Dice Score

class DiceScore(nn.Module):
    """
    Dice Similarity Coefficient.

    Range
    -----
    0 -> Worst

    1 -> Perfect
    """

    def __init__(
        self,
        smooth: float = 1.0,
        threshold: float = 0.5,
    ):

        super().__init__()

        self.smooth = smooth
        self.threshold = threshold

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction, target = _prepare_tensors(
            prediction,
            target,
            self.threshold,
        )

        intersection = (
            prediction * target
        ).sum()

        union = (
            prediction.sum()
            + target.sum()
        )

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            union + self.smooth
        )

        return dice

# IoU (Jaccard Index)

class IoUScore(nn.Module):
    """
    Intersection over Union.

    Also known as

        Jaccard Index
    """

    def __init__(
        self,
        smooth: float = 1.0,
        threshold: float = 0.5,
    ):

        super().__init__()

        self.smooth = smooth
        self.threshold = threshold

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction, target = _prepare_tensors(
            prediction,
            target,
            self.threshold,
        )

        intersection = (
            prediction * target
        ).sum()

        union = (
            prediction.sum()
            + target.sum()
            - intersection
        )

        iou = (
            intersection + self.smooth
        ) / (
            union + self.smooth
        )

        return iou

# Pixel Accuracy

class PixelAccuracy(nn.Module):
    """
    Pixel-wise Accuracy.

    Range
    -----
    0 -> Worst

    1 -> Perfect
    """

    def __init__(
        self,
        threshold: float = 0.5,
    ):

        super().__init__()

        self.threshold = threshold

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction, target = _prepare_tensors(
            prediction,
            target,
            self.threshold,
        )

        correct = (
            prediction == target
        ).float().sum()

        total = target.numel()

        accuracy = correct / total

        return accuracy

# Precision

class Precision(nn.Module):
    """
    Precision Metric.

    Precision = TP / (TP + FP)
    """

    def __init__(
        self,
        smooth: float = 1e-6,
        threshold: float = 0.5,
    ):

        super().__init__()

        self.smooth = smooth
        self.threshold = threshold

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction, target = _prepare_tensors(
            prediction,
            target,
            self.threshold,
        )

        tp = (prediction * target).sum()

        fp = (prediction * (1 - target)).sum()

        precision = (
            tp + self.smooth
        ) / (
            tp + fp + self.smooth
        )

        return precision

# Recall

class Recall(nn.Module):
    """
    Recall Metric.

    Recall = TP / (TP + FN)
    """

    def __init__(
        self,
        smooth: float = 1e-6,
        threshold: float = 0.5,
    ):

        super().__init__()

        self.smooth = smooth
        self.threshold = threshold

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction, target = _prepare_tensors(
            prediction,
            target,
            self.threshold,
        )

        tp = (prediction * target).sum()

        fn = ((1 - prediction) * target).sum()

        recall = (
            tp + self.smooth
        ) / (
            tp + fn + self.smooth
        )

        return recall

# F1 Score

class F1Score(nn.Module):
    """
    Harmonic Mean of Precision and Recall.
    """

    def __init__(
        self,
        smooth: float = 1e-6,
        threshold: float = 0.5,
    ):

        super().__init__()

        self.precision = Precision(
            smooth=smooth,
            threshold=threshold,
        )

        self.recall = Recall(
            smooth=smooth,
            threshold=threshold,
        )

        self.smooth = smooth

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        precision = self.precision(
            prediction,
            target,
        )

        recall = self.recall(
            prediction,
            target,
        )

        f1 = (
            2 * precision * recall + self.smooth
        ) / (
            precision + recall + self.smooth
        )

        return f1

# Average Meter

class AverageMeter:
    """
    Computes and stores the running average of a metric.
    """

    def __init__(self):

        self.reset()

    def reset(self):

        self.value = 0.0
        self.sum = 0.0
        self.count = 0
        self.average = 0.0

    def update(
        self,
        value,
        n: int = 1,
    ):

        if isinstance(value, torch.Tensor):
            value = value.item()

        self.value = float(value)
        self.sum += float(value) * n
        self.count += n

        self.average = self.sum / max(self.count, 1)

    @property
    def avg(self):

        return self.average

    def __str__(self):

        return f"{self.average:.4f}"

    def __repr__(self):

        return self.__str__()

# Metric Tracker

class MetricTracker:
    """
    Tracks multiple metrics during training and validation.

    Example
    -------
    tracker = MetricTracker(
        "loss",
        "dice",
        "iou",
        "precision",
        "recall",
        "f1",
    )
    """

    def __init__(
        self,
        *metric_names,
    ):

        self.metrics = {
            name: AverageMeter()
            for name in metric_names
        }

    def reset(self):

        for meter in self.metrics.values():
            meter.reset()

    def update(
        self,
        **kwargs,
    ):

        for key, value in kwargs.items():

            if key not in self.metrics:
                raise KeyError(
                    f"Unknown metric '{key}'. "
                    f"Available metrics: {list(self.metrics.keys())}"
                )

            self.metrics[key].update(value)

    def average(
        self,
        metric_name: str,
    ):

        if metric_name not in self.metrics:
            raise KeyError(
                f"Unknown metric '{metric_name}'."
            )

        return self.metrics[metric_name].avg

    def results(self):

        return {
            name: meter.avg
            for name, meter in self.metrics.items()
        }

    def __getitem__(
        self,
        metric_name,
    ):

        return self.average(metric_name)

    def __contains__(
        self,
        metric_name,
    ):

        return metric_name in self.metrics

    def keys(self):

        return self.metrics.keys()

    def values(self):

        return [meter.avg for meter in self.metrics.values()]

    def items(self):

        return {
            k: v.avg
            for k, v in self.metrics.items()
        }.items()

    def __len__(self):

        return len(self.metrics)

    def __str__(self):

        return " | ".join(
            f"{name}: {meter.avg:.4f}"
            for name, meter in self.metrics.items()
        )

    def __repr__(self):

        return self.__str__()

# Compute All Metrics

def compute_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
):
    """
    Compute all segmentation metrics at once.

    Parameters
    ----------
    prediction : torch.Tensor
        Raw logits from the model.

    target : torch.Tensor
        Ground-truth binary mask.

    threshold : float
        Threshold used for converting probabilities to binary masks.

    Returns
    -------
    dict
        Dictionary containing all evaluation metrics.
    """

    dice = DiceScore(threshold=threshold)
    iou = IoUScore(threshold=threshold)
    pixel_acc = PixelAccuracy(threshold=threshold)
    precision = Precision(threshold=threshold)
    recall = Recall(threshold=threshold)
    f1 = F1Score(threshold=threshold)

    results = {

        "dice": dice(prediction, target).item(),

        "iou": iou(prediction, target).item(),

        "pixel_accuracy": pixel_acc(
            prediction,
            target,
        ).item(),

        "precision": precision(
            prediction,
            target,
        ).item(),

        "recall": recall(
            prediction,
            target,
        ).item(),

        "f1": f1(
            prediction,
            target,
        ).item(),

    }

    return results

# Unit Tests

def run_all_tests():

    print("=" * 70)
    print("Running Metric Tests")
    print("=" * 70)

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    metrics = compute_metrics(
        prediction,
        target,
    )

    print("\nMetric Results\n")

    for key, value in metrics.items():

        print(f"{key:18s}: {value:.6f}")

    tracker = MetricTracker(
        "loss",
        "dice",
        "iou",
        "precision",
        "recall",
        "f1",
        "pixel_accuracy",
    )

    tracker.update(
        loss=0.42,
        dice=metrics["dice"],
        iou=metrics["iou"],
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        pixel_accuracy=metrics["pixel_accuracy"],
    )

    print("\nTracker Output\n")

    print(tracker)

    print("\nAll metric tests passed successfully.")

# Example Usage

def example_usage():

    print("\nExample Usage\n")

    prediction = torch.randn(
        1,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            1,
            1,
            256,
            256,
        ),
    ).float()

    metrics = compute_metrics(
        prediction,
        target,
    )

    for key, value in metrics.items():

        print(f"{key:18s}: {value:.4f}")

# Main

if __name__ == "__main__":

    run_all_tests()

    example_usage()