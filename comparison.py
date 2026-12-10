"""
comparison.py
DSCF-LDNet prediction-threshold optimization.

IMPORTANT:
A prediction threshold does NOT require retraining or 10 epochs.
The model is run once on the validation set; the resulting probabilities
are reused for every threshold. This makes the comparison fast and fair.

Tested thresholds:
0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70

Outputs:
    outputs/threshold_optimization/threshold_comparison.csv
    outputs/threshold_optimization/threshold_comparison.png
    outputs/threshold_optimization/threshold_comparison.txt
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

import config
from dataset import LandslideDataset
from models.dscf_ldnet import DSCFLDNet


THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]

# Select the threshold on validation data.
DATASET_MODE = "validation"

MODEL_PATH = config.BEST_MODEL_PATH
OUTPUT_DIR = Path(config.OUTPUT_DIR) / "threshold_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = config.DEVICE


def load_model():
    print("=" * 70)
    print("Loading DSCF-LDNet")
    print("=" * 70)

    model = DSCFLDNet().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Checkpoint epoch : {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print(f"Model path       : {MODEL_PATH}")
    print(f"Device           : {DEVICE}")
    return model


def build_loader():
    dataset = LandslideDataset(mode=DATASET_MODE)

    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=False,
    )

    print(f"Dataset mode     : {DATASET_MODE}")
    print(f"Samples          : {len(dataset)}")
    return loader


def collect_predictions(model, loader):
    """Run inference ONCE and keep probability maps for all pixels."""
    all_probabilities = []
    all_targets = []

    print("\nRunning validation inference once...")

    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            if isinstance(batch, dict):
                images = batch["image"]
                masks = batch["mask"]
            else:
                images, masks = batch

            images = images.to(DEVICE, non_blocking=True)
            outputs = model(images)

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            probabilities = torch.sigmoid(outputs)

            all_probabilities.append(probabilities.cpu().reshape(-1))
            all_targets.append(masks.cpu().reshape(-1))

            if batch_index % 25 == 0:
                print(f"Processed batches : {batch_index}")

    return torch.cat(all_probabilities), torch.cat(all_targets)


def calculate_metrics(probabilities, targets, threshold):
    """Calculate global TP/FP/FN/TN metrics for one threshold."""
    predictions = (probabilities >= threshold).to(torch.uint8)
    targets = (targets >= 0.5).to(torch.uint8)

    tp = int(((predictions == 1) & (targets == 1)).sum())
    fp = int(((predictions == 1) & (targets == 0)).sum())
    fn = int(((predictions == 0) & (targets == 1)).sum())
    tn = int(((predictions == 0) & (targets == 0)).sum())

    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )
    pixel_accuracy = (
        (tp + tn) / (tp + fp + fn + tn)
        if (tp + fp + fn + tn)
        else 0
    )

    return {
        "threshold": threshold,
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pixel_accuracy": pixel_accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def save_csv(results):
    path = OUTPUT_DIR / "threshold_comparison.csv"
    fields = [
        "threshold", "dice", "iou", "precision", "recall", "f1",
        "pixel_accuracy", "tp", "fp", "fn", "tn"
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    return path


def save_report(results, best):
    path = OUTPUT_DIR / "threshold_comparison.txt"

    with open(path, "w", encoding="utf-8") as f:
        f.write("DSCF-LDNet Threshold Optimization\n")
        f.write("=" * 70 + "\n")
        f.write(f"Dataset: {DATASET_MODE}\n")
        f.write(f"Model: {MODEL_PATH}\n\n")

        f.write(
            "Threshold | Dice | IoU | Precision | Recall | F1 | Pixel Accuracy\n"
        )
        f.write("-" * 85 + "\n")

        for r in results:
            f.write(
                f"{r['threshold']:.2f} | "
                f"{r['dice']:.4f} | "
                f"{r['iou']:.4f} | "
                f"{r['precision']:.4f} | "
                f"{r['recall']:.4f} | "
                f"{r['f1']:.4f} | "
                f"{r['pixel_accuracy']:.4f}\n"
            )

        f.write("\nBEST THRESHOLD BY VALIDATION DICE\n")
        f.write("=" * 70 + "\n")
        for key in ["threshold", "dice", "iou", "precision", "recall",
                    "f1", "pixel_accuracy"]:
            f.write(f"{key}: {best[key]:.4f}\n")

    return path


def create_graph(results):
    thresholds = [r["threshold"] for r in results]

    metric_data = {
        "Dice": [r["dice"] for r in results],
        "IoU": [r["iou"] for r in results],
        "Precision": [r["precision"] for r in results],
        "Recall": [r["recall"] for r in results],
        "F1": [r["f1"] for r in results],
        "Pixel Accuracy": [r["pixel_accuracy"] for r in results],
    }

    plt.figure(figsize=(11, 7))

    for name, values in metric_data.items():
        plt.plot(thresholds, values, marker="o", label=name)

    plt.xlabel("Prediction Threshold")
    plt.ylabel("Metric Score")
    plt.title("DSCF-LDNet Threshold Optimization - Validation Set")
    plt.xticks(thresholds)
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = OUTPUT_DIR / "threshold_comparison.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def main():
    print("\n" + "=" * 70)
    print("DSCF-LDNet THRESHOLD OPTIMIZATION")
    print("=" * 70)
    print(f"Thresholds: {THRESHOLDS}")

    model = load_model()
    loader = build_loader()

    probabilities, targets = collect_predictions(model, loader)

    results = []

    print("\n" + "=" * 100)
    print(
        f"{'Threshold':<12}{'Dice':<12}{'IoU':<12}"
        f"{'Precision':<14}{'Recall':<12}{'F1':<12}{'Pixel Acc.':<12}"
    )
    print("=" * 100)

    for threshold in THRESHOLDS:
        result = calculate_metrics(probabilities, targets, threshold)
        results.append(result)

        print(
            f"{threshold:<12.2f}"
            f"{result['dice']:<12.4f}"
            f"{result['iou']:<12.4f}"
            f"{result['precision']:<14.4f}"
            f"{result['recall']:<12.4f}"
            f"{result['f1']:<12.4f}"
            f"{result['pixel_accuracy']:<12.4f}"
        )

    best = max(results, key=lambda r: r["dice"])

    csv_path = save_csv(results)
    report_path = save_report(results, best)
    graph_path = create_graph(results)

    print("\n" + "=" * 70)
    print("BEST VALIDATION THRESHOLD")
    print("=" * 70)
    print(f"Threshold      : {best['threshold']:.2f}")
    print(f"Dice           : {best['dice']:.4f}")
    print(f"IoU            : {best['iou']:.4f}")
    print(f"Precision      : {best['precision']:.4f}")
    print(f"Recall         : {best['recall']:.4f}")
    print(f"F1             : {best['f1']:.4f}")
    print(f"Pixel Accuracy : {best['pixel_accuracy']:.4f}")

    print("\nCreated:")
    print(f"CSV   : {csv_path}")
    print(f"Graph : {graph_path}")
    print(f"Report: {report_path}")

    print(
        "\nNext step: use the selected validation threshold on the TEST set "
        "for the final reported metrics."
    )


if __name__ == "__main__":
    main()
