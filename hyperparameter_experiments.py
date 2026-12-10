# DSCF-LDNet hyperparameter experiment runner
# Shows live train.py output in the terminal AND saves a copy of the log.

from pathlib import Path
import subprocess
import sys
import re
import json
import argparse
from datetime import datetime

import matplotlib.pyplot as plt

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.py"
TRAIN = ROOT / "train.py"
OUT = ROOT / "experiments"

RE_ASSIGN = re.compile(r"^(\s*)([A-Za-z_]\w*)(\s*=\s*)(.*?)(\s*)$")

EXPERIMENTS = {
    "lr_2_5e6": {"LEARNING_RATE": 2.5e-6},
    "lr_5e6": {"LEARNING_RATE": 5e-6},
    "lr_1e5": {"LEARNING_RATE": 1e-5},
    "lr_2e5": {"LEARNING_RATE": 2e-5},

    "loss_03_07": {"DICE_WEIGHT": .3, "BCE_WEIGHT": .7},
    "loss_04_06": {"DICE_WEIGHT": .4, "BCE_WEIGHT": .6},
    "loss_05_05": {"DICE_WEIGHT": .5, "BCE_WEIGHT": .5},
    "loss_06_04": {"DICE_WEIGHT": .6, "BCE_WEIGHT": .4},
    "loss_07_03": {"DICE_WEIGHT": .7, "BCE_WEIGHT": .3},

    "wd_0": {"WEIGHT_DECAY": 0},
    "wd_1e5": {"WEIGHT_DECAY": 1e-5},
    "wd_1e4": {"WEIGHT_DECAY": 1e-4},
    "wd_5e4": {"WEIGHT_DECAY": 5e-4},
    "wd_1e3": {"WEIGHT_DECAY": 1e-3},

    "batch_2": {"BATCH_SIZE": 2},
    "batch_4": {"BATCH_SIZE": 4},
    "batch_8": {"BATCH_SIZE": 8},

    "dropout_0": {"DROPOUT": 0},
    "dropout_01": {"DROPOUT": .1},
    "dropout_02": {"DROPOUT": .2},
    "dropout_03": {"DROPOUT": .3},
    "dropout_05": {"DROPOUT": .5},

    "lstm_hidden_256": {"LSTM_HIDDEN": 256},
    "lstm_hidden_512": {"LSTM_HIDDEN": 512},
    "lstm_hidden_768": {"LSTM_HIDDEN": 768},
    "lstm_hidden_1024": {"LSTM_HIDDEN": 1024},

    "lstm_layers_1": {"LSTM_LAYERS": 1},
    "lstm_layers_2": {"LSTM_LAYERS": 2},
    "lstm_layers_3": {"LSTM_LAYERS": 3},
    "lstm_layers_4": {"LSTM_LAYERS": 4},

    "fusion_256": {"FUSION_CHANNELS": 256},
    "fusion_384": {"FUSION_CHANNELS": 384},
    "fusion_512": {"FUSION_CHANNELS": 512},
    "fusion_768": {"FUSION_CHANNELS": 768},

    # SpatialEncoder uses a pretrained ResNet-50 RGB stream that expects BASE_FILTERS=64.
    "base_64": {"BASE_FILTERS": 64},

    "image_256": {"IMAGE_SIZE": 256},
    "image_384": {"IMAGE_SIZE": 384},
    "image_512": {"IMAGE_SIZE": 512},
}

GROUPS = {
    "lr": "lr_",
    "loss": "loss_",
    "weight_decay": "wd_",
    "batch": "batch_",
    "dropout": "dropout_",
    "lstm": ("lstm_hidden_", "lstm_layers_"),
    "fusion": "fusion_",
    "capacity": "base_",
    "image": "image_",
}


def lit(value):
    return repr(value)


def edit_config(text, changes):
    lines = text.splitlines(True)
    found = set()

    for i, line in enumerate(lines):
        m = RE_ASSIGN.match(line.rstrip("\r\n"))

        if m and m.group(2) in changes:
            key = m.group(2)

            if line.endswith("\r\n"):
                nl = "\r\n"
            elif line.endswith("\n"):
                nl = "\n"
            else:
                nl = ""

            lines[i] = (
                f"{m.group(1)}{key}{m.group(3)}"
                f"{lit(changes[key])}{m.group(5)}{nl}"
            )
            found.add(key)

    missing = set(changes) - found

    if missing:
        raise KeyError(
            "Missing config variables: " + ", ".join(sorted(missing))
        )

    return "".join(lines)


def best_dice(text):
    vals = re.findall(
        r"Best Dice\s*:\s*([0-9]*\.?[0-9]+)",
        text
    )

    return float(vals[-1]) if vals else None


def check_cuda():
    """Verify CUDA availability before starting experiments."""
    print("=" * 70)
    print("CUDA / GPU CHECK")
    print("=" * 70)

    if torch is None:
        print("PyTorch is not available in the current environment.")
        print("The training process may still report its own environment error.")
        print()
        return

    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)

        print("CUDA available     : True")
        print(f"CUDA device index  : {device_index}")
        print(f"GPU                : {device_name}")
        print(f"CUDA version       : {torch.version.cuda}")

        try:
            free_memory, total_memory = torch.cuda.mem_get_info(device_index)
            print(
                f"GPU memory         : "
                f"{free_memory / 1024**3:.2f} GB free / "
                f"{total_memory / 1024**3:.2f} GB total"
            )
        except Exception:
            pass

        print("Training will use the CUDA configuration from config.py.")
    else:
        print("CUDA available     : False")
        print("WARNING: PyTorch cannot access an NVIDIA GPU.")
        print("Training will fall back to whatever DEVICE is configured in train.py/config.py.")

    print("=" * 70)
    print()



def create_group_visualization(group_name, results):
    """
    Create a chart for the completed hyperparameter group.

    The chart uses validation Dice because that is the primary metric
    currently used by the training/checkpoint logic.
    """
    if not results:
        return None

    valid = [
        r for r in results
        if r.get("best_validation_dice") is not None
    ]

    if not valid:
        return None

    labels = [r["name"] for r in valid]
    dice_scores = [
        r["best_validation_dice"] * 100
        for r in valid
    ]

    chart_dir = OUT / "visualizations"
    chart_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 6))
    bars = plt.bar(labels, dice_scores)

    plt.xlabel("Hyperparameter setting")
    plt.ylabel("Best validation Dice (%)")
    plt.title(
        f"Hyperparameter Tuning: {group_name.replace('_', ' ').title()}"
    )
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, dice_scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()

    output_path = chart_dir / f"{group_name}_validation_dice.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()

    return output_path



def run(name, changes, epochs):
    original = CONFIG.read_text(encoding="utf-8")

    exp = OUT / name
    exp.mkdir(parents=True, exist_ok=True)

    c = dict(changes)

    # Safe settings for automated Windows experiments.
    c.update(
        EPOCHS=epochs,
        RESUME_TRAINING=False,
        NUM_WORKERS=0,
        MASK_THRESHOLD=.30,
    )

    log_path = exp / "train_output.txt"

    try:
        # Temporarily modify config.py.
        CONFIG.write_text(
            edit_config(original, c),
            encoding="utf-8"
        )

        # Save the exact config used for this experiment.
        (exp / "config_used.py").write_text(
            CONFIG.read_text(encoding="utf-8"),
            encoding="utf-8"
        )

        start = datetime.now().isoformat()

        print()
        print(f"Starting training: {name}")
        print(f"Epochs           : {epochs}")
        print(f"Configuration     : {c}")
        print(f"Live log file     : {log_path}")
        print()

        # IMPORTANT:
        # Do NOT use capture_output=True.
        # This allows train.py output to appear live in CMD.
        #
        # At the same time, tee the output into train_output.txt.
        with log_path.open(
            "w",
            encoding="utf-8",
            errors="replace"
        ) as log_file:

            process = subprocess.Popen(
                [sys.executable, "-u", str(TRAIN)],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=None,  # inherit the current CUDA environment
            )

            captured_lines = []

            for line in process.stdout:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
                captured_lines.append(line)

            return_code = process.wait()

        out = "".join(captured_lines)

        result = {
            "name": name,
            "changes": c,
            "return_code": return_code,
            "best_validation_dice": best_dice(out),
            "started": start,
            "finished": datetime.now().isoformat(),
        }

        (exp / "result.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        return result

    finally:
        # ALWAYS restore the user's original config.py.
        CONFIG.write_text(
            original,
            encoding="utf-8"
        )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--list",
        action="store_true"
    )

    ap.add_argument(
        "--group",
        choices=[
            "lr",
            "loss",
            "weight_decay",
            "batch",
            "dropout",
            "lstm",
            "fusion",
            "capacity",
            "image",
            "all",
        ],
        default="all",
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    ap.add_argument(
        "--only",
        nargs="*"
    )

    args = ap.parse_args()

    # Check GPU/CUDA once before starting the experiment group.
    check_cuda()

    if args.list:
        for name, changes in EXPERIMENTS.items():
            print(f"{name:24} {changes}")
        return

    names = args.only or list(EXPERIMENTS)

    if args.group != "all":
        prefix = GROUPS[args.group]

        if isinstance(prefix, str):
            prefix = (prefix,)

        names = [
            name
            for name in names
            if name.startswith(prefix)
        ]

    OUT.mkdir(exist_ok=True)

    results = []

    for name in names:
        print()
        print("=" * 70)
        print(f"RUNNING {name}")
        print("=" * 70)

        result = run(
            name,
            EXPERIMENTS[name],
            args.epochs
        )

        results.append(result)

        (OUT / "summary.json").write_text(
            json.dumps(results, indent=2),
            encoding="utf-8"
        )

        print()
        print("-" * 70)
        print(
            f"Finished {name} | "
            f"Best validation Dice: "
            f"{result['best_validation_dice']}"
        )
        print("-" * 70)

    # Create a visualization after the selected group has completed.
    chart_path = create_group_visualization(args.group, results)

    if chart_path:
        print()
        print("=" * 70)
        print("VISUALIZATION")
        print("=" * 70)
        print(f"Chart saved to: {chart_path}")

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    sorted_results = sorted(
        results,
        key=lambda x: (
            x["best_validation_dice"]
            if x["best_validation_dice"] is not None
            else -1
        ),
        reverse=True,
    )

    for result in sorted_results:
        print(
            f"{result['name']:24} "
            f"{result['best_validation_dice']}"
        )


if __name__ == "__main__":
    main()
