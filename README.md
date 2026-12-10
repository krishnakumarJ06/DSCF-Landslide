# CM-DBSANet (DSCF-LDNet) — Landslide Segmentation

Dual-stream multisource landslide segmentation using **4-channel RGB + Digital Elevation Model (DEM)** imagery, combining a cross-modal ResNet-50 spatial encoder, Bi-LSTM sequential branch, ASPP context module, attention-gated decoder, and residual logit boundary refinement.

## Architecture Overview
- **Input**: `4 × 256 × 256` (`RGB` 3 channels + `DEM` 1 channel)
- **Output**: `1 × 256 × 256` binary landslide probability logits
- **Spatial Stream**: Dual RGB/DEM encoder with bidirectional gated cross-modal feature exchange ([models/encoder.py](models/encoder.py))
- **Sequential Stream**: CNN + 3-layer Bi-LSTM (`hidden_size=512`) ([models/lstm_branch.py](models/lstm_branch.py))
- **Fusion & Context**: Feature fusion + compact ASPP (`rates=(1, 2, 3)`) ([models/fusion.py](models/fusion.py), [models/dscf_ldnet.py](models/dscf_ldnet.py))
- **Decoder & Refinement**: Attention-gated U-Net decoder + residual boundary refinement head ([models/decoder.py](models/decoder.py))
- **Total Parameters**: `67,606,797`

## Dataset
- **Matched samples**: `2,182` total (`770` landslide, `1,412` non-landslide) under `dataset/`
- **Deterministic splits (`SEED=42`)**:
  - Train: `1,958` (class-balanced `979` landslide + `979` non-landslide, with landslide-only spatial flips/90° rotations)
  - Validation: `436` (`147` landslide, `289` non-landslide)
  - Test: `218` (`74` landslide, `144` non-landslide)

## Evaluation Results (`proposed_balanced_aug`, Threshold `0.30`)
Verified test-set metrics from [experiments/proposed_balanced_aug/evaluation/report.txt](experiments/proposed_balanced_aug/evaluation/report.txt):

| Metric | Score |
|---|---|
| **Dice / F1-Score** | **0.8135** (81.35%) |
| **Foreground IoU** | **0.6856** (68.56%) |
| **Precision** | **0.8125** (81.25%) |
| **Recall** | **0.8144** (81.44%) |
| **Pixel Accuracy** | **0.9870** (98.70%) |

## Setup & Usage

1. **Clone with Git LFS** (required for `best_model.pth`):
   ```bash
   git lfs install
   git clone https://github.com/krishnakumarJ06/DSCF-Landslide.git
   cd DSCF-Landslide
   git lfs pull
   ```

2. **Install dependencies** (Python 3.11+ with CUDA-enabled PyTorch recommended):
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Web Application**:
   ```bash
   streamlit run app.py
   ```

4. **Training, Evaluation & Inference**:
   ```bash
   python train.py       # Train / resume 200-epoch pipeline
   python evaluate.py    # Evaluate best_model.pth on test split
   python predict.py     # Generate test visualizations
   python comparison.py  # Validation threshold sweep
   ```

