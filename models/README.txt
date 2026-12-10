CM-DBSANet integrated replacement files

Contents:
  models/encoder.py      Dual RGB/DEM encoder with bidirectional gated feature exchange.
  models/dscf_ldnet.py   Original DSCFLDNet entry point, augmented with ASPP and boundary-logit refinement.

Install:
1. Stop any running training process.
2. Back up these originals in your project: models/encoder.py and models/dscf_ldnet.py.
3. Extract this ZIP into C:\DBSANet_Projects and allow it to replace the two files under models\.
4. Do NOT overwrite config.py, train.py, dataset.py, loss.py, fusion.py, decoder.py, or saved checkpoints.
5. Run a smoke test first: python -m models.dscf_ldnet
6. If the test passes, begin a fresh training run. Do not resume the old checkpoint because the architecture has changed. Keep the old checkpoint for baseline comparison.

Expected compatibility: train.py imports `from models.dscf_ldnet import DSCFLDNet`; constructor options and tensor output shape are preserved for the current deep_supervision=False config.

Notes:
- The new RGB and DEM branches have different widths (RGB base=64, DEM base=16) to reduce memory cost.
- The boundary refinement is a zero-initialized residual correction on output logits; it does not add a separate boundary loss or output.
- Validation accuracy is not guaranteed to improve. Compare against the baseline with identical splits, threshold, and seed.
- Test this replacement on your local environment before a full 200-epoch run. If memory is insufficient, reduce BATCH_SIZE to 2 in config.py.
