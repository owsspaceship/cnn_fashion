# Results

Run the notebook from the repository root. Outputs are grouped by task and modality:

- `data_processing/grayscale/`: split sizes and sample training images.
- `training/grayscale/`: baseline metrics, training history, and loss curves.
- `tuning/grayscale/`: all experiment metrics, validation comparison, and the Adam-vs-SGD learning-rate sensitivity plot.
- `eval/grayscale/`: validation confusion matrix and held-out test metrics.
- `feature_extraction/grayscale/`: best model checkpoint and validation features.

The feature archive stores embeddings and labels for the complete validation split, plus convolutional feature maps for the first 16 validation examples. The notebook recreates these artifacts when rerun.

All training runs use label-smoothed cross-entropy (`label_smoothing=0.05`); this setting is included in the experiment metrics table.
