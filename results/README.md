# Results

Run the notebook from the repository root. Outputs are grouped by task and modality:

- `data_processing/grayscale/`: split sizes and sample training images.
- `training/grayscale/`: baseline metrics, training history, and loss curves.
- `tuning/grayscale/`: all experiment metrics, validation comparison, and the Adam-vs-SGD learning-rate sensitivity plot.
- `eval/grayscale/`: validation confusion matrix and held-out test metrics.
- `feature_extraction/grayscale/`: best checkpoint, validation features, learned filters, block activations, PCA embedding plot, and Grad-CAM examples.

Evaluation outputs also include the most confident validation mistakes and per-class error/confusion summaries, the validation confidence-calibration bins and reliability plot, and held-out test accuracy under Gaussian noise, rotation, and horizontal translation. Corruption severity is expressed in pixel-range noise standard deviation, degrees, or image-width fraction as appropriate.

The feature archive stores embeddings and labels for the complete validation split, plus convolutional feature maps for the first 16 validation examples. The notebook recreates these artifacts when rerun.

All training runs use label-smoothed cross-entropy (`label_smoothing=0.05`); this setting is included in the experiment metrics table.

Feature analysis also saves representative activation maps from both convolution blocks, correctly labeled examples for each class, and Grad-CAM heatmaps for selected correct and incorrect validation predictions.

Key feature outputs are `first_layer_filters.png`, `block1_activations.png`, `block2_activations.png`, `embedding_pca.png`, and `grad_cam_examples.png`. Their corresponding intermediate arrays are saved in `feature_stages_by_class.npz` and `grad_cam_examples.npz`.

`eval/grayscale/error_analysis/` contains ranked confident errors, per-class accuracy/error counts, frequent confusion pairs, and the example grid. `eval/grayscale/calibration/` contains the reliability diagram and bin metrics; ECE is a 15-bin top-label estimate. `eval/grayscale/robustness/` contains clean and corrupted test accuracies and the severity curves. Test corruptions are reported for analysis only and are not used to tune the model.
