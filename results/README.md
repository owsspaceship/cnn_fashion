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

`quantum/grayscale/` is created when the optional quantum comparison cell runs (set `RUN_QUANTUM_EXPERIMENTS = True`). It contains a CSV and plot comparing the classical CNN with a quantum-head and a quantum-convolution variant by validation accuracy, training time, and validation inference time. The variants use PyTorch state-vector simulation on the full training and validation splits; results are not quantum-hardware performance claims.

The initial fixed-seed, 10-epoch CPU comparison (50,000 training and 10,000 validation examples) measured:

| Variant | Validation accuracy | Training loop | Validation pass |
| --- | ---: | ---: | ---: |
| Classical CNN | 92.73% | 254.4 s | 2.22 s |
| Quantum classifier head | 89.82% | 278.8 s | 2.30 s |
| Quantum convolution | 88.51% | 830.0 s | 7.11 s |

For this task, keep the classical CNN: neither simulation replacement improved accuracy, and the convolution variant took 3.3× as long to train. This is one simulation run, not a general claim about quantum machine learning or quantum hardware.

`eval/grayscale/error_analysis/` contains ranked confident errors, per-class accuracy/error counts, frequent confusion pairs, and the example grid. `eval/grayscale/calibration/` contains the reliability diagram and bin metrics; ECE is a 15-bin top-label estimate. `eval/grayscale/robustness/` contains clean and corrupted test accuracies and the severity curves. Test corruptions are reported for analysis only and are not used to tune the model.
