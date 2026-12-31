# Fashion-MNIST CNN

An end-to-end, notebook-first PyTorch project for Fashion-MNIST classification. The notebook covers data extraction and preprocessing, baseline training, validation, controlled architecture and optimizer experiments, error analysis, feature extraction, and an optional simulation-only quantum-layer comparison.

## Project structure

```text
cnn_fashion/
├── cnn_fashion_mnist.ipynb    # Single end-to-end workflow
├── src/
│   ├── config.py              # Dataset and experiment constants
│   ├── data.py                # Downloading, IDX parsing, split creation, loaders
│   ├── preprocessing.py       # Training-split normalization
│   ├── model.py               # CNN architecture, stride/pooling, feature APIs
│   ├── quantum.py             # Optional four-qubit state-vector CNN experiments
│   ├── training.py            # Epoch and training loops with best checkpoint
│   ├── evaluation.py          # Predictions and feature extraction
│   └── viz.py                 # Shared notebook plotting helpers
├── results/
│   ├── data_processing/grayscale/
│   ├── training/grayscale/
│   ├── tuning/grayscale/
│   ├── eval/grayscale/
│   ├── feature_extraction/grayscale/
│   └── quantum/grayscale/     # Optional hybrid quantum simulation results
├── docs/diagrams/             # 2D and 3D classification pipeline diagrams
├── README.md
└── data/                      # Local Fashion-MNIST files (not committed)
```

## Setup and run

Use Python 3.10 or newer with PyTorch, NumPy, pandas, Matplotlib, and scikit-learn installed. Open `cnn_fashion_mnist.ipynb` from the repository root and run its cells in order. The first run downloads the public Fashion-MNIST IDX files into `data/`; an internet connection is needed only for that download.

The notebook uses a reproducible 50,000/10,000 train/validation split and holds back the official test set until model selection is complete. It trains a baseline and eight configurations for 10 epochs each, so CPU training may take a while.

## CNN and features

The model supports convolution stride 1 or 2 and max or average pooling. Controlled architecture experiments compare those choices with training settings held fixed, followed by separate Adam and SGD learning-rate sweeps. All runs use label-smoothed cross-entropy (`label_smoothing=0.05`); both optimizers require a learning rate, and the notebook compares their validation sensitivity. The best validation checkpoint is then used for the confusion matrix, test evaluation, and validation feature extraction. The extracted feature maps are shaped `(examples, channels, height, width)`; learned 128-dimensional embeddings are shaped `(examples, 128)`.

The notebook saves plots and metrics organized by task and grayscale modality. Feature analysis includes first-layer filter visualizations, activations from both convolution blocks, a PCA projection of embeddings colored by class and marked for errors, and Grad-CAM overlays for correct and incorrect examples. Evaluation adds a ranked view of high-confidence validation mistakes and per-class error summaries, a validation reliability diagram with expected calibration error and multiclass Brier score, and held-out test accuracy under Gaussian noise, rotation, and horizontal translation at increasing severities. Corruption tests are diagnostics on the official test set, not additional model-selection data. Feature artifacts include the selected checkpoint, embeddings and labels for the full validation split, and convolutional maps for representative examples.

### Classification diagrams

The notebook includes these diagrams, also shown here for reference:

![2D Fashion-MNIST CNN classification pipeline](docs/diagrams/classification-2d.svg)

![3D CNN feature-volume classification view](docs/diagrams/classification-3d.svg)

### Optional quantum-layer experiment

The notebook can compare the classical CNN with two hybrid variants: a four-qubit variational circuit between the learned embedding and 10-class readout, and a shared four-qubit patch circuit in place of the first convolution and pooling stage. Set `RUN_QUANTUM_EXPERIMENTS = True` in that cell to run them. It uses a differentiable PyTorch state-vector simulator, with the full 50,000/10,000 train/validation split and the same 10-epoch budget. Results include validation accuracy, training-loop wall time (including per-epoch validation), full-validation-pass time, and parameter count; `results/quantum/grayscale/quantum_comparison.csv` and `.png` are created when the experiment cell runs.

The initial one-seed CPU run gave 92.73% validation accuracy for the classical CNN, 89.82% for the quantum head, and 88.51% for the quantum convolution. Their training-loop times were 254 s, 279 s, and 830 s, respectively. For this implementation and task, retain the classical CNN: neither simulated quantum replacement improved validation accuracy, and the convolution replacement took about 3.3× as long. This small, fixed-budget comparison is a practical decision for this project, not evidence that all quantum machine learning is ineffective.

These are classical simulations, not quantum-hardware tests. They cannot demonstrate a hardware speedup, and simulating circuits over image patches can be substantially slower than ordinary convolutions. The initial comparison is a single seed with a fixed optimizer/rate and epoch budget, not a repeated-trial study. Do not use the held-out test set to select a model.
