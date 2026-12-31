# Fashion-MNIST CNN

An end-to-end, notebook-first PyTorch project for Fashion-MNIST classification. The notebook covers data extraction and preprocessing, baseline training, validation, a controlled convolution-stride and pooling comparison, optimizer hyperparameter experiments, error analysis, and feature extraction from the best validation-selected CNN.

## Project structure

```text
cnn_fashion/
├── cnn_fashion_mnist.ipynb    # Single end-to-end workflow
├── src/
│   ├── config.py              # Dataset and experiment constants
│   ├── data.py                # Downloading, IDX parsing, split creation, loaders
│   ├── preprocessing.py       # Training-split normalization
│   ├── model.py               # CNN architecture, stride/pooling, feature APIs
│   ├── training.py            # Epoch and training loops with best checkpoint
│   ├── evaluation.py          # Predictions and feature extraction
│   └── viz.py                 # Shared notebook plotting helpers
├── results/
│   ├── data_processing/grayscale/
│   ├── training/grayscale/
│   ├── tuning/grayscale/
│   ├── eval/grayscale/
│   └── feature_extraction/grayscale/
├── README.md
└── data/                      # Local Fashion-MNIST files (not committed)
```

## Setup and run

Use Python 3.10 or newer with PyTorch, NumPy, pandas, Matplotlib, and scikit-learn installed. Open `cnn_fashion_mnist.ipynb` from the repository root and run its cells in order. The first run downloads the public Fashion-MNIST IDX files into `data/`; an internet connection is needed only for that download.

The notebook uses a reproducible 50,000/10,000 train/validation split and holds back the official test set until model selection is complete. It trains a baseline and eight configurations for 10 epochs each, so CPU training may take a while.

## CNN and features

The model supports convolution stride 1 or 2 and max or average pooling. Controlled architecture experiments compare those choices with training settings held fixed, followed by separate Adam and SGD learning-rate sweeps. All runs use label-smoothed cross-entropy (`label_smoothing=0.05`); both optimizers require a learning rate, and the notebook compares their validation sensitivity. The best validation checkpoint is then used for the confusion matrix, test evaluation, and validation feature extraction. The extracted feature maps are shaped `(examples, channels, height, width)`; learned 128-dimensional embeddings are shaped `(examples, 128)`.

The notebook saves plots and metrics organized by task and grayscale modality. Feature analysis includes first-layer filter visualizations, activations from both convolution blocks, a PCA projection of embeddings colored by class and marked for errors, and Grad-CAM overlays for correct and incorrect examples. Evaluation adds a ranked view of high-confidence validation mistakes and per-class error summaries, a validation reliability diagram with expected calibration error and multiclass Brier score, and held-out test accuracy under Gaussian noise, rotation, and horizontal translation at increasing severities. Corruption tests are diagnostics on the official test set, not additional model-selection data. Feature artifacts include the selected checkpoint, embeddings and labels for the full validation split, and convolutional maps for representative examples.
