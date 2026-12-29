# Fashion-MNIST CNN Assignment

A convolutional neural network (CNN) project for classifying Fashion-MNIST clothing images with PyTorch. It follows the structure of the companion MLP assignment while replacing the fully connected baseline with convolution and pooling layers.

## Project structure

```text
cnn_fashion/
├── cnn_fashion_mnist.ipynb    # Assignment-style notebook
├── cnn_fashion_mnist.py       # Reproducible training and analysis
├── README.md
└── data/                      # Local Fashion-MNIST IDX files (not committed)
```

The original assignment's report documents are intentionally not copied; they contain assignment-specific results and personal information.

## Setup

Use Python 3.10 or newer with PyTorch, NumPy, pandas, Matplotlib, and scikit-learn installed. On the first run, the script downloads and unpacks the four IDX files from the public [Fashion-MNIST GitHub repository](https://github.com/zalandoresearch/fashion-mnist) into `data/`. An internet connection is only required for this initial download. Dataset files are ignored by Git and are not uploaded to this repository.

## Run

Run the complete baseline, eight-configuration hyperparameter experiment, and validation analysis:

```bash
python cnn_fashion_mnist.py
```

Or open `cnn_fashion_mnist.ipynb` in Jupyter and run its cells. The script uses 50,000 images for training and 10,000 for validation; the official test set is held out until the best validation model is selected. Training runs for 10 epochs per configuration and can take a while on CPU.

## What it covers

- Reads and validates the Fashion-MNIST IDX files.
- Computes normalization statistics from training images only.
- Trains a CNN baseline and compares SGD/Adam, learning rates, and batch sizes.
- Reports training/validation metrics, plots validation accuracy and loss curves, and displays a validation confusion matrix.
- Evaluates the selected model once on the held-out test set.
