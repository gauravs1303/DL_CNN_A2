# Deep Learning Assignment 2 — CNN-Based Vision Tasks

**Author:** Gaurav Sharma | **Entry No:** 2025JRB2022

This repository contains two deep learning pipelines built with PyTorch:
- **Part I** — Bird Image Classification (`bird_classification.py`)
- **Part II** — Cell Semantic Segmentation (`cell_segmentation.py`)

---

## Requirements

```bash
pip install torch torchvision scikit-learn pandas numpy pillow tensorboard
```

---

## Part I: Bird Image Classification

### Overview

A custom residual CNN (`BirdClassifier`) that classifies bird images into **15 categories** across ~12,000 images. The architecture uses residual skip connections with 4 convolutional block layers.

### Dataset Structure

```
dataset/
├── train/
│   ├── image1.jpg
│   └── ...
├── test/
│   ├── image1.jpg
│   └── ...
└── train.csv        # columns: image_name, label
```

### Model Architecture

- **Stem:** Conv2d → BatchNorm → ReLU → MaxPool
- **Layers 1–4:** Residual blocks with progressive channel expansion (32 → 64 → 128 → 256 → 384)
- **Head:** AdaptiveAvgPool → Flatten → Linear(384, 256) → ReLU → Dropout(0.3) → Linear(256, 15)

### Training

```bash
python bird_classification.py \
  --mode train \
  --dataset_path /path/to/dataset \
  --epochs 40 \
  --batch_size 32 \
  --lr 1e-4 \
  --model_save_path models/best_bird_model.pth
```

### Inference

```bash
python bird_classification.py \
  --mode inference \
  --dataset_path /path/to/dataset \
  --model_path models/best_bird_model.pth \
  --output_path predictions.csv
```

Output is a CSV with columns `id` (image filename) and `label` (predicted class).

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--mode` | required | `train` or `inference` |
| `--dataset_path` | required | Root directory of the dataset |
| `--epochs` | 20 | Number of training epochs |
| `--batch_size` | 32 | Batch size |
| `--lr` | 1e-3 | Initial learning rate |
| `--model_save_path` | `best_model.pth` | Where to save the best model |
| `--model_path` | `best_model.pth` | Model to load for inference |
| `--output_path` | `train.csv` | Path to save inference predictions |

### Training Details

- **Loss:** Cross-Entropy with inverse-frequency class weights + label smoothing (0.1)
- **Optimizer:** Adam with weight decay (1e-4)
- **Scheduler:** Cosine Annealing (η_min = 1e-5)
- **Regularization:** Data augmentation, Dropout (0.3), weight decay, early stopping (patience=5)
- **Best config:** LR = 1e-4, batch size = 32, 40 epochs (~90% validation accuracy)

### Monitoring

TensorBoard logs are saved to `logs/`. To view:

```bash
tensorboard --logdir logs/
```

---

## Part II: Cell Semantic Segmentation

### Overview

A U-Net encoder-decoder network for **pixel-wise segmentation** of microscopy cell images into 5 classes:

| Class | Color (RGB) | Label |
|---|---|---|
| Background | (0, 0, 0) | 0 |
| Cell Type 1 | (255, 255, 0) | 1 |
| Cell Type 2 | (255, 0, 0) | 2 |
| Cell Type 3 | (0, 255, 0) | 3 |
| Cell Type 4 | (0, 0, 255) | 4 |

### Dataset Structure

```
dataset/
├── images/
│   ├── cell001.png
│   └── ...
└── masks/
    ├── cell001.png    # RGB-encoded segmentation masks
    └── ...
```

### Model Architecture

- **Encoder:** 4 stages of DoubleConv blocks + MaxPool (64 → 128 → 256 → 512 channels)
- **Bottleneck:** DoubleConv (512 → 1024 channels)
- **Decoder:** 4 stages of TransposedConv upsampling + skip connections + DoubleConv
- **Output:** 1×1 Conv → 5-channel segmentation map

All conv layers are followed by BatchNorm + ReLU. Input images are resized to 256×256.

### Training

```bash
python cell_segmentation.py \
  --mode train \
  --dataset_path /path/to/dataset \
  --model_save_path models/best_unet.pth
```

### Inference

```bash
python cell_segmentation.py \
  --mode inference \
  --dataset_path /path/to/test/images \
  --model_path models/best_unet.pth \
  --output_path /path/to/output/masks
```

Output is per-image RGB segmentation masks saved to the specified directory.

### Key Arguments

| Argument | Description |
|---|---|
| `--mode` | `train` or `inference` (required) |
| `--dataset_path` | Root directory containing `images/` and `masks/` subdirs |
| `--model_save_path` | Path to save the best model checkpoint |
| `--model_path` | Path to load a trained model for inference |
| `--output_path` | Directory to save predicted segmentation masks |

### Training Details

- **Loss:** Cross-Entropy Loss (pixel-wise multi-class classification)
- **Optimizer:** Adam
- **Learning Rate:** 1e-4
- **Batch Size:** 8
- **Epochs:** Up to 40 with early stopping
- **Evaluation Metrics:** Dice Score and IoU (both computed excluding background)
- **Regularization:** BatchNorm, data augmentation (flips, rotations), early stopping

### Data Augmentation (Train only)

- Random horizontal & vertical flips
- Random rotation (0°, 90°, 180°, 270°)
- Resize to 256×256

### Monitoring

TensorBoard logs track Dice score, IoU, training/validation loss, and accuracy per epoch.

```bash
tensorboard --logdir logs/
```

---

## Results Summary

| Task | Best Config | Performance |
|---|---|---|
| Bird Classification | LR=1e-4, BS=32, 40 epochs | ~90% validation accuracy |
| Cell Segmentation | LR=1e-4, BS=8, 40 epochs | Dice ≈ 0.45, IoU ≈ 0.35 |
