# Pet Segmentation & Breed Classification (U-Net, PyTorch)

A multi-task deep learning project on the **Oxford-IIIT Pet Dataset** that trains a single model to simultaneously:

1. **Segment** the pet from the background (binary pixel-wise mask)
2. **Classify** the breed (37 classes)

Built from scratch in PyTorch, with a U-Net encoder-decoder backbone, an Attention U-Net variant, and several ablation experiments comparing architectures and training choices.

## Features

- **Custom U-Net** with skip connections, used as a shared trunk for two output heads (segmentation + classification)
- **Attention U-Net** variant with attention gates on the skip connections, benchmarked against the vanilla U-Net
- **Joint multi-task loss**: pixel-wise cross-entropy for segmentation + cross-entropy for breed classification
- **Data augmentation pipeline**: random horizontal/vertical flips and rotation, applied consistently to image and mask
- **Ablation studies**:
  - With vs. without data augmentation
  - Three swappable classifier heads on the same encoder bottleneck: a simple MLP head, a MobileNet-style depthwise-separable head, and a DenseNet-style multi-layer head
- **Evaluation metrics**: mean IoU, Dice coefficient, pixel accuracy (segmentation) and accuracy, precision, recall, F1 (classification)
- Training curve plots and a side-by-side bar chart comparing model variants on the test set

## Dataset

[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) — ~7,400 images across 37 cat and dog breeds, each with a corresponding trimap segmentation mask (foreground / background / boundary). Boundary pixels are merged into the foreground class to produce a clean binary mask.

Expected directory layout:

```
.
├── images/                 # JPEG images
├── annotations/
│   └── trimaps/            # PNG trimap masks
└── project.ipynb
```

Images are split **70% train / 15% validation / 15% test**, resized to 256×256, and normalized with ImageNet mean/std.

## Model Architecture

A standard U-Net encoder-decoder (4 encoder blocks, bottleneck, 4 decoder blocks with skip connections) is extended with a classification head branching off the bottleneck features:

- **Segmentation head**: 1×1 conv producing a 2-class pixel-wise mask
- **Classification head**: global pooling + fully-connected layers producing a 37-class breed prediction

The **Attention U-Net** variant replaces plain skip connections with attention gates that learn to weight relevant spatial regions before merging encoder and decoder features.

## Results (Test Set)

| Metric | U-Net | Attention U-Net |
|---|---|---|
| mIoU | 0.8680 | 0.8663 |
| Dice Coefficient | 0.9183 | 0.9143 |
| Pixel Accuracy | 0.9309 | 0.9310 |
| Classification Accuracy | 0.5491 | 0.5591 |
| Classification Precision | 0.5896 | 0.5929 |
| Classification Recall | 0.5606 | 0.5653 |
| Classification F1 | 0.5503 | 0.5511 |

Segmentation performance is strong and comparable between both architectures; breed classification is noticeably harder, as expected for a fine-grained 37-class problem sharing capacity with the segmentation task.

## Requirements

```
torch
torchvision
numpy
pillow
matplotlib
scikit-learn
tqdm
```

## Usage

1. Download the Oxford-IIIT Pet Dataset and place `images/` and `annotations/` in the project root.
2. Open `project.ipynb` and run cells in order:
   - Data exploration & preprocessing
   - U-Net training
   - Attention U-Net training & comparison
   - Augmentation ablation
   - Classifier head ablation
3. Trained weights are saved as `.pth` files (e.g. `unet_best.pth`, `unet_noaug_best.pth`, `clf_simple.pth`, `clf_mobile.pth`, `clf_dense.pth`) for later inference.
4. Use the `demonstrate()` function at the end of the notebook to run inference on a single image and visualize the predicted mask and breed.

## Notes

- Random seed is fixed (42) for reproducibility.
- Training uses Adam optimizer with a ReduceLROnPlateau scheduler (patience=3, factor=0.5) over 25 epochs.
- Combined loss weights segmentation loss at 1.0 and classification loss at 0.5.
