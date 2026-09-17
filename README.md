# Task A — Solar Filament Segmentation

This repository contains the implementation for **Task A of the Prepathon Computer Vision Challenge**, focused on automatic segmentation of solar filaments in full-disk H-alpha images using the MAGFiLO dataset.

**Workflow:** Image & annotation preparation → U-Net segmentation → probability thresholding → connected-component post-processing → pixel/object-level evaluation.

### Repository Files

* **`TaskA_complete_submission.ipynb`** — Complete implementation, including dataset loading, U-Net model, training, prediction, post-processing, ablation studies, evaluation metrics, visualizations, and model saving.
* **`src/dataset.py`** — Custom PyTorch dataset for loading images and corresponding masks.
* **`src/generate_masks.py`** — Generates segmentation masks from annotation data.
* **`src/mask.py`** — Mask processing utilities.
* **`models/filament_unet_baseline.pth`** — Trained U-Net model weights.
* **`TaskA.pdf`** — Final project report containing the methodology, experiments, results, analysis, limitations, and future improvements.

### Model & Training

A compact U-Net is trained for binary segmentation using **BCE + Dice Loss**, Adam optimizer, learning rate `0.001`, batch size `4`, `15` epochs, and `256×256` input images.

### Evaluation

The implementation includes **Dice, IoU, Precision, Recall, Hit Rate, Miss Rate, AP@IoU, and MIoU**, along with threshold and connected-component area ablation experiments.

The MAGFiLO dataset is not included in this repository because of its size.
