## Dog Breed Classification using EfficientNetB0

This project implements an image classification model for dog breed recognition using EfficientNetB0
The model is trained on the Stanford Dogs Dataset dataset.

---

## Project Overview

Framework: TensorFlow / Keras
Model: EfficientNetB0
Image Size: 128 × 128
Batch Size: 64
Epochs: 40
Loss Function: Categorical Crossentropy
Optimizer: Adam
This implementation trains EfficientNetB0 from scratch (weights=None) without transfer learning.

---

## Dataset

The project uses the Stanford Dogs Dataset, which contains:
120 dog breeds
20,580 images
Real-world dog images with large variation in pose, lighting, and background


---

## Data Preprocessing

Images resized to 128×128
Converted to NumPy arrays
Train/Test split (80% / 20%) with stratification
One-hot encoding for labels


## Data Augmentation
The following augmentations are applied:
    Random Rotation
    Random Translation
    Random Horizontal Flip
    Random Contrast Adjustment

---

## Training

The model is trained for 40 epochs using:
Adam optimizer
Categorical Crossentropy loss
Accuracy metric
Training and validation accuracy are plotted after training.


## How to Run

Install dependencies:
    pip install tensorflow keras numpy matplotlib scikit-learn

Update dataset path in the script:
    dataset_name = "your_dataset_path_here"

Run:
    python class_dog_efficient.py


---

## Future Improvements

Use pretrained ImageNet weights (Transfer Learning)
Fine-tuning (freeze _ unfreeze layers)
Add learning rate scheduler
Add early stopping
Use EfficientNetB0 with 224×224 input size
Implement confusion matrix & classification report