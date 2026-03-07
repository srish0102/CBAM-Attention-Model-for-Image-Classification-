# Chihuahua vs. Muffin Classifier with CBAM Attention

This repository contains a PyTorch-based Convolutional Neural Network (CNN) specifically tailored to solve the classic "Chihuahua or Muffin?" computer vision problem. To enhance feature extraction and focus on the most discriminative parts of the images, the architecture integrates a **Convolutional Block Attention Module (CBAM)**.

Project Overview
This project is a foundational Explainable AI (XAI) computer vision experiment built entirely from scratch in PyTorch. The goal is to mathematically implement and visualize a **Convolutional Block Attention Module (CBAM)** before scaling the architecture to handle complex, multimodal physiological time-series data. 

To prove the attention mechanism works, this network is trained on the classic "Chihuahua vs. Muffin" dataset. 

### Why this Dataset?
This dataset is a notorious torture test for standard Convolutional Neural Networks (CNNs) due to extreme inter-class similarity. Both a chihuahua's face and a blueberry muffin share identical global geometry and color palettes (round, brown, with three dark spots). 

While a basic CNN struggles by looking at the whole image, a CBAM-integrated network learns to dynamically apply mathematical weights to specific defining textures (e.g., actively searching for the reflection in a dog's eye vs. the baked texture of a blueberry).

---

## 📐 The Theory & Tensor Mathematics
The network utilizes a custom-built CBAM architecture placed after the primary CNN feature extractors. Given an intermediate feature map $F \in \mathbb{R}^{C \times H \times W}$, the module sequentially computes a 1D channel attention map $M_c \in \mathbb{R}^{C \times 1 \times 1}$ and a 2D spatial attention map $M_s \in \mathbb{R}^{1 \times H \times W}$.



### 1. Channel Attention: "What to look at"
The channel attention module aggregates spatial information using both Global Average Pooling (GAP) and Global Max Pooling (GMP). Both spatial contexts are forwarded to a shared Multi-Layer Perceptron (MLP), merged via element-wise summation, and passed through a sigmoid activation to output channel weights.

$$M_c(F) = \sigma(MLP(AvgPool(F)) + MLP(MaxPool(F)))$$

The input tensor $F$ is then refined by the channel attention map:
$$F' = M_c(F) \otimes F$$

### 2. Spatial Attention: "Where to look"
The spatially refined tensor $F'$ is then passed to the spatial attention module. It applies Average Pooling and Max Pooling along the channel axis, concatenates them to form a comprehensive feature descriptor, and processes them via a $7 \times 7$ convolution.

$$M_s(F) = \sigma(f^{7 \times 7}([AvgPool(F'); MaxPool(F')])$$

The final attention-weighted output is computed as:
$$F'' = M_s(F') \otimes F'$$

## 🧠 Model Architecture

The core model (`ChihuahuaMuffinCNN`) is a custom CNN augmented with attention mechanisms:
1. **Convolutional Layers**: Feature extraction using standard 2D convolutions, ReLU activations, and max pooling.
2. **Channel Attention**: Focuses on "what" is meaningful in the given image by using max-pooling and average-pooling across the spatial dimensions.
3. **Spatial Attention**: Focuses on "where" the meaningful features are located by processing features across the channel dimension.
4. **Fully Connected Layers**: Flattens the attended feature maps for final binary classification.

## 📂 Dataset Structure

The notebook expects the dataset to be organized in the following directory structure:
```text
dataset/
├── train/
│   ├── chihuahua/
│   └── muffin/
└── test/
    ├── chihuahua/
    └── muffin/
```

*(Make sure to update the `BASE_DIR` variable in the notebook's Config cell to match your local dataset path).*

## ⚙️ Requirements

- Python 3.8+
- PyTorch & Torchvision (CUDA supported and recommended for faster training)
- Matplotlib
- NumPy
  ### ⚙️ Hardware-Agnostic Execution & Profiling
  * To ensure deployment viability in resource-constrained Edge environments, the pipeline is engineered with dynamic device routing (`cuda` fallback to`cpu`).        The CBAM tensor math and training loops were successfully executed and profiled across two distinct hardware profiles:
  * **Primary Compute (GPU):** Nvidia RTX 5050 (8GB VRAM) for accelerated batch training and rapid matrix multiplication.
  * **Fallback Compute (CPU):** Intel Core i7-13650HX for baseline inference latency benchmarking and simulating environments lacking dedicated CUDA cores.

## 🚀 Usage

1. Open the Jupyter Notebook: `chihuahua_classifier.ipynb`.
2. Update the `BASE_DIR` in the Configuration cell (**Cell 4**) to point to your local dataset folder.
3. Run the cells sequentially:
    * **Cells 1-6**: Imports, model definition, dataloaders, and configurations.
    * **Cell 7**: Training Loop (Trains the model for 10 epochs by default).
    * **Cell 8**: Saves the trained model weights to `chihuahua_muffin_cbam_model.pth`.
    * **Cell 9**: Evaluates the model and generates visualization plots:
        * `training_curves.png`: Training loss and validation accuracy curves.
        * `sample_predictions.png`: A 3x4 grid showcasing random validation predictions with confidence scores.
    * **Cell 10**: Evaluates the model on the full validation set, prints detailed statistics (Precision, Recall, F1), and plots a heatmap `confusion_matrix.png`.

## 📊 Outputs & Visualizations

After successfully training and evaluating the model, the following artifacts will be generated in your working directory:
- **`chihuahua_muffin_cbam_model.pth`**: Saved state dictionary of the trained model.
- **`confusion_matrix.png`**: A quantitative heatmap evaluating the model's performance metrics across both classes.
- **`sample_predictions.png`**: A qualitative look at the model's predictions (titles are green for correct, red for incorrect).
- **`training_curves.png`**: Visual breakdown of the model's learning progress across epochs.
