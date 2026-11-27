
# 🧠 CNN NanoVision Studio: Multi-Channel Deep Learning & SEM Vision Pipeline

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cnn-nanovision-explainer-yjtetmtkzprrkfc4cy7zvf.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)
![Architecture](https://img.shields.io/badge/CNN-4--Ch_Conv2D_%7C_2D_FFT_%7C_Grad--CAM-00F5D4)
![UI Engine](https://img.shields.io/badge/UI-Dark--Obsidian_Zero--CDN_Canvas-8B5CF6)

An interactive, dark-mode **Computational SEM Microscopy & Convolutional Neural Network (CNN) Forward-Propagation Studio** that visualizes multi-channel spatial feature extraction, nonlinear activations, 2D Fast Fourier Transform (2D FFT) reciprocal-space spectra, and Grad-CAM saliency overlays in real time.

🚀 **Live Interactive Studio:** [Launch CNN NanoVision Studio](https://cnn-nanovision-explainer-yjtetmtkzprrkfc4cy7zvf.streamlit.app/)

---

## ✨ Key Features

### 1. 4-Channel Parallel Conv2D Filter Bank & Custom Kernel Designer
- **Simultaneous Multi-Filter Convolution:** Runs four distinct 3×3 convolution kernels in parallel (**Channel 0: Primary K₀ / Custom**, **Channel 1: Horizontal Sobel G<sub>y</sub>**, **Channel 2: Diagonal Lattice 45°**, and **Channel 3: Laplacian Grain Detector**) across 20×20 nanoscale SEM micrographs.
- **Dynamic Hyperparameter Controls:** Adjust **Stride (S = 1, 2)**, **Padding (`Valid P=0` vs. `Same P=1`)**, **Pooling (`Max 2×2` vs. `Average 2×2`)**, and **SEM Shot Noise (σ)** while watching output tensor shapes and trainable parameter counts update live.
- **Interactive 3×3 Kernel Editor:** Modify custom kernel weights in real time and observe immediate changes across the activation heatmaps.

### 2. Nonlinear Activation Curves, 2D FFT Spectrum & Grad-CAM XAI
- **Real-Time Activation Plotting:** Switch between **ReLU**, **Leaky ReLU (α = 0.15)**, **GELU**, and **Tanh**, accompanied by a live activation curve displaying pre-activation (*z*) vs. post-activation *f(z)* values at the active receptive field.
- **2D FFT Reciprocal-Space Power Spectrum:** Computes and renders the log-magnitude 2D Fast Fourier Transform `|F(u, v)|` alongside the spatial SEM input.
- **Grad-CAM Saliency & Freehand Sensor Grid:** Toggle **Grad-CAM Saliency** overlays to highlight discriminative nanoscale features, or select **Custom Freehand SEM Grid** to draw directly on the dark-mode sensor canvas.

### 3. Nanostructure Morphology Classification & Tensor Export
- **Morphology Inference:** Classifies 1D **SnO₂ Nanowire Networks**, 0D **Au Spherical Nanoparticles**, 2D **WO₃ / Graphene Nanosheets**, and **ZnO Core-Shell Hybrid Composites** with animated Softmax probability bars.
- **Architecture Audit & CSV Export:** Inspect layer-by-layer tensor dimensions and download the normalized SEM micrograph tensor as a `.csv` file.

---

## 🛠️ Local Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/DulsaraPrasad/cnn-nanovision-explainer.git](https://github.com/DulsaraPrasad/cnn-nanovision-explainer.git)
   cd cnn-nanovision-explainer
