# Industrial Silicon Wafer Defect Classification & Edge Benchmarking

End-to-end computer vision pipeline for classifying semiconductor wafer map defect patterns using **OpenCV**, **PyTorch (ResNet18)**, and **ONNX Runtime** for real-time edge inference [0.1.6].

## Project Overview
Automated optical inspection in semiconductor manufacturing requires high defect detection recall (preventing defective wafers from escaping) and low-latency inference suitable for edge hardware. Using the **WM811k Silicon Wafer Map Dataset** (902 images across 9 defect classes) [0.1.6], this project implements:
1. **Domain-Specific OpenCV Preprocessing:** Upscaling `32x32` wafer maps to `128x128` via `INTER_NEAREST` to preserve crisp silicon die boundaries without interpolation blur, followed by `3x3` median filtering (`cv2.medianBlur`) to suppress isolated single-pixel noise while preserving geometric defect structures [0.1.6].
2. **Geometry-Aware Training:** Stratified 70/15/15 train/validation/test split with circular-invariant data augmentations (random flips and 90° rotations) to preserve radial and edge defect geometry [0.1.6].
3. **Edge Deployment Optimization:** Model export to **ONNX** (`opset 18`) and CPU latency benchmarking via **ONNX Runtime** [0.1.6].

## Results & Evaluation

### Held-Out Test Set Performance (`n = 136`)
* **Overall Test Accuracy:** **89.0%** (Macro F1: **0.887**) [0.1.6]
* **Zero Defect Escapes (`none` class):** **1.000 Precision / 1.000 Recall** — 100% of defective wafers were separated from clean wafers without false negatives [0.1.6].
* **Error Analysis:** Lowest recall occurred on `Local` (11/15 = 0.733) and `random` (11/15 = 0.733), where high-density `random` speckle patterns occasionally overlapped visually with `near full` defects (3 misclassifications) and small `Local` clusters dispersed across `Center`, `Donut`, `Scratch`, and `random` at `32x32` grid resolution.

![Confusion Matrix](wafer_confusion_matrix.png)

### OpenCV Preprocessing Visual Check
![OpenCV Preprocessing](opencv_preprocessing_comparison.png)

* **Visual Inspection Note:** Because the raw `32x32` wafer maps were upscaled 4x to `128x128` via `INTER_NEAREST` first, each original silicon die became a `4x4` pixel block. Applying a `3x3` median filter afterward smoothed block edges slightly rather than removing full `4x4` die blocks, meaning the primary performance gain comes from resolution preservation (`INTER_NEAREST`) for ResNet18's spatial downsampling layers rather than aggressive denoising.

### Edge Inference Benchmark (Single-Image CPU Latency, 500 Runs)
| Runtime Engine | Mean Latency | Throughput | Speedup |
| :--- | :---: | :---: | :---: |
| PyTorch (CPU) | 25.38 ms / wafer | 39.4 FPS | 1.00x (Baseline) [0.1.6] |
| **ONNX Runtime (CPU)** | **14.69 ms / wafer** | **68.1 FPS** | **1.73x faster** [0.1.6] |

## Tech Stack
* **Computer Vision & Image Processing:** OpenCV (`cv2`), NumPy, Matplotlib [0.1.6]
* **Deep Learning & Optimization:** PyTorch, Torchvision (`ResNet18`), ONNX, ONNX Runtime [0.1.6]
* **Evaluation:** scikit-learn, Seaborn [0.1.6]
