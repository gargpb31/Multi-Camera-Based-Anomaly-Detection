# Multi-Camera Anomaly Detection System

**A real-time, dual-camera video anomaly detection system using YOLOv8 tracking, ResNet50 Re-Identification (ReID), and the HSTforU transformer-based reconstruction model.**

---

## Authors

| Name | Roll Number | 
|------|-------------|
| Anshu Kumar | IIT2023107 | 
| Sunny Garg | IIT2023108 | 
| Divyansh Aggarwal | IIT2023111  |

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Hardware Requirements](#hardware-requirements)
3. [Software Requirements](#software-requirements)
4. [Directory Structure](#directory-structure)
5. [Step-by-Step Installation](#step-by-step-installation)
6. [Running the Application](#running-the-application)
7. [Using the Web Interface](#using-the-web-interface)
8. [Module Descriptions](#module-descriptions)
9. [Troubleshooting](#troubleshooting)

---

## Project Overview

This system accepts two synchronized video streams from different camera angles and performs:

- **Object Detection & Tracking** — YOLOv8 detects persons, bicycles, cars, motorcycles, buses, and trucks across both cameras.
- **Cross-Camera Re-Identification (ReID)** — A ResNet50 feature extractor with Hungarian-algorithm matching links the same individual/object across two camera views.
- **Anomaly Detection** — The HSTforU model reconstructs video frames. Low PSNR (Peak Signal-to-Noise Ratio) scores identify anomalous frames. Vehicle classes in pedestrian-only areas are flagged deterministically.
- **Live Web Dashboard** — A Flask-based frontend streams results in real time, displaying bounding boxes, track IDs, class labels, and a live PSNR graph.

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | Intel Core i5 (8th gen) / AMD Ryzen 5 | Intel Core i7 / AMD Ryzen 7 |
| RAM | 8 GB | 16 GB or more |
| GPU | Not required (runs on CPU) | NVIDIA GPU with ≥ 4 GB VRAM (CUDA 11.8+) |
| Disk Space | 5 GB free | 10 GB free |
| OS | Windows 10/11, Ubuntu 20.04+, macOS 12+ | Windows 11 / Ubuntu 22.04 |
| Internet | Required for first-time setup | — |

> **Note:** GPU acceleration is strongly recommended for real-time performance. On CPU, processing will be significantly slower.

---

## Software Requirements

| Software | Version | Notes |
|----------|---------|-------|
| Python | 3.8 – 3.10 | **Do NOT use Python 3.11+** (PyTorch compatibility) |
| pip | Latest | Comes with Python |
| Git | Latest | Optional — for cloning |
| CUDA Toolkit | 11.8 (if using GPU) | Download from nvidia.com |
| cuDNN | Matching CUDA version | Required for GPU training |

### Python Package Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| flask | ≥ 2.3 | Web server |
| torch | ≥ 2.0 | Deep learning framework |
| torchvision | ≥ 0.15 | Image transforms & ResNet50 |
| opencv-python | ≥ 4.8 | Video capture & image processing |
| ultralytics | ≥ 8.0 | YOLOv8 detection & tracking |
| Pillow | ≥ 10.0 | Image I/O |
| numpy | ≥ 1.24 | Numerical operations |
| scipy | ≥ 1.10 | Hungarian algorithm (optional but recommended) |
| mmcv | 1.7.1 | Multi-modal computer vision utilities |
| yacs | ≥ 0.1.8 | Configuration management |
| timm | ≥ 0.9 | PyTorch image models |
| gdown | ≥ 4.7 | Google Drive download utility |

---

## Directory Structure

```
software/
├── app.py                          # Flask web server entry point
├── inference.py                    # HSTforU inference + anomaly scoring
├── tracking.py                     # YOLOv8 tracking + ReID module
├── ckpt.pth                        # Pre-trained HSTforU model checkpoint (~525 MB) — download separately (see Step 6)
├── yolov8n.pt                      # YOLOv8-nano weights (~6 MB)
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── frontend/
│   └── index.html                  # Web UI (single-page app)
├── uploads/                        # Uploaded video files (auto-created)
├── HSTforU/
│   ├── train.py                    # Model training script
│   ├── test.py                     # Model evaluation script
│   ├── configs/
│   │   ├── default.py              # Default configuration
│   │   └── scripts/                # Dataset-specific YAML configs
│   ├── models/
│   │   ├── __init__.py
│   │   ├── enc/                    # Encoder modules (PVT v2)
│   │   ├── dec/                    # Decoder modules (U-Net)
│   │   └── tem/                    # Temporal modules
│   ├── utils/
│   │   ├── anomaly_score.py        # PSNR computation
│   │   ├── checkpoint.py           # Model save/load
│   │   ├── criterion.py            # Loss functions
│   │   ├── logger.py               # Logging utilities
│   │   ├── lr_scheduler.py         # Learning rate scheduling
│   │   └── optimizer.py            # Optimizer builder
│   └── datasets/                   # Dataset loaders
├── generate_notebook.py            # Generates Colab training notebook
└── train_colab_shanghaitech_offline.ipynb  # Offline Colab notebook
```

---

## Step-by-Step Installation

### Step 1 — Install Python 3.9

1. Download Python 3.9 from [python.org](https://www.python.org/downloads/release/python-3913/)
2. During installation, check ✅ **"Add Python to PATH"**
3. Verify installation:
   ```cmd
   python --version
   ```
   Expected output: `Python 3.9.x`

---

### Step 2 — Download / Obtain the Source Code

If you received the code as a ZIP file:
1. Extract the ZIP to a folder, e.g.: `C:\Users\<YourName>\multi_cam_anomaly\`

If using Git:
```cmd
git clone <repository-url>
cd software
```

---

### Step 3 — Create a Virtual Environment (Recommended)

Open a Command Prompt or PowerShell in the `software/` directory and run:

```cmd
python -m venv venv
```

**Activate the virtual environment:**

- **Windows (Command Prompt):**
  ```cmd
  venv\Scripts\activate
  ```
- **Windows (PowerShell):**
  ```powershell
  venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

You should see `(venv)` appear at the start of your prompt.

---

### Step 4 — Install PyTorch

#### Option A — GPU (NVIDIA CUDA 11.8) — Recommended for performance

```cmd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### Option B — CPU only

```cmd
pip install torch torchvision torchaudio
```

Verify PyTorch installation:
```python
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

---

### Step 5 — Install All Other Dependencies

> ⚠️ **Important:** `mmcv` **cannot** be installed with a plain `pip install`. It must be installed using **openmim** (OpenMMLab's official package manager), which automatically downloads the correct pre-built binary for your Python + PyTorch + CUDA combination.

```cmd
# Step 5a — Install all standard packages
pip install flask ultralytics opencv-python Pillow numpy scipy yacs timm gdown

# Step 5b — Install mmcv via openmim (REQUIRED — do NOT use plain pip for this)
pip install openmim
mim install mmcv-full==1.7.1
```

> **Why not `pip install mmcv==1.7.1`?** — `mmcv` contains C++/CUDA extensions. Plain `pip install` tries to compile them from source, which requires Visual Studio build tools, CUDA SDK, and often fails. `openmim` fetches a pre-compiled wheel that matches your exact setup.

> **Note:** If `mim install mmcv-full==1.7.1` fails for your specific setup (e.g., very new PyTorch version), try: `mim install mmcv-full` (without pinning the version).

---


### Step 6 — Download the HSTforU Model Checkpoint

The model checkpoint (`ckpt.pth`, ~525 MB) is **not included** in the source code and must be downloaded separately.

#### Option A — Download Manually (Recommended)

1. Open the link below in your browser:
   > 🔗 **[Download ckpt.pth from Google Drive](https://drive.google.com/file/d/1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt/view?usp=sharing)**
2. Click **"Download"** in the top-right corner of Google Drive.
3. Move the downloaded `ckpt.pth` file into the **`software/`** root directory (same folder as `app.py`).

#### Option B — Download via Terminal using `gdown`

```cmd
pip install gdown
gdown --id 1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt -O ckpt.pth
```

> **Note:** `gdown` is already listed in `requirements.txt`. If you installed all dependencies in Step 5, it is ready to use.

Verify the file is in place:
```cmd
dir ckpt.pth
```
Expected size: approximately **525 MB**.

> **Alternatively**, the application will attempt to auto-download `ckpt.pth` on first launch if it is not found.

---

### Step 7 — Verify YOLOv8 Weights

The file `yolov8n.pt` (~6 MB) should be in the `software/` directory.  
If it is missing, it will be downloaded automatically the first time you run the app.

---

## Running the Application

### Step 1 — Activate Virtual Environment (if not already done)

```cmd
cd path\to\software
venv\Scripts\activate
```

### Step 2 — Launch the Flask Server

```cmd
python app.py
```

Expected output:
```
 * Running on http://0.0.0.0:5000
 * Debug mode: on
```

> The server starts on **port 5000** by default.

### Step 3 — Open the Web Interface

Open your browser and navigate to:
```
http://localhost:5000
```

---

## Using the Web Interface

1. **Upload Two Videos** — Click "Choose File" for **Camera A** and **Camera B** and select your `.mp4` / `.avi` video files.
2. **Start Analysis** — Click the **"Analyze"** button.
3. **View Results** — Watch the live PSNR graph update in real time. Bounding boxes on the video thumbnails show tracked objects, class labels, and track IDs.
4. **Anomaly Flags** — Objects in the VEHICLE_CLASSES (bicycle, car, motorcycle, bus, truck) detected in pedestrian-only areas will be flagged as anomalous with a red bounding box.

---

## Module Descriptions

### `app.py` — Flask Web Server
- Handles file uploads via `/predict_dual` (POST).
- Streams inference results as Server-Sent Events (SSE) via `/stream_dual` (GET).
- Serves the frontend from the `frontend/` directory.

### `inference.py` — HSTforU Inference Engine
- Loads the HSTforU transformer model from `ckpt.pth`.
- Processes dual video frames in a sliding window of 5 frames.
- Computes global PSNR for the live chart.
- Applies class-based anomaly detection (vehicles in pedestrian zones).
- Implements `AdaptiveAnomalyScorer` for z-score based statistical thresholding.

### `tracking.py` — Multi-Camera Tracker
- Runs YOLOv8 detection on both camera frames.
- Extracts ResNet50 appearance embeddings from each detected box.
- Uses the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) to find optimal 1:1 cross-camera ReID matches.
- Assigns stable track IDs shared across both camera views.

### `HSTforU/` — Anomaly Detection Model
- **Architecture:** Hybrid Spatial-Temporal Transformer for Unsupervised anomaly detection.
- **Encoder:** PVT v2 (Pyramid Vision Transformer).
- **Decoder:** U-Net style convolutional decoder.
- **Temporal module:** TimeSformer-inspired temporal attention.
- **Training datasets supported:** UCSD Ped2, CUHK Avenue, ShanghaiTech.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'flask'` | Run `pip install flask` inside the virtual environment |
| `ModuleNotFoundError: No module named 'ultralytics'` | Run `pip install ultralytics` |
| `ModuleNotFoundError: No module named 'mmcv'` | Run `pip install mmcv==1.7.1` |
| `CUDA out of memory` | Reduce video resolution or switch to CPU (`GPUS = 'cpu'` in code) |
| `FileNotFoundError: ckpt.pth` | Download from [Google Drive](https://drive.google.com/file/d/1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt/view?usp=sharing) and place `ckpt.pth` in the `software/` root directory, or run: `gdown --id 1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt -O ckpt.pth` |
| `Port 5000 already in use` | Change port in `app.py`: `app.run(port=5001)` |
| Slow processing on CPU | This is expected; GPU acceleration recommended |
| `scipy not found` warning | Run `pip install scipy` to enable optimal ReID matching |
| Videos not loading in browser | Use `.mp4` files encoded with H.264 codec |

---

## Quick Start Summary

```cmd
# 1. Navigate to project directory
cd path\to\software

# 2. Activate virtual environment
venv\Scripts\activate

# 3. Install dependencies (first time only)
pip install torch torchvision flask ultralytics opencv-python Pillow numpy scipy yacs timm gdown mmcv==1.7.1

# 4. Download the model checkpoint (~525 MB) — one-time step
gdown --id 1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt -O ckpt.pth

# 5. Run the application
python app.py

# 6. Open in browser
# http://localhost:5000
```

---

*IIIT ALLAHABAD — Information Technology*  
*Authors: Anshu Kumar [IIT2023107], Sunny Garg [IIT2023108], Divyansh Aggarwal [IIT2023111]*
