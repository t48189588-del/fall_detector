# Fall Detector

Real-time computer vision fall detection system using Python and OpenCV. The application analyzes live camera streams (e.g., V4L2 webcams), performs adaptive background subtraction, tracks moving object centroids, and classifies falling motions based on vertical velocity and downward trajectory vectors.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Architecture](#project-architecture)
- [System Requirements](#system-requirements)
- [Quick Start](#quick-start)
  - [Local Setup](#local-setup)
  - [Dev Container Setup](#dev-container-setup)
- [Configuration (`config.yaml`)](#configuration-configyaml)
- [Usage](#usage)
  - [Camera Diagnostic Test](#1-camera-diagnostic-test)
  - [Running Fall Detector](#2-running-fall-detector)
- [JSON Event Output Schema](#json-event-output-schema)
- [Troubleshooting](#troubleshooting)

---

## Overview

The **Fall Detector** system processes low-latency MJPEG video streams to detect sudden downward accelerations or falling objects in real time. It uses adaptive background subtraction (`cv2.accumulateWeighted`) and morphological filtering to isolate motion, tracks objects across frames using Euclidean distance matching, and triggers structured JSON alerts when downward velocity criteria are met.

---

## Key Features

- **Low Latency Capture**: Configurable V4L2 camera capture with forced MJPEG format and minimum frame buffer size.
- **Adaptive Background Modeling**: Dynamic scene learning with configurable warmup periods and learning rate adjustment.
- **Euclidean Motion Tracking**: Multi-object tracking with centroid history, velocity ($v_x, v_y$), and acceleration ($a_x, a_y$) calculations.
- **Trajectory Classification**: Rule-based fall detection based on downward vertical speed and directional movement ratios.
- **JSON Event Streaming**: Outputs machine-readable event payloads to stdout for integration with alerting services or downstream edge nodes.
- **Interactive Visual Debugging**: Real-time visual overlays displaying bounding boxes, tracking IDs, velocity metrics, and binary motion masks.

---

## Project Architecture

```
fall_detector/
├── fall_detector.py       # Core detector application (capture, tracking, fall detection, JSON stream)
├── camera_test.py         # Hardware test utility for V4L2 camera diagnostics & FPS testing
├── config.yaml            # Runtime configuration parameters
├── requirements.txt       # Python package dependencies
├── .gitignore             # Git ignore rule definitions
└── .devcontainer/
    ├── devcontainer.json  # VS Code Dev Container environment configuration
    └── Dockerfile         # Dockerfile with system dependencies and OpenCV libraries
```

---

## System Requirements

- **Operating System**: Linux (required for V4L2 video devices)
- **Python**: Version 3.8 or higher
- **Video Device**: V4L2-compatible USB camera or capture device (e.g., `/dev/video4`)
- **System Libraries**: `libgl1-mesa-glx`, `libglib2.0-0`, `libsm6`, `libxrender1`, `v4l-utils`

---

## Quick Start

### Local Setup

1. **Clone repository and navigate to directory**:
   ```bash
   cd fall_detector
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install system packages** (Ubuntu/Debian):
   ```bash
   sudo apt update
   sudo apt install -y libgl1-mesa-glx libglib2.0-0 v4l-utils
   ```

### Dev Container Setup

If using **VS Code** with the **Dev Containers** extension:
1. Open the project folder in VS Code.
2. When prompted, select **Reopen in Container** (or run `Dev Containers: Reopen in Container` from the Command Palette `Ctrl+Shift+P`).
3. The container will automatically install system packages, Python dependencies, and pass through camera device `/dev/video4`.

---

## Configuration (`config.yaml`)

All operational settings can be tuned via `config.yaml`:

```yaml
camera:
  device: /dev/video4     # V4L2 video device path
  width: 1280             # Capture frame width
  height: 720             # Capture frame height
  fps: 30                 # Target frame rate
  format: MJPG            # Video codec format (MJPG or YUYV)
  buffer_size: 1          # Capture buffer size for minimum latency

background:
  warmup_seconds: 3.0     # Time (s) to learn static background during startup
  learning_rate: 0.0      # Background update rate (0.0 = freeze background)

motion:
  min_area_px: 12         # Minimum contour pixel area to consider
  max_area_px: 300000     # Maximum contour pixel area to consider
  threshold: 25           # Binary difference threshold
  morphology_kernel: 3    # Structuring element size for noise reduction

fall:
  min_vertical_velocity: 80.0    # Minimum downward velocity (px/s) to flag a fall
  min_vertical_ratio: 0.60       # Minimum ratio of vertical to total speed (1.0 = straight down)
  min_track_points: 3            # Minimum points in track required before classification
  max_track_gap_seconds: 0.15    # Max time gap before expiring an inactive track

display:
  enabled: true           # Enable OpenCV GUI windows

output:
  json: true              # Enable JSON output printing
```

---

## Usage

### 1. Camera Diagnostic Test

Run `camera_test.py` to verify camera connectivity, resolution, actual FPS, and frame brightness/contrast metrics:

```bash
python camera_test.py /dev/video4
```

*Press `q` to exit the test.*

### 2. Running Fall Detector

Execute the main detection pipeline:

```bash
python fall_detector.py
```

- During startup, the application performs background acquisition for the configured `warmup_seconds`.
- Green bounding boxes indicate actively tracked motion candidates.
- Red bounding boxes with `FALL #<id>` labels indicate a detected fall event.
- Press `q` while focused on a video window to quit.

---

## JSON Event Output Schema

When a fall event is triggered, a single-line JSON payload is printed to `stdout`:

```json
{
  "event": "falling_object",
  "timestamp": 1723500000.123,
  "track_id": 1,
  "camera": {
    "width": 1280,
    "height": 720
  },
  "position_px": {
    "x": 640.0,
    "y": 360.0
  },
  "position_normalized": {
    "x": 0.500000,
    "y": 0.500000
  },
  "velocity_px_s": {
    "x": 12.30,
    "y": 145.80
  },
  "acceleration_px_s2": {
    "x": 1.20,
    "y": 850.50
  },
  "bbox": {
    "x": 600,
    "y": 300,
    "width": 80,
    "height": 120
  },
  "confidence": 0.825
}
```

---

## Troubleshooting

- **Camera standard open error (`Could not open camera: /dev/video4`)**:
  - Verify that the camera device is plugged in and check available devices using `v4l2-ctl --list-devices` or `ls -l /dev/video*`.
  - Update `camera.device` in `config.yaml` to match your target camera node.
  - Ensure your user has permissions to access video devices (`sudo usermod -aG video $USER`).
- **GUI window error (`cv2.error: qt.qpa.plugin: Could not load...`)**:
  - Ensure X11 display forwarding is active if running remotely or inside Docker (`export DISPLAY=:0`).
  - Set `display.enabled: false` in `config.yaml` to run in headless mode.
