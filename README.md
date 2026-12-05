# Real-Time AI Object Detection System

A beginner-friendly Computer Vision web application built with **Python 3.11**, **OpenCV**, **Ultralytics YOLOv8n**, **NumPy**, and **Streamlit**. It detects everyday objects in uploaded images, uploaded videos, and live webcam streams using CPU inference—no GPU, paid API, API key, or custom training required.

---

## Project Overview

This application uses a lightweight pretrained **YOLOv8n** (You Only Look Once, nano variant) model trained on the COCO dataset (80 everyday object classes such as `person`, `car`, `bicycle`, `dog`, `bottle`, `chair`, and `laptop`). Users can interact with the detector through a clean Streamlit dashboard or run a standalone OpenCV webcam script directly from the terminal.

---

## Problem Statement

Detecting and counting everyday objects manually in photos, surveillance clips, or live camera feeds is slow and repetitive. Beginners learning Computer Vision also often face complex setups requiring GPUs, cloud APIs, or dataset labeling before seeing working results. This project solves that by providing a clean, offline-capable CPU object detection dashboard that works immediately out of the box.

---

## Objectives

- Build an accessible, modular Computer Vision project suitable for a college student portfolio and AI/ML internship interviews.
- Support object detection across **images**, **videos**, and **live webcam** streams on standard laptop CPUs.
- Provide clear visual outputs (bounding boxes, labels, confidence scores), per-frame object counts, inference timing, and FPS metrics.
- Handle common failure cases cleanly (invalid files, unavailable webcams, empty detections, and model loading errors) and release media resources properly.

---

## Features

- **Image Object Detection**: Upload JPG, JPEG, PNG, or BMP images (or test with the included sample image) with side-by-side Original vs. Processed previews.
- **Video Object Detection**: Upload MP4, AVI, MOV, or MKV videos (or test with the included sample video) for frame-by-frame detection with Start/Stop controls.
- **Live Webcam Detection**: Stream live camera frames inside Streamlit with Start/Stop buttons, plus a standalone `webcam.py` OpenCV fallback script.
- **Visual Annotations**: Colored bounding boxes with object names and confidence scores drawn cleanly via OpenCV.
- **Per-Frame Analytics**: Displays total detected objects, object-wise counts for the **current image or frame**, inference time (ms), and FPS.
- **Adjustable Confidence Threshold**: Filter detections dynamically from `0.10` to `0.95`.
- **Image Export**: Download annotated images as PNG files.
- **Model Caching**: Automatically downloads `yolov8n.pt` on first run and caches it in memory to avoid repeated loading.

> **Note:** Object counts represent detections in the **current image or video frame** only. This project does not perform multi-frame unique object tracking or cumulative visitor counting.

---

## Technology Stack

- **Language:** Python 3.11
- **Object Detection Model:** Ultralytics YOLOv8n (`yolov8n.pt`, CPU inference)
- **Computer Vision:** OpenCV (`opencv-python`)
- **Web Dashboard:** Streamlit
- **Numerical Processing:** NumPy
- **Testing:** Pytest

---

## System Architecture

```text
+-------------------------------------------------------------------+
|                     User Input (Image / Video / Webcam)           |
+---------------------------------+---------------------------------+
                                  |
          +-----------------------+-----------------------+
          v                                               v
+-------------------------+                     +-------------------+
|   Streamlit UI (app.py) |                     |   CLI (webcam.py) |
|  - Sidebar & Mode Tabs  |                     |  - cv2.imshow()   |
|  - Preview & Metrics    |                     |  - Local Camera   |
|  - PNG Download Button  |                     +---------+---------+
+------------+------------+                               |
             |                                            |
             +--------------------+-----------------------+
                                  v
+-------------------------------------------------------------------+
|                   Detection Engine (detector.py)                  |
|  - load_model()         : Loads & caches YOLOv8n (CPU)            |
|  - decode_image_bytes() : Validates & decodes image uploads       |
|  - detect_objects()     : Runs inference, counts, measures FPS    |
|  - _draw_bounding_boxes(): Draws boxes, class names, confidence   |
|  - encode_image_to_png_bytes(): Prepares processed PNG export     |
+-------------------------------------------------------------------+
```

---

## Project Structure

```text
real-time-ai-object-detection/
├── app.py                  # Streamlit web dashboard
├── detector.py             # Core YOLOv8n & OpenCV detection module
├── webcam.py               # Standalone local OpenCV webcam script
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── INTERVIEW_GUIDE.md      # Beginner-friendly CV & interview Q&A guide
├── .gitignore              # Excludes .venv, *.pt weights, caches, temp files
├── screenshots/            # Application screenshots
├── sample_data/            # Sample image and video for testing
└── tests/                  # Automated pytest test suite
    └── test_detector.py
```

---

## Screenshots

### Streamlit Dashboard — Image Object Detection
![Streamlit Dashboard - Image Object Detection](screenshots/dashboard_image_detection.png)

---

## Installation Instructions (Windows)

1. **Open PowerShell** and navigate to the project directory:
   ```powershell
   cd real-time-ai-object-detection
   ```

2. **Create a Python 3.11 virtual environment** (if not already created):
   ```powershell
   python -m venv .venv
   ```

3. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Commands to Run the Application

### 1. Run the Streamlit Web Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Then open the local URL printed in the terminal (usually `http://localhost:8501`).

### 2. Run the Standalone Local Webcam Script
```powershell
.\.venv\Scripts\python.exe webcam.py
```
Optional flags:
```powershell
.\.venv\Scripts\python.exe webcam.py --camera 0 --conf 0.35
```
Press **`q`** or **`ESC`** to stop and release the camera cleanly.

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Usage Instructions

1. Launch the Streamlit app (`streamlit run app.py`).
2. Use the **Confidence Threshold** slider in the left sidebar (default `0.25`) to control detection sensitivity.
3. Choose a mode:
   - **Image**: Upload a JPG/PNG/BMP file (or tick **Use built-in sample image**), inspect the Original vs. Processed images, view object counts and confidence scores, and click **Download Processed Image (PNG)**.
   - **Video**: Upload an MP4/AVI/MOV/MKV file (or tick **Use built-in sample video**) and click **Start Video Detection** to watch frame-by-frame bounding boxes and per-frame counts. Click **Stop Video Detection** anytime.
   - **Webcam**: Click **Start Webcam** to run live detection in the dashboard, or run `python webcam.py` for direct local OpenCV display.

---

## Limitations

- **Per-frame counts only:** Does not track unique objects across video frames.
- **CPU latency:** Running on CPU avoids GPU requirements, but FPS is lower than GPU-accelerated inference (especially on high-resolution videos).
- **Fixed 80 COCO classes:** Only detects classes included in the pretrained COCO dataset.
- **Browser/Environment webcam limits:** Streamlit webcam mode relies on the host machine's local camera access via OpenCV; remote/headless environments require `webcam.py` on a local machine with a physical camera.

---

## Future Improvements

- Add multi-object tracking (e.g., ByteTrack via `model.track()`) for unique object IDs and cumulative counting.
- Support optional ONNX or OpenVINO export for faster CPU inference.
- Allow exporting annotated processed videos as downloadable `.mp4` files.
- Add optional custom-trained YOLO weights upload for domain-specific object detection.
