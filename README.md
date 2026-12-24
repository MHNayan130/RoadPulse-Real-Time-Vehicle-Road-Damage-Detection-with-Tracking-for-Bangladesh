# Real-Time Bangladesh Vehicle & Road-Damage Detection with ByteTrack

A CPU-optimized computer vision system for detecting **Bangladesh road vehicles (17 classes)** and **road damage (4 CRDDC classes)** in dashcam/roadside video, tracking objects across frames with persistent **ByteTrack** IDs, and exporting annotated MP4 videos through a **FastAPI** web UI.

Built with **Ultralytics YOLO26n / YOLOv8n**, **OpenVINO (FP32 & INT8)**, **ByteTrack**, and **FastAPI**.

---

## Features

- **Dual-Branch Modular Pipeline:**
  - **Vehicles Only:** 17 Bangladesh vehicle/road-user classes (`Car`, `CNG`, `Rickshaw`, `Bus`, `Truck`, `Motorbike`, etc.).
  - **Road Damage Only:** 4 CRDDC pavement distress classes (`Longitudinal Crack (D00)`, `Transverse Crack (D10)`, `Alligator Crack (D20)`, `Pothole (D40)`).
  - **Both Together:** Runs vehicle detection and road-damage detection simultaneously with independent **ByteTrack** trackers and separate live class-count panels (**Road Condition Detected** and **Vehicle Detected**).
- **CPU-First OpenVINO Inference:** Supports **OpenVINO INT8**, **OpenVINO FP32**, and **PyTorch (`.pt`)** weights.
- **Road ROI Crop Option:** Optional bottom-55% road region-of-interest crop for road-damage inference.
- **Web UI & CLI:**
  - Interactive **FastAPI** web interface (`app.py`) with live MJPEG streaming, confidence sliders, local video auto-discovery, webcam support, and downloadable annotated `.mp4` output (`outputs/`).
  - CLI runner and FPS benchmark tool (`track_vehicles.py`).

---

## Project Structure

```text
Road_Damage_Vehicle_Detection/
├── app.py                              # FastAPI web UI backend & MJPEG streaming
├── track_vehicles.py                   # CLI OpenVINO + ByteTrack runner & FPS benchmark
├── requirements.txt                    # Python dependencies
├── App.bat                             # Windows quick-launch script
├── static/
│   └── index.html                      # Web UI frontend
├── models/
│   ├── vehicle_bd_yolo26n/             # Trained YOLO26n (17 BD classes) + OpenVINO + analytics
│   ├── road_damage_unified_yolo26n/    # Trained YOLO26n (4 CRDDC classes) + OpenVINO + analytics
│   └── road_damage_rdd2022_yolov8n/    # Pretrained RDD2022 YOLOv8n (4 classes) + OpenVINO
├── notebooks/                          # Colab & Kaggle EDA, training, and OpenVINO export notebooks
├── media/                              # Sample dashcam/road videos
├── docs/                               # Project documentation
├── outputs/                            # Annotated MP4 exports
└── uploads/                            # Uploaded media
```

---

## Models & Training Summary

| Model | Architecture | Classes | Validation `mAP@50` | Validation `mAP@50-95` | Formats Included |
|---|---|---|---|---|---|
| **Local BD Vehicle (Nafiz)** | `YOLO26n` | 17 BD classes | `0.8595` (44 epochs) | `0.6383` | `.pt`, OpenVINO FP32, OpenVINO INT8 |
| **Trained Unified RDD (Nafiz)** | `YOLO26n` | 4 CRDDC classes (`D00`, `D10`, `D20`, `D40`) | `0.6304` (50 epochs) | `0.3292` | `.pt`, OpenVINO FP32, OpenVINO INT8 |
| **Pretrained RDD2022 Global** | `YOLOv8n` | 4 RDD2022 classes | — | — | `.pt`, OpenVINO FP32 |

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies

```powershell
cd Road_Damage_Vehicle_Detection
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Run the Web UI

```powershell
.\.venv\Scripts\python.exe app.py
```

Open **`http://127.0.0.1:8000`** in your browser.

*(On Windows, you can also double-click `App.bat` once `.venv` is set up.)*

### 3. Run the CLI Tracker / Benchmark

```powershell
# Benchmark OpenVINO INT8 on test images
.\.venv\Scripts\python.exe track_vehicles.py --model int8 --source benchmark

# Run tracking on a video and save annotated output
.\.venv\Scripts\python.exe track_vehicles.py --model int8 --source media/sample_video.mp4 --save outputs/cli_tracked.mp4
```

---

## Training & Reproducibility

- **`notebooks/Unified_RDD_Kaggle_Train_Eval_OpenVINO.ipynb`**: End-to-end Kaggle notebook that downloads `TamAko783/Unified_Road_Defect_Dataset` from Hugging Face, creates a stratified `train` / `val` / `test` split, runs EDA, trains `YOLO26n`, evaluates on `test`, exports OpenVINO FP32 & INT8, and packages analytics reports.
- **`notebooks/ODS_New_Colab_EDA_Train_OpenVINO.ipynb`** & **`notebooks/ODS_New_Kaggle_Resume_Eval_OpenVINO.ipynb`**: EDA, training, and OpenVINO export notebooks for the 17-class Bangladesh vehicle dataset.
