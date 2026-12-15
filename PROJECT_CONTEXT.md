# Project Context: Real-Time Vehicle & Road-Damage Detection with Tracking

## 1. Goal & Target Hardware
- **Goal:** Detect vehicles and road damage (potholes/cracks) in Bangladesh dashcam/roadside video, track objects across frames with persistent **ByteTrack** IDs, and output annotated video + counts. *(GPS logging and severity estimation are deferred to V2.)*
- **Target Inference Hardware (CPU-only, no discrete GPU):**
  - Desktop: **Intel Core i5-13500** CPU
  - Laptop: **HP EliteBook 885 G8 (AMD Ryzen 5 PRO 5650U)** CPU
- **Training:** Google Colab (T4 GPU), exported to **OpenVINO** (FP32 & INT8) for local CPU speed.

## 2. Architecture
- **Two-Model Modular Pipeline (current):**
  - **Vehicle Branch:** Runs on wide/full frame (`conf ~0.35`) → ByteTrack A.
  - **Road-Damage Branch:** Runs on full frame or optional lower-55% road ROI crop (`conf ~0.25`) → ByteTrack B.
- **Why `YOLO26n` + OpenVINO:** `yolo26n` is NMS-free and DFL-free, giving high CPU throughput (`46.27 FPS` INT8 / `29.40 FPS` FP32 benchmarked on 30 test images on the i5-13500).
- **Fallback if Ryzen 5650U is too slow in dual mode:** Auto-label vehicles on the road-damage dataset and train one unified `yolo26n` model (~2x faster on CPU).

## 3. Trained & Pretrained Models Available
| Role | Folder | Architecture / Classes | Status |
|---|---|---|---|
| **Vehicles (Primary)** | `yolo_runs/ods_new_yolo26n_640/weights/` | `YOLO26n` (17 BD classes: Car, CNG, Rickshaw, Bus, Truck, Motorbike, etc.) | Trained to Epoch 44 (`mAP50=0.8595`, `P=0.8446`, `R=0.7828`); `best.pt`, OpenVINO FP32 & INT8 ready |
| **Road Damage (Primary)** | `yolo_runs/road_damage_yolo26n_640/weights/` | `YOLO26n` (1 class: `Pothole-Detection`, Mendeley BD dataset) | Trained; `best.pt`, OpenVINO FP32 & INT8 ready |
| **Road Damage (Alt 1)** | `pretrained_rdd2022_yolov8n/` | `YOLOv8n` (`dronefreak/rdd2022-yolov8n`, 4 classes: `longitudinal_crack`, `transverse_crack`, `alligator_crack`, `pothole`) | Downloaded + OpenVINO exported |
| **Road Damage (Alt 2)** | `pretrained_github_model/` | `YOLOv8s` (`Tanvir-Pandit/Road-Damage-with-YOLOv8`, 2 classes: `Cracks`, `pothole`, trained 25 ep @ 800px) | Downloaded + OpenVINO exported |

## 4. Datasets & Key Files
- `ODS_New/` — 17,326 eye-level BD road images (`13,860` train / `1,735` valid / `1,731` test), `17` classes. Viewer: `ODS_New_viewer.html`.
- `Bangladesh Road Damage Detection Dataset/Bangladesh-Road-Damage-Dataset/` — `1,406` images (`640x640`; `984` train / `281` valid / `141` test), `1` class (`Pothole-Detection`), ~50% clean-road negatives.
- `app.py` + `static/index.html` — FastAPI web UI (`http://127.0.0.1:8000`) supporting Vehicles Only, Road Damage Only, or Both Together + ByteTrack + local video scan + MP4 output (`outputs/`).
- `track_vehicles.py` — CLI OpenVINO + ByteTrack runner and FPS benchmark tool.
- `ODS_New_Colab_EDA_Train_OpenVINO.ipynb` & `Road_Damage_Colab_EDA_Train_OpenVINO.ipynb` — Colab EDA, training, F1/mAP analytics, and OpenVINO export notebooks.

## 5. How to Run & Next Steps for Any Agent
1. **Environment:** `.venv\` (Python 3.13 with `ultralytics`, `openvino`, `opencv-python`, `lap`, `fastapi`, `uvicorn`).
2. **Start Web UI:**
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```
   Open `http://127.0.0.1:8000`.
3. **Next Steps:**
   - Compare the 3 road-damage models (`road_damage_yolo26n_640`, `pretrained_rdd2022_yolov8n`, `pretrained_github_model`) on real Bangladesh dashcam clips (`tareno-media.mp4`, `crack.mp4`, `sample_video.mp4`).
   - Benchmark combined dual-model (`both`) FPS on the **Ryzen 5650U** laptop; optimize (ROI crop, INT8, or single-model merge) if needed.
   - *(V2)* Add GPS sync and perspective-normalized severity scoring.
