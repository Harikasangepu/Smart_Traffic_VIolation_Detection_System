# 🚔 TrafficEye AI — Real-Time Traffic Violation Detection System

A complete Python project for detecting two-wheeler traffic violations in real time using **YOLOv8**, **EasyOCR**, and **Streamlit**.

---

## 📦 Features

| Feature | Description |
|---|---|
| 🪖 Helmet Detection | Checks only the **driver** for helmet; pillion is ignored |
| 👥 Triple Riding | Flags more than 2 riders on one bike |
| 🔢 Number Plate OCR | Reads plate text via EasyOCR — only on violation |
| 💾 Violation Storage | Saves to CSV (or MySQL) with all metadata |
| 📄 Challan PDF | Auto-generates a downloadable PDF challan |
| 🖥️ Streamlit UI | Live webcam feed with real-time overlays |

---

## 🗂 Project Structure

```
traffic_violation_system/
│
├── app.py                  # 🚀 Main Streamlit application
├── demo_test.py            # 🧪 Headless demo / unit test
├── requirements.txt        # 📦 Python dependencies
│
├── utils/
│   ├── __init__.py
│   ├── detection.py        # YOLOv8 detection + violation logic
│   ├── ocr.py              # EasyOCR number plate reader
│   ├── database.py         # CSV / MySQL persistence
│   ├── challan.py          # PDF challan generator
│   └── screenshot.py       # Annotated frame saver
│
├── models/                 # (Optional) Fine-tuned .pt model weights
│   ├── helmet_detector.pt  # Custom helmet model (optional)
│   └── plate_detector.pt   # Custom plate model (optional)
│
├── screenshots/            # Auto-saved violation images
│
├── database/
│   ├── violations.csv      # Auto-created violation log
│   └── challans/           # PDF challans saved here
│
├── static/                 # CSS / JS assets (if needed)
└── templates/              # HTML templates (if extending to Flask)
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.9 or higher
- pip
- Webcam (or USB camera)

### Step 1 — Clone / download the project

```bash
git clone https://github.com/your-repo/traffic_violation_system
cd traffic_violation_system
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will automatically download `yolov8n.pt` (~6 MB) and the EasyOCR models (~100 MB). An internet connection is required on first launch.

### Step 4 — (Optional) Add fine-tuned models

Place custom YOLO `.pt` files in the `models/` folder:

| File | Purpose |
|---|---|
| `models/helmet_detector.pt` | Detects helmets with class `0 = helmet` |
| `models/plate_detector.pt` | Detects number plates with class `0 = plate` |

If absent, the system uses built-in heuristics (skin-colour analysis for helmets, edge-detection for plates).

---

## 🚀 Running the Application

### Option A — Full Streamlit UI

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

1. Select camera index (0 = default webcam)
2. Adjust confidence threshold with the slider
3. Click **▶ Start Detection**
4. Violations are shown in real time with red bounding boxes
5. Challans are auto-generated and appear as a popup with PDF download

### Option B — Demo / headless test (no webcam needed)

```bash
python demo_test.py
```

This creates a synthetic frame, runs OCR, saves to CSV, and generates a PDF challan — perfect for testing without hardware.

---

## 🛢 Database Options

### CSV (Default — no setup needed)

Records are saved to `database/violations.csv` automatically.

### MySQL (Optional)

1. Create a database: `CREATE DATABASE traffic_violations;`
2. Edit `utils/database.py`:
   ```python
   USE_MYSQL   = True
   DB_HOST     = "localhost"
   DB_USER     = "root"
   DB_PASSWORD = "your_password"
   DB_NAME     = "traffic_violations"
   ```
3. The table is auto-created on first save.

---

## 💰 Fine Rules

| Violation | Fine Amount |
|---|---|
| Driver without helmet | ₹ 500 |
| Triple riding (> 2 riders) | ₹ 1,000 |
| Both violations together | ₹ 1,500 |

---

## 🧠 Detection Logic

```
For each frame:
  1. YOLO detects: motorcycles, persons
  2. Persons are matched to their bike by bounding-box overlap
  3. Driver = person with the highest y2 (lowest on screen / closest to road)
  4. Helmet check runs ONLY on the driver's head region (top 30% of their box)
  5. Pillion riders are annotated but NOT checked for helmets
  6. Triple riding = more than 2 persons matched to the same bike
  7. On any violation → plate OCR runs → record saved → PDF challan generated
```

---

## 📸 Output Examples

- **Green box** = Driver with helmet detected ✅
- **Red box** = Driver without helmet ❌
- **Orange box** = Pillion / passenger (not checked)
- **Yellow box** = Number plate region
- **Red banner** = Violation type + fine amount

---

## 🔧 Configuration

All key settings live at the top of each module:

| File | Setting | Default |
|---|---|---|
| `utils/detection.py` | `conf_thresh` | 0.40 |
| `utils/database.py` | `USE_MYSQL` | `False` |
| `utils/database.py` | `CSV_PATH` | `database/violations.csv` |
| `utils/screenshot.py` | `SCREENSHOT_DIR` | `screenshots/` |
| `utils/challan.py` | `CHALLAN_DIR` | `database/challans/` |

---

## ⚠️ Disclaimer

> This is a **demonstration / educational project only**.
> No real government or law-enforcement integration exists.
> All challans are simulated and have no legal standing.
> The system is designed to showcase AI-powered computer vision techniques.

---

## 📚 Tech Stack

| Component | Library |
|---|---|
| Object Detection | [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) |
| Video Processing | [OpenCV](https://opencv.org/) |
| OCR | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| Web UI | [Streamlit](https://streamlit.io/) |
| PDF Generation | [ReportLab](https://www.reportlab.com/) |
| Data Storage | CSV / MySQL |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `Camera not found` | Try camera index 1 or 2 in the sidebar |
| `YOLO model slow` | Lower confidence threshold; use GPU if available |
| `EasyOCR slow` | Normal on first run; it caches models after first load |
| `No violations detected` | Ensure a motorcycle is visible; lower confidence slider |
| `PDF generation error` | Run `pip install reportlab` |
