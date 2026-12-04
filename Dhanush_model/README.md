# Construction-PPE YOLO11n Model Package

A self-contained, portable model package for construction and industrial personal protective equipment (PPE) detection, developed as the perception component for the **Smart Factory Monitoring** platform.

This package contains the trained YOLO11n checkpoint, configuration files, class mappings, a modular inference interface, test samples, evaluation benchmarks, and integration guidelines.

---

## 1. Folder Structure

```
shareable_construction_ppe_model/
├── model/
│   └── best.pt               # Trained YOLO11n weights checkpoint (~5.47 MB)
├── config/
│   ├── class_mapping.json    # Exact 11-class mapping with IDs (0 to 10)
│   └── model_config.json     # Architecture, hyperparameters, and runtime metadata
├── samples/
│   └── gemini.mp4            # Reproducible 240-frame synthetic factory test video
├── inference.py              # CLI inference engine for images, videos, and webcams
├── requirements.txt          # Python package dependencies
├── README.md                 # Package documentation and integration guide
├── MODEL_EVALUATION.md       # Held-out test split and video evaluation benchmarks
├── DATASET_LICENSE           # Original dataset license (GNU AGPLv3)
└── SHA256SUMS.txt            # Cryptographic checksums for package integrity
```

---

## 2. Installation (Windows PowerShell)

Follow these steps to set up the runtime environment on another computer:

### Step 1: Create a Python Virtual Environment
Ensure Python 3.11 (tested on Python 3.11.9) is installed.
```powershell
python -m venv .venv
```

### Step 2: Activate the Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install PyTorch
Install the PyTorch build appropriate for your target machine's hardware:

- **For NVIDIA GPU with CUDA 12.4 (Recommended for GPU acceleration):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```

- **For CPU-only environments:**
  ```powershell
  pip install torch torchvision
  ```

### Step 4: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 5: Verify CUDA Acceleration
Check that PyTorch correctly detects your GPU (if applicable):
```powershell
python -c "import torch; print('PyTorch Version:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 3. Running Inference (`inference.py`)

`inference.py` provides a unified, portable interface supporting images, directories, video files, and live webcams.

### Command-Line Arguments
| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `-i`, `--input` | String | *(Required)* | Path to image, video, image directory, or webcam index (`0`) |
| `-m`, `--model` | String | `model/best.pt` | Path to YOLO11n checkpoint |
| `-c`, `--conf` | Float | `0.25` | Confidence threshold for detections |
| `--iou` | Float | `0.45` | Non-Maximum Suppression (NMS) IoU threshold |
| `--imgsz` | Integer | `1280` | Input image resolution for inference |
| `-d`, `--device` | String | `auto` | Device selection (`cuda`, `cpu`, `0`) |
| `-o`, `--output-dir` | String | `output` | Directory where results will be saved |
| `--save-annotated` | Flag | `True` | Save annotated visual media with bounding boxes |
| `--no-save-annotated`| Flag | - | Disable visual media output |
| `--save-txt` | Flag | `False` | Export normalized YOLO-format `.txt` labels |
| `--class-mapping` | String | `config/...` | Path to class mapping JSON |

---

### Command Examples

#### 1. Testing a Single Image
```powershell
python inference.py --input path/to/image.jpg
```

#### 2. Testing a Video (Sample Video)
```powershell
python inference.py --input samples/gemini.mp4
```

#### 3. Running with GPU Acceleration (CUDA)
```powershell
python inference.py --input samples/gemini.mp4 --device 0
```

#### 4. Running on CPU
```powershell
python inference.py --input samples/gemini.mp4 --device cpu
```

#### 5. Adjusting Confidence and NMS IoU Thresholds
```powershell
python inference.py --input samples/gemini.mp4 --conf 0.35 --iou 0.50
```

#### 6. Exporting YOLO Predictions & Labels (with Confidence Scores)
```powershell
python inference.py --input samples/gemini.mp4 --conf 0.25 --iou 0.45 --save-txt --output-dir results/gemini_run
```
*Labels are saved under `results/gemini_run/labels/` in the format:*  
`<class_id> <x_center> <y_center> <width> <height> <confidence>`

#### 7. Live Webcam Stream Inference
```powershell
python inference.py --input 0
```

---

## 4. Class Mapping

The model classifies 11 distinct categories. **Downstream integrations must preserve these exact class IDs and names:**

```json
{
  "0": "helmet",
  "1": "gloves",
  "2": "vest",
  "3": "boots",
  "4": "goggles",
  "5": "none",
  "6": "Person",
  "7": "no_helmet",
  "8": "no_goggle",
  "9": "no_gloves",
  "10": "no_boots"
}
```

> **Critical Notice**: Do not reorder, merge, or change these IDs. The model's final classification layer outputs logits mapped directly to indices `0` through `10`.

---

## 5. Integration Guide for Python Backends

To embed the model directly into an application or backend pipeline, use the Ultralytics Python API.

### Minimal Working Example
```python
from pathlib import Path
from ultralytics import YOLO

# 1. Load model checkpoint (use relative or configured path)
model_path = Path("model/best.pt")
model = YOLO(str(model_path))

# 2. Execute inference on image or video frame
results = model.predict(
    source="samples/gemini.mp4",
    imgsz=1280,
    conf=0.25,
    iou=0.45,
    verbose=False
)

# 3. Parse detections
for result in results:
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            # Normalized coordinates (x_center, y_center, width, height)
            xywhn = box.xywhn[0].tolist()
            # Absolute pixel coordinates (x1, y1, x2, y2)
            xyxy = box.xyxy[0].tolist()
            # Class ID and Name
            cls_id = int(box.cls.item())
            cls_name = model.names[cls_id]
            # Confidence score
            confidence = float(box.conf.item())

            print(f"Detected {cls_name} ({cls_id}) with {confidence:.2f} at {xyxy}")
```

### Architectural Separation of Responsibilities
This model functions strictly as an **object detection perception layer**. It produces individual bounding boxes for workers and safety gear.

The downstream system is responsible for:
1. **Person-to-PPE Association**: Geometrically mapping detected helmets, vests, and gloves to specific worker bounding boxes using spatial overlap / IoU.
2. **Worker-Level Compliance**: Applying safety policies (e.g. "Worker in Zone A must wear a helmet and vest").
3. **Temporal Tracking**: Maintaining worker identities across frames using algorithms like ByteTrack to prevent flickering alerts.
4. **Violation Deduplication & Recovery**: Enforcing debounce time windows before firing alerts and recognizing safety compliance restoration.
5. **Persistence & Alerts**: Storing incidents in a database or publishing via WebSockets/REST APIs.

---

## 6. Sample Artifacts & Reproducibility

- `samples/gemini.mp4`: A 240-frame synthetic factory video provided for functional testing and calibration.
- **Annotated Video (`gemini_annotated.mp4`)**:  
  In accordance with package integrity requirements, no synthetic or unverified `.mp4` file was fabricated. The previous validation run produced `gemini.avi`. You can generate the official playable MP4 at any time by running:
  ```powershell
  python inference.py --input samples/gemini.mp4 --conf 0.25 --iou 0.45 --output-dir output
  ```
  The resulting annotated video will be saved to `output/media/gemini_annotated.mp4`.

---

## 7. Known Limitations & Operating Boundaries

1. **Direct Negative PPE Classes**: Classes representing the absence of equipment (`no_helmet`, `no_goggle`, `no_gloves`, `no_boots`) exhibited low precision and recall on the held-out test set due to extreme sparsity in the training annotations. **Do not rely on direct `no_*` detections for safety decisions.** Implement geometric absence logic (e.g., Worker present + No associated helmet = Violation).
2. **Not a Certified Life-Safety System**: This model is an automated monitoring aid. It is not certified as an industrial life-safety or fail-safe compliance system.
3. **Real-World Domain Shift**: The model was trained on construction PPE data. Novel factory environments with atypical camera angles, heavy backlighting, or specialized uniforms require domain adaptation and calibration.
4. **Threshold Tuning**: A confidence threshold of `0.25` with NMS IoU of `0.45` at `imgsz=1280` provides the optimal balance of recall and precision observed during tuning. Higher thresholds significantly reduce small-object recall (e.g., goggles and gloves).
5. **PPE Detection != Worker Safety**: Detecting PPE in a frame does not verify that the worker is wearing it correctly or that it meets site-specific safety ratings.

---

## 8. Dataset Provenance & Licensing

The model was trained on the Construction-PPE dataset.
- **License**: The original dataset is distributed under the **GNU Affero General Public License v3.0 (AGPLv3)**.
- **Full License Text**: See `DATASET_LICENSE` in this package.
- **Redistribution Notice**: If integrating or redistributing this model in a network-accessible service, review AGPLv3 terms regarding source code availability and copyleft requirements.
