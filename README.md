# Bird Detector (YOLO26n)

A reproducible computer vision project for single-class bird detection (`bird`) on images and video using **Ultralytics YOLO26n** (`yolo26n.pt`), trained locally and evaluated on a dense, multi-instance bird dataset.

## Project Structure

```text
bird-detector/
├── examples/
│   ├── input.mp4          # Sample input video for inference
│   └── output.mp4         # Annotated output video with bounding boxes, labels, and confidence
├── weights/
│   └── best.pt            # Best trained model checkpoint
├── data_small/                  # Small sample dataset (50 train / 20 valid) for quick smoke tests
│   ├── train/{images,labels}
│   ├── valid/{images,labels}
│   └── data.yaml
├── .gitignore
├── predict_video.py       # Frame-by-frame video inference script
├── README.md
├── requirements.txt
└── train.py               # Training and validation pipeline for YOLO26n
```

## Installation & Quick Start

1. **Clone the repository and enter the project folder:**

```bash
git clone https://github.com/Olena3K/bird-detector.git
cd bird-detector
```

Create and activate a virtual environment:

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```text
ultralytics
opencv-python
pyyaml
```

## Dataset

- **Source:** Roboflow Universe — `zz-pmyka/bird-detection-ojnhy`
- **Task & Label Mapping:** Converted to a single detection class (`0: bird`).
- **Validation Split Characteristics:** 170 validation images containing **2,011 ground-truth bird instances** (~11.8 birds per image on average), featuring many small, distant, or tightly clustered birds.

### Sample dataset included in the repo

To make the project runnable right after cloning, the repository includes a **small sample dataset** in `data/` (**50 training images and 20 validation images**, randomly picked from the full dataset, with single-class labels `nc: 1`, `names: ["bird"]`). It is meant for smoke tests only, so metrics from it will **not** match the table below.

### Full dataset (to reproduce the reported metrics)

1. Download the full dataset from Roboflow Universe (`zz-pmyka/bird-detection-ojnhy`) in **YOLO** format.
2. Replace the contents of `data/` with it, so `data/data.yaml` points to `train/images` and `valid/images`.
3. Run training with the full settings (`--epochs 30`).

## Usage

### 1. Training (`train.py`)

Fine-tune `yolo26n.pt` on the dataset, copy the best checkpoint to `weights/best.pt`, and print validation metrics:

**Quick test (works right after cloning):** to run `train.py` smoothly, a small sample dataset is already included in `data/`. Please run it with **1 epoch**:

```bash
python train.py --epochs 1 --data data_small/data.yaml
```

**Full training** (requires the full dataset, see the Dataset section):

```bash
python train.py --epochs 30 --imgsz 640 --batch 16
```

_(For a quick smoke test during review, pass `--epochs 1`.)_

### 2. Video Inference (`predict_video.py`)

Run inference frame by frame on a video file, draw bounding boxes, class names (`bird`), and confidence scores, and write the annotated result to disk:

```bash
python predict_video.py --input examples/input.mp4 --output examples/output.mp4
```

> Adjust the argument names above if your `predict_video.py` uses slightly different flags.

## Training Experiments & Metrics

Two local training iterations were run on the same single-class bird dataset and evaluated on the validation split (170 images, 2,011 instances).

| Metric            | Run 1 (Baseline) | Run 2 (Second Attempt) | Notes                                                               |
| ----------------- | ---------------- | ---------------------- | ------------------------------------------------------------------- |
| **Precision (P)** | `0.7201`         | `0.7465`               | `+0.0264` higher precision (fewer false positives in Run 2)         |
| **Recall (R)**    | `0.6295`         | `0.6195`               | `-0.0100` slightly lower recall in Run 2                            |
| **mAP@50**        | `0.6600`         | `0.6590`               | Virtually tied (~`0.66` at IoU 0.50)                                |
| **mAP@50-95**     | `0.2437`         | `0.2449`               | `+0.0012` marginally tighter box localization across IoU thresholds |

### Interpreting the Results

- **`mAP@50` around `0.66`** with **`Precision ~0.72–0.75`** and **`Recall ~0.62–0.63`** is a solid baseline for a lightweight `YOLO26n` nano model on a dense, small-object dataset.
- **`mAP@50-95` around `0.244`** is noticeably lower than `mAP@50` because small birds occupy few pixels—minor pixel shifts in predicted box coordinates lower IoU quickly across strict `0.50–0.95` thresholds.

## Observed Problems & Limitations

Visual inspection of validation predictions and output frames highlights several recurring failure modes:

1. **Duplicate bounding boxes on small birds in the sky:** Distant birds spanning very few pixels can produce overlapping or duplicate detections near spatial/feature boundaries, especially at lower confidence thresholds. Tuning the confidence threshold upward during inference (e.g., `--conf 0.30`–`0.40`) helps reduce duplicate or low-confidence boxes.
2. **Merged bounding boxes on birds sitting close together:** When two birds sit side by side or partially overlap in 2D space, the model can predict a single wider bounding box around both birds. Higher input resolution (e.g., `--imgsz 800` or `960`), a larger model variant (such as `yolo26s`), or tighter training annotations can help separate closely spaced birds.
3. **Frame-to-frame jitter on video:** Running detection independently per frame without object tracking can cause brief confidence fluctuations or flickering on small/fast-moving birds.
