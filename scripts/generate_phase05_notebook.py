"""Generate Notebook 05 (05_TensorRT_Quantization_Modal.ipynb) — Official 2-Model, 4-Engine, 10-Config Scope."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def generate():
    content = [
        ('markdown', '''# 05 — Phase 05: Cloud-Native TensorRT Quantization & Benchmarking (2 Models, 4 Engines, 10 Configs)

## 1. Giới thiệu & Phạm vi chính thức Phase 05
Notebook này là **giao diện cấu hình, giám sát và phân tích kết quả** cho **Phase 05 — TensorRT FP16 & INT8 PTQ Quantization** trên **NVIDIA L4 (Modal Cloud)** và **Dataset CHIRLA + WiseNET V2** (`dataset_hash = e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`).

- **2 mô hình nguồn được lượng tử hóa:** `FT-M` (`yolov8m/best.pt`) và `FT-X` (`yolov8x/best.pt`).
- **4 TensorRT engines chính thức:** `FT-M FP16`, `FT-M INT8`, `FT-X FP16`, `FT-X INT8`.
- **Không export:** `B-X`, `TensorRT FP32`, `YOLOv8n`.
- **Đối chiếu tổng hợp 10 cấu hình:** **6 mô hình PyTorch FP32 từ Phase 04** (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`) + **4 TensorRT engines Phase 05** (`FT-M/FT-X × FP16/INT8`).
- **Cloud-native detached:** Đóng Notebook hoặc tắt máy Windows không làm dừng job trên Modal Cloud.'''),

        ('markdown', '''## 2. Modal Cloud Setup & Model Inventory'''),

        ('code', '''import json
from pathlib import Path

APP_NAME = "chirla-wisenet-v2-phase05-trt"
VOLUME_RUNS = "chirla-wisenet-v2-runs"
VOLUME_PHASE05_DIR = "phase05_quantization"
LOCAL_RESULTS_DIR = Path("../research_data/phase05_quantization")
if not LOCAL_RESULTS_DIR.parent.is_dir():
    LOCAL_RESULTS_DIR = Path("research_data/phase05_quantization")

MODELS = [
    {"id": "FT-M", "family": "YOLOv8m", "precisions": ["trt_fp16", "trt_int8"], "volume_ckpt": "/runs/models/yolov8m/best.pt"},
    {"id": "FT-X", "family": "YOLOv8x", "precisions": ["trt_fp16", "trt_int8"], "volume_ckpt": "/runs/models/yolov8x/best.pt"},
]
print("Modal App:", APP_NAME, "| Official Scope: 2 models -> 4 TensorRT engines (+ 6 Phase 04 FP32 = 10 configs)")
for m in MODELS:
    print(" -", m["id"], m["precisions"], "->", m["volume_ckpt"])'''),

        ('markdown', '''## 3. Calibration & Detached Cloud Commands
- **INT8 Calibration (PTQ):** `800` ảnh **TRAIN-only** (`400 CHIRLA + 400 WiseNET`, `seed=42`, `calibration_config_hash = c8ebdf4b394c`), không lẫn Validation/Test.
```powershell
modal deploy scripts/modal_phase05.py
modal run --detach scripts/modal_phase05.py --mode full
modal app list
modal app logs chirla-wisenet-v2-phase05-trt
```'''),

        ('code', '''status_file = LOCAL_RESULTS_DIR / "status/cloud_status.json"
manifest_file = LOCAL_RESULTS_DIR / "run_manifest.json"
if status_file.is_file():
    print("=== CLOUD STATUS ===")
    print(json.dumps(json.loads(status_file.read_text(encoding="utf-8")), indent=2, ensure_ascii=False))
if manifest_file.is_file():
    print("\\n=== RUN MANIFEST ===")
    print(json.dumps(json.loads(manifest_file.read_text(encoding="utf-8")), indent=2, ensure_ascii=False))'''),

        ('markdown', '''## 4. Kết quả 10 cấu hình (6 FP32 Phase 04 + 4 TRT Phase 05) & Pareto Frontier'''),

        ('code', '''import pandas as pd
from IPython.display import Image, display

rep_dir = LOCAL_RESULTS_DIR / "reports"
if (rep_dir / "quantization_comparison.csv").is_file():
    display(pd.read_csv(rep_dir / "quantization_comparison.csv"))
    display(pd.read_csv(rep_dir / "speedup_analysis.csv"))
    display(pd.read_csv(rep_dir / "pareto_analysis.csv"))
    for p in sorted((LOCAL_RESULTS_DIR / "figures").glob("*.png")):
        print("Biểu đồ:", p.name)
        display(Image(filename=str(p), width=780))
else:
    print("Đang chạy trên Modal Cloud. Tải kết quả khi hoàn tất bằng modal volume get.")'''),
    ]

    cells = []
    for idx, (kind, text) in enumerate(content):
        cell = nb.v4.new_code_cell(text) if kind == 'code' else nb.v4.new_markdown_cell(text)
        cell.id = f'cw-p05-{idx:02d}'
        if kind == 'code':
            compile(text, cell.id, 'exec')
        cells.append(cell)

    book = nb.v4.new_notebook(
        cells=cells,
        metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    )
    nb.validate(book)
    nb.write(book, ROOT / 'notebooks/05_TensorRT_Quantization_Modal.ipynb')


if __name__ == '__main__':
    generate()
