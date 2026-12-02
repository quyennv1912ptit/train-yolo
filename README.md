# CHIRLA + WiseNET — YOLOv8 Person Detection & TensorRT Quantization

Nghiên cứu thực nghiệm khép kín về **phát hiện toàn thân người một lớp (`0: person`)** trong môi trường giám sát đa camera trong nhà trên bộ dữ liệu kết hợp **CHIRLA + WiseNET V2**, trải dài 5 giai đoạn: xây dựng bộ dữ liệu chống rò rỉ theo nhóm quay, đánh giá tiền huấn luyện COCO, tinh chỉnh hai giai đoạn (`YOLOv8n/m/x`), so sánh công bằng 6 mô hình FP32 trên **NVIDIA L4**, và lượng tử hóa sau huấn luyện **NVIDIA TensorRT FP16/INT8 (PTQ)**.

> **Báo cáo tổng hợp chính (đọc từ đầu đến cuối):** [`docs/reports/YOLOV8_COMPLETE_EXPERIMENTAL_REPORT.md`](docs/reports/YOLOV8_COMPLETE_EXPERIMENTAL_REPORT.md)

---

## Tổng quan kết quả chính (NVIDIA L4, `imgsz=640`, `batch=1`, Dataset V2 Test `1.992` ảnh)

| Cấu hình | Precision | Combined `mAP50-95` | CHIRLA `mAP50-95` | WiseNET `mAP50-95` | Macro 50/50 | E2E Latency (ms) | E2E FPS | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B-N` (YOLOv8n Pretrained) | PyTorch FP32 | 0.5659 | 0.6524 | 0.3960 | 0.5242 | 11.48 | 87.08 | 6.25 |
| `FT-N` (YOLOv8n Fine-tuned) | PyTorch FP32 | 0.6280 | 0.6724 | 0.5111 | 0.5917 | 11.48 | 87.12 | 6.19 |
| `B-M` (YOLOv8m Pretrained) | PyTorch FP32 | 0.7144 | 0.8518 | 0.3988 | 0.6253 | 13.68 | 73.11 | 49.72 |
| `FT-M` (YOLOv8m Fine-tuned) | PyTorch FP32 | 0.7236 | 0.7825 | 0.5189 | 0.6507 | 14.23 | 70.29 | 49.60 |
| **`FT-M` (TensorRT FP16)** | **TRT FP16** | **0.7140** | **0.7703** | **0.5196** | **0.6449** | **5.58** | **179.32** | 155.37 |
| **`FT-M` (TensorRT INT8)** | **TRT INT8** | **0.7023** | **0.7573** | **0.5166** | **0.6369** | **4.75** | **210.76** | **51.91** |
| `B-X` (YOLOv8x Pretrained) | PyTorch FP32 | **0.7585** | **0.9003** | 0.4032 | 0.6517 | 18.29 | 54.68 | 130.55 |
| `FT-X` (YOLOv8x Fine-tuned) | PyTorch FP32 | 0.7373 | 0.8004 | 0.5183 | **0.6594** | 18.35 | 54.49 | 130.37 |
| `FT-X` (TensorRT FP16) | TRT FP16 | 0.7306 | 0.7923 | 0.5178 | 0.6551 | 10.73 | 93.18 | 286.15 |
| **`FT-X` (TensorRT INT8)** | **TRT INT8** | **0.7334** | **0.7944** | **0.5210** | **0.6577** | **6.56** | **152.46** | **92.53** |

---

## Các báo cáo nghiên cứu trong `docs/reports/`

- **Báo cáo tổng hợp Phase 01–05:** [`YOLOV8_COMPLETE_EXPERIMENTAL_REPORT.md`](docs/reports/YOLOV8_COMPLETE_EXPERIMENTAL_REPORT.md)
- **Phase 01 — Dataset Builder V2:** [`CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md`](docs/reports/CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md)
- **Phase 02 — COCO Pretrained Baseline:** [`YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md`](docs/reports/YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md)
- **Phase 03 — Two-Stage Fine-tuning:** [`PHASE03_YOLOV8_FINETUNING_TECHNICAL_REPORT.md`](docs/reports/PHASE03_YOLOV8_FINETUNING_TECHNICAL_REPORT.md)
- **Phase 04 — 6-Model Final Evaluation (L4):** [`PHASE04_SIX_MODEL_FINAL_EVALUATION.md`](docs/reports/PHASE04_SIX_MODEL_FINAL_EVALUATION.md)
- **Phase 05 — TensorRT FP16/INT8 PTQ (L4):** [`PHASE05_TENSORRT_QUANTIZATION_TECHNICAL_REPORT.md`](docs/reports/PHASE05_TENSORRT_QUANTIZATION_TECHNICAL_REPORT.md)

---

## Cấu trúc kho mã nguồn

```text
├── config/                 # Cấu hình nguồn dữ liệu, group splits cố định, quota lấy mẫu
├── src/chirla_wisenet/     # Mã nguồn lõi (builder, sampling, qa, baseline, finetune, phase04, phase05)
├── scripts/                # Script sinh notebooks & chạy cloud trên Modal (Phase 03, 04, 05, video demo)
├── notebooks/              # Notebooks 00–05 sinh tự động từ src/
├── tests/                  # Bộ kiểm thử đơn vị pytest (63 passed)
├── research_data/          # Bảng CSV, JSON metadata và biểu đồ thực nghiệm (không chứa weights/video)
└── docs/                   # Giao thức thực nghiệm và toàn bộ báo cáo kỹ thuật
```

---

## Cài đặt cục bộ & Chạy kiểm thử (Windows)

```powershell
Set-Location F:\train_yolo
uv venv --python 3.12 F:\train_yolo\.venv
uv pip install --python F:\train_yolo\.venv\Scripts\python.exe -r F:\train_yolo\requirements-dev.txt
F:\train_yolo\.venv\Scripts\python.exe -m pytest -q
```

### Quy trình tái lập trên Cloud (Kaggle CPU + Modal NVIDIA L4)
1. **Dataset V2 (Kaggle CPU):** Chạy `notebooks/00_Download_WiseNET.ipynb` và `notebooks/01_Build_Dataset.ipynb` (tự chấp nhận điều khoản nguồn; xem [`docs/dataset_protocol.md`](docs/dataset_protocol.md)).
2. **Fine-tuning (Modal L4):** `modal run --detach scripts/modal_finetune_yolov8.py --step cloud`
3. **Đánh giá 6 mô hình FP32 (Modal L4):** `modal run --detach scripts/modal_phase04.py --cloud`
4. **TensorRT FP16/INT8 PTQ (Modal L4):** `modal deploy scripts/modal_phase05.py && modal run --detach scripts/modal_phase05.py --mode full`

---

## Lưu ý giấy phép và dữ liệu
- Kho mã nguồn này **không chứa** dữ liệu gốc, video AVI/MP4, khung hình trích xuất, trọng số mô hình (`.pt`, `.onnx`, `.engine`) hay bí mật/API token.
- Dữ liệu gốc [CHIRLA](https://huggingface.co/datasets/bdager/CHIRLA) (CC BY 4.0, gated) và [WiseNET](https://data.4tu.nl/v2/articles/12714416/versions/1) (áp dụng điều khoản CC BY-NC-SA 4.0 của gói gốc) yêu cầu người dùng tự chấp nhận điều khoản cá nhân trước khi tải. Xem thêm [`PROJECT_SPEC.md`](PROJECT_SPEC.md) và [`docs/reproducibility.md`](docs/reproducibility.md).
