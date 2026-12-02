# BÁO CÁO BASELINE COCO PRETRAINED — YOLOv8n / YOLOv8m / YOLOv8x

- **Trạng thái tổng thể**: `PASS`
- **Dataset**: `/content/datasets/chirla_wisenet_v2/dataset`
- **Dataset hash**: `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`
- **Visual review của dataset**: `SKIPPED_BY_USER`

## 1. Mục tiêu baseline

Đánh giá hiệu năng nền (zero-shot COCO pretrained, không fine-tune) của ba mô hình `yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt` cho bài toán phát hiện người một lớp (`0: person`) trên bộ dữ liệu CHIRLA + WiseNET V2, làm mốc so sánh cho giai đoạn fine-tuning và lượng tử hóa tiếp theo.

## 2. Dataset và Dataset Hash

- Đường dẫn mount: `/content/datasets/chirla_wisenet_v2/dataset`
- `dataset_hash`: `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`
- `candidate_id`: `446b02c732ab97b81f8dfe9180124b7c39aa3504c75e1a9faa24d211a28dabad`
- `run_key`: `951fc13ade678589828ed5c06387b42b155430f20d9abdfec289ba901371f163`
- Quy mô: chỉ chứa **positive images** (`negative = 0`), giữ nguyên độ phân giải gốc, class duy nhất `0: person`.

## 3. Môi trường Kaggle & 4. Phiên bản thư viện

- GPU: `Tesla T4` (VRAM: `14.56 GB`, số GPU: `1`, CUDA: `13.0`)
- Python: `3.13.16` | PyTorch: `2.14.1+cu130` | Ultralytics: `8.4.220` | OpenCV: `4.14.0` | NumPy: `2.4.6`
- Platform: `Linux-6.6.159+-x86_64-with-glibc2.39`

## 5. Cấu hình mô hình

| Model | Checkpoint | Parameters | Weights (MB) | GFLOPs | Input | Precision | GPU |
|---|---|---:|---:|---:|---:|---|---|
| YOLOV8N | `yolov8n.pt` | 3157200 | 6.25 | N/A | 640 | FP32 | Tesla T4 |
| YOLOV8M | `yolov8m.pt` | 25902640 | 49.72 | N/A | 640 | FP32 | Tesla T4 |
| YOLOV8X | `yolov8x.pt` | 68229648 | 130.55 | N/A | 640 | FP32 | Tesla T4 |

## 6. Evaluation Protocol & Kiểm tra class `0: person`

- `imgsz=640`, `device=0`, `seed=42`, `conf=0.001`, `iou=0.7`, `classes=[0]`, `single_cls=False`, `augment=False`, `half=False` (FP32).
- Không bật `single_cls=True` để tránh ép 79 lớp không phải người của COCO thành `person`.
- Kết quả sanity check class person: `{"yolov8n.pt": {"sample_images": 8, "raw_non_person_boxes": 60, "filtered_non_person_boxes": 0, "filtered_person_boxes": 34, "class_0_name": "person"}, "yolov8m.pt": {"sample_images": 8, "raw_non_person_boxes": 149, "filtered_non_person_boxes": 0, "filtered_person_boxes": 29, "class_0_name": "person"}, "yolov8x.pt": {"sample_images": 8, "raw_non_person_boxes": 167, "filtered_non_person_boxes": 0, "filtered_person_boxes": 29, "class_0_name": "person"}}`.
- Lưu ý visualization: ảnh minh họa dùng ngưỡng hiển thị `VIS_CONF=0.25`, khác với `VAL_CONF=0.001` dùng để tính AP.

## 7. Kết quả Validation

| Model | Subset | Images | GT Boxes | Precision | Recall | F1 | mAP50 | mAP50-95 | Pre/Inf/Post (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| yolov8n.pt | val/combined | 2729 | 6851 | 0.9526 | 0.7833 | 0.8597 | 0.8760 | 0.6290 | 1.40/2.77/3.56 |
| yolov8n.pt | val/chirla | 2189 | 5568 | 0.9551 | 0.8132 | 0.8785 | 0.8931 | 0.7007 | 1.00/2.66/2.50 |
| yolov8n.pt | val/wisenet | 540 | 1283 | 0.9256 | 0.6880 | 0.7893 | 0.8251 | 0.3762 | 0.89/2.76/2.07 |
| yolov8n.pt | val/macro_50_50 (bổ sung) | 2729 | 6851 | 0.9403 | 0.7506 | 0.8339 | 0.8591 | 0.5384 | — |
| yolov8m.pt | val/combined | 2729 | 6851 | 0.9277 | 0.8913 | 0.9091 | 0.9547 | 0.7427 | 0.68/13.85/1.23 |
| yolov8m.pt | val/chirla | 2189 | 5568 | 0.9507 | 0.8843 | 0.9163 | 0.9576 | 0.8342 | 0.69/14.18/1.22 |
| yolov8m.pt | val/wisenet | 540 | 1283 | 0.9128 | 0.9127 | 0.9127 | 0.9462 | 0.4134 | 0.71/15.00/1.33 |
| yolov8m.pt | val/macro_50_50 (bổ sung) | 2729 | 6851 | 0.9317 | 0.8985 | 0.9145 | 0.9519 | 0.6238 | — |
| yolov8x.pt | val/combined | 2729 | 6851 | 0.9382 | 0.8856 | 0.9111 | 0.9568 | 0.7771 | 0.75/53.27/1.14 |
| yolov8x.pt | val/chirla | 2189 | 5568 | 0.9378 | 0.8885 | 0.9125 | 0.9600 | 0.8755 | 0.75/53.33/1.15 |
| yolov8x.pt | val/wisenet | 540 | 1283 | 0.9393 | 0.8807 | 0.9091 | 0.9410 | 0.4238 | 0.72/52.49/1.14 |
| yolov8x.pt | val/macro_50_50 (bổ sung) | 2729 | 6851 | 0.9386 | 0.8846 | 0.9108 | 0.9505 | 0.6496 | — |

## 8. Kết quả Test (Chính thức)

| Model | Parameters | mAP50 | mAP50-95 | Precision | Recall | E2E Latency (ms) | E2E FPS | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOV8N | 3157200 | 0.8781 | 0.5659 | 0.9059 | 0.7548 | 11.01 | 90.87 | 56.8 |
| YOLOV8M | 25902640 | 0.9395 | 0.7144 | 0.9049 | 0.8939 | 20.93 | 47.77 | 269.4 |
| YOLOV8X | 68229648 | 0.9527 | 0.7585 | 0.9431 | 0.8874 | 54.04 | 18.50 | 642.1 |

## 9. So sánh CHIRLA vs WiseNET (Test)

| Model | CHIRLA mAP50-95 | WiseNET mAP50-95 | Combined mAP50-95 (Micro) | Macro 50/50 (Bổ sung) |
|---|---:|---:|---:|---:|
| YOLOV8N | 0.6524 | 0.3959 | 0.5659 | 0.5242 |
| YOLOV8M | 0.8518 | 0.3985 | 0.7144 | 0.6251 |
| YOLOV8X | 0.9002 | 0.4031 | 0.7585 | 0.6517 |

## 10. So sánh tốc độ Inference và Peak VRAM (Batch=1, FP32, imgsz=640)

| Model | Forward Mean (ms) | Forward FPS | E2E Mean (ms) | E2E Median (ms) | E2E P95 (ms) | E2E FPS | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOV8N | 9.20 | 108.66 | 11.01 | 10.60 | 14.07 | 90.87 | 56.8 |
| YOLOV8M | 22.61 | 44.24 | 20.93 | 20.59 | 23.62 | 47.77 | 269.4 |
| YOLOV8X | 63.98 | 15.63 | 54.04 | 54.51 | 57.11 | 18.50 | 642.1 |

*Ghi chú*: Số liệu tốc độ đo riêng trên một GPU Kaggle T4 ở FP32 batch=1; không suy diễn cho GPU/thiết bị biên khác. Forward FPS thuần không phải E2E FPS toàn pipeline.

## 11. Phân tích Accuracy / Latency Trade-off

Xem biểu đồ `figures/06_accuracy_vs_latency_scatter.png` và các bảng mục 8–10 để đối chiếu đánh đổi giữa `mAP50-95` (Combined, CHIRLA, WiseNET) và độ trễ `E2E Mean (ms)` trên cùng phần cứng T4.

## 12. Các trường hợp mô hình nhận diện tốt và kém

Xem ảnh đối chiếu trực quan (Ground Truth vs YOLOv8n vs YOLOv8m vs YOLOv8x tại `VIS_CONF=0.25`) trong thư mục `predictions/`, bao gồm các trường hợp người nhỏ, đông người, dự đoán thiếu (FN) và dự đoán thừa (FP).

## 13. Hạn chế của dữ liệu và thực nghiệm baseline

- Dataset CHIRLA + WiseNET V2 **chỉ chứa positive images** (`negative = 0`), nên chưa đánh giá đầy đủ tỷ lệ false positive trên khung hình hoàn toàn trống.
- CHIRLA có bước khởi tạo nhãn bằng YOLOv8x trước khi chỉnh tay, tiềm ẩn thiên lệch nhẹ có lợi cho họ YOLOv8 trên tập CHIRLA.
- WiseNET thiếu `SmartCamera_6` và CHIRLA test thiếu `camera_6`/`camera_7`.
- Trạng thái kiểm tra trực quan thủ công của dataset: `SKIPPED_BY_USER`.

## 14. Kết luận trước khi fine-tune

Các chỉ số trong bảng mục 7–10 thiết lập mốc COCO pretrained chính thức (đã khóa theo `dataset_hash` và cấu hình đánh giá cố định) để đo mức cải thiện thực tế sau fine-tuning ở giai đoạn Notebook 03 mà không thay đổi tập test hay giao thức đánh giá.

## 15. Tài liệu tham khảo

- Domínguez-Dáger et al. (2025). *CHIRLA*. https://arxiv.org/abs/2502.06681
- Marroquin, Dubois, & Nicolle (2019). *WiseNET*. https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/
- Ultralytics YOLOv8 Documentation. https://docs.ultralytics.com/
