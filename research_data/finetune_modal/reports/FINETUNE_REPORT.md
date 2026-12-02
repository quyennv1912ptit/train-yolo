# BÁO CÁO FINE-TUNING YOLOv8n / YOLOv8m / YOLOv8x TRÊN CHIRLA + WISENET V2

- **Trạng thái tổng thể**: `PASS`
- **Dataset hash**: `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`
- **GPU**: `NVIDIA L4` (VRAM: `22.08 GB`, CUDA: `13.2`)
- **Phần mềm**: Python `3.12.16`, PyTorch `2.15.0+cu132`, Ultralytics `8.4.220`

## 1. Chiến lược Fine-tuning 2 giai đoạn & cấu hình khởi điểm

- **Khởi tạo**: Official COCO pretrained weights (`yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt`); chuyển detection head từ 80 lớp COCO sang 1 lớp `0: person` (lưu ý: head 1 lớp không còn giữ khả năng nhận diện 79 lớp còn lại).
- **Giai đoạn A (Conservative adaptation)**: `freeze=10`, `epochs=3`, `optimizer=AdamW`, `lr0=0.0002`, `mosaic=0.0`, `amp=True`.
- **Giai đoạn B (Controlled full fine-tuning)**: khởi tạo từ checkpoint tốt của Stage A (optimizer & cosine LR mới, không gọi là resume liên tục cùng optimizer), `freeze=0`, `max_epochs=45`, `lr0=5e-05`, `weight_decay=0.0005`, `patience=12`, `mosaic=0.2` (tắt ở cuối), `nbs=32`.
- **Phân bố dữ liệu train**: `Natural (80.6% CHIRLA / 19.4% WiseNET)`.
- **Quy tắc chọn checkpoint**: `0.5 * Macro_50_50_val_mAP50_95 + 0.5 * Combined_val_mAP50_95` trên tập validation; tuyệt đối không dùng tập test để chỉnh siêu tham số.

## 2. So sánh trước và sau Fine-tuning (Test Combined)

| Model | Baseline mAP50-95 | Fine-tuned mAP50-95 | Delta (pp) | Delta (%) | Baseline Macro 50/50 | FT Macro 50/50 | FT mAP50 | FT P / R |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| YOLOV8N | 0.5659 | 0.6279 | 0.0620 | 10.96% | 0.5242 | 0.5917 | 0.8718 | 0.8537 / 0.8805 |
| YOLOV8M | 0.7144 | 0.7236 | 0.0092 | 1.29% | 0.6251 | 0.6507 | 0.9241 | 0.8968 / 0.8917 |
| YOLOV8X | 0.7585 | 0.7373 | -0.0212 | -2.79% | 0.6517 | 0.6594 | 0.9294 | 0.8982 / 0.9156 |

## 3. So sánh theo từng Domain (CHIRLA vs WiseNET — Test mAP50-95)

| Model | CHIRLA Before | CHIRLA After | CHIRLA Delta | WiseNET Before | WiseNET After | WiseNET Delta | WiseNET Rel (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOV8N | 0.6524 | 0.6723 | 0.0199 | 0.3959 | 0.5111 | 0.1152 | 29.11% |
| YOLOV8M | 0.8518 | 0.7825 | -0.0693 | 0.3985 | 0.5189 | 0.1204 | 30.22% |
| YOLOV8X | 0.9002 | 0.8004 | -0.0998 | 0.4031 | 0.5183 | 0.1152 | 28.58% |

## 4. Chi tiết huấn luyện và checkpoint đã chọn

| Model | Stage hoàn tất | Physical Batch / Accum | Stage B Epochs | Best Val Score | Test mAP50-95 | Duration (min) | Selected Checkpoint |
|---|---|---|---:|---:|---:|---:|---|
| YOLOV8N | Stage A + Stage B | 32 / 1x | 36 | 0.6443 | 0.6279 | 73.8 | `/runs/models/yolov8n/best.pt` |
| YOLOV8M | Stage A + Stage B | 16 / 2x | 15 | 0.6932 | 0.7236 | 71.1 | `/runs/models/yolov8m/best.pt` |
| YOLOV8X | Stage A + Stage B | 8 / 4x | 34 | 0.7005 | 0.7373 | 343.2 | `/runs/models/yolov8x/best.pt` |

## 5. Lưu ý về Catastrophic Forgetting và giới hạn

- Các hyperparameter trên là cấu hình khởi điểm có cơ sở khoa học, không tuyên bố là tối ưu tuyệt đối nếu chưa thử nghiệm mở rộng.
- Dataset CHIRLA + WiseNET V2 chỉ chứa **positive images** (`negative = 0`), chưa đo tỷ lệ false positive trên cảnh hoàn toàn trống.
- Không khẳng định loại bỏ hoàn toàn catastrophic forgetting nếu chưa đánh giá trên tập person validation ngoài miền độc lập (ví dụ COCO person val).
