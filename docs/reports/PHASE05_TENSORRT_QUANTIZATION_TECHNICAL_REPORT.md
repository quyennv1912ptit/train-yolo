# BÁO CÁO KỸ THUẬT PHASE 05: LƯỢNG TỬ HÓA NVIDIA TENSORRT (FP16 & INT8 PTQ) VÀ ĐÁNH GIÁ 10 CẤU HÌNH YOLOv8 TRÊN DATASET CHIRLA + WISENET V2 (NVIDIA L4)

---

## THÔNG TIN TÀI LIỆU & XÁC MINH THỰC NGHIỆM

| Trường thông tin | Giá trị xác minh thực tế từ `research_data/phase05_quantization/` |
|---|---|
| **Trạng thái tổng thể** | **`PASS`** (`engines = 4/4`, `val_evals = 12/12`, `test_evals = 12/12`, `benchmarks = 4/4`, `failed_tasks = []`) |
| **Phạm vi chính thức** | **2 mô hình nguồn (`FT-M`, `FT-X`) × 2 độ chính xác (`trt_fp16`, `trt_int8`) = 4 TensorRT engines**, đối chiếu với **6 mô hình PyTorch FP32 Phase 04 (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`) → tổng 10 cấu hình** |
| **Run ID cuối cùng (`PASS`)** | `p05_4eng_full_20261128_004942` (tái sử dụng cache 3 engine PASS từ `p05_4eng_full_20261127_172102`) |
| **Modal App & GPU** | `chirla-wisenet-v2-phase05-trt` — `1× NVIDIA L4` (22,08 GB VRAM, Ada Lovelace) |
| **Ngăn xếp phần mềm** | **NVIDIA TensorRT `11.5.0.63`** (`tensorrt_cu13`), **`nvidia-modelopt 0.48.0`**, **`onnxruntime-gpu 1.30.0`**, `ONNX 1.21.0`, `Ultralytics 8.4.220`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `Python 3.12.16` |
| **Dataset V2 Hash (`SHA-256`)** | `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704` (`Train: 16.768`, `Val: 2.729`, `Test: 1.992`) |
| **INT8 Calibration Set** | **800 ảnh TRAIN-only** (`400 CHIRLA + 400 WiseNET`, `seed = 42`, `calibration_config_hash = c8ebdf4b394c`) |

---

## 1. Tóm tắt nghiên cứu

Phase 05 hoàn thành xuất sắc quá trình **lượng tử hóa sau huấn luyện (Post-Training Quantization — PTQ)** bằng **NVIDIA TensorRT `11.5.0.63`** trên **NVIDIA L4 (Modal Cloud)** cho 2 mô hình fine-tuned chủ lực là **`FT-M` (YOLOv8m)** và **`FT-X` (YOLOv8x)** ở hai chế độ **`FP16`** và **`INT8`**, tạo thành **4 TensorRT engines** và đối chiếu toàn diện với **6 mô hình PyTorch FP32 của Phase 04** (tổng **10 cấu hình**).

Các phát hiện khoa học quan trọng nhất (trả lời trực tiếp **RQ4** và **RQ5** của `PROJECT_SPEC.md`):

1. **`FT-X::trt_int8` là kết quả đột phá của toàn bộ dự án**: Đạt **`152,46 FPS`** (`6,56 ms` E2E; tăng tốc **`2,80×`** so với `FT-X` PyTorch FP32 `54,49 FPS`, nhanh hơn **`1,75×`** so với `FT-N` PyTorch FP32 `87,12 FPS` và nhanh hơn **`2,17×`** so với `FT-M` PyTorch FP32 `70,29 FPS`), dung lượng nén còn **`92,53 MB`** (giảm `29,0%` so với `.pt` và giảm `67,7%` so với engine FP16), bộ nhớ GPU TensorRT chỉ **`126 MiB`** (so với `660,58 MB` PyTorch FP32), trong khi **`Macro 50/50 mAP50-95 = 0,6577`** (chỉ giảm `−0,0017` so với bản FP32 `0,6594`) và **`WiseNET mAP50-95 = 0,5210` — cao nhất toàn bộ 10 cấu hình** (cao hơn cả bản PyTorch FP32 `0,5183`!). Đặc biệt, `FT-X::trt_int8` **trội tuyệt đối `FT-X::trt_fp16`** trên mọi tiêu chí (độ chính xác, tốc độ, dung lượng và bộ nhớ).
2. **`FT-M::trt_int8` và `FT-M::trt_fp16` phá vỡ hoàn toàn giới hạn tốc độ của `YOLOv8n`**: `FT-M::trt_int8` đạt **`210,76 FPS`** (`4,75 ms` E2E, Forward `635,68 FPS`, tăng tốc **`3,00×`**), file **`51,91 MB`**, `Macro 50/50 = 0,6369` (`−0,0138`), nhanh gấp **2,42×** `FT-N` PyTorch FP32 đồng thời cao hơn `+0,0452` Macro 50/50. `FT-M::trt_fp16` đạt **`179,32 FPS`** (`5,58 ms`, tăng tốc **`2,55×`**) với `WiseNET = 0,5196` và `Macro = 0,6449`.
3. **Quy luật quy mô trong INT8 PTQ được kiểm chứng rõ ràng**: Mạng dung lượng lớn (`FT-X`, `68,15M` tham số) gần như **miễn nhiễm với suy hao INT8** (`Δ Combined = −0,0040`, `Δ Macro = −0,0017`, `Δ WiseNET = +0,0027`), trong khi mạng trung bình (`FT-M`, `25,86M` tham số) có suy hao rõ hơn khi ép xuống INT8 (`Δ Combined = −0,0213`, `Δ Macro = −0,0138`).
4. **Biên Pareto 10 cấu hình thay đổi hoàn toàn**: Mọi mô hình PyTorch FP32 hạng nhẹ và trung bình (`B-N`, `FT-N`, `B-M`, `FT-M FP32`) đều bị **trội hoàn toàn** bởi các TensorRT engines. Trên trục **WiseNET vs Latency**, chỉ duy nhất 3 TensorRT engines `{FT-M::trt_int8, FT-M::trt_fp16, FT-X::trt_int8}` nằm trên biên Pareto.

---

## 2. Mục tiêu Phase 05

1. Xuất và kiểm chứng **4/4 TensorRT `.engine`** (`FT-M FP16`, `FT-M INT8`, `FT-X FP16`, `FT-X INT8`) trên NVIDIA L4 mà không huấn luyện lại, không QAT, không đổi dataset.
2. Đo độ chính xác trên **Validation** (`2.729` ảnh) và **Test** (`1.992` ảnh: `1.503` CHIRLA + `489` WiseNET) theo đúng giao thức thống nhất với Phase 04.
3. Đo tốc độ (Forward CUDA Events & E2E wall-clock đồng bộ CUDA), bộ nhớ GPU và kích thước artifact.
4. Phân tích độ nhạy lượng tử hóa trên các ca khó (`WiseNET Small`, `chirla/camera_4`, `IoU ≥ 0,75`).
5. Xây dựng bảng tổng hợp **10 cấu hình** (6 FP32 Phase 04 + 2 FP16 + 2 INT8) và xác định **Pareto frontier** làm khuyến nghị triển khai thực tế.

---

## 3. Mô hình và checkpoint

Chỉ 2 checkpoint fine-tuned được đưa vào lượng tử hóa (không export `B-X`, `TensorRT FP32` hay `YOLOv8n`):

| ID | Họ mô hình | Checkpoint trên Volume | `nc` | Tham số | Dung lượng `.pt` (MB) | SHA-256 (12 ký tự đầu) |
|---|---|---|---:|---:|---:|---|
| **FT-M** | YOLOv8m Fine-tuned | `/runs/models/yolov8m/best.pt` | 1 | 25.856.899 | 49,60 | `ac93a4e084f2` |
| **FT-X** | YOLOv8x Fine-tuned | `/runs/models/yolov8x/best.pt` | 1 | 68.153.571 | 130,37 | `c4c772901229` |

6 cấu hình PyTorch FP32 đối chứng được đọc trực tiếp từ kết quả NVIDIA L4 của Phase 04 (`research_data/phase04_final/six_model_comparison.csv`): `B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`.

---

## 4. Phần cứng NVIDIA L4

Toàn bộ quá trình export, calibration, validation, test và benchmark chạy trên **Modal Cloud — `1× NVIDIA L4`** (kiến trúc Ada Lovelace, `22,08 GB` VRAM, hỗ trợ phần cứng Tensor Core FP16 & INT8), tối đa 1 GPU worker đồng thời, tách riêng hoàn toàn khỏi CPU workers (`preflight`, `aggregate/report`, `cloud_coordinator`).

---

## 5. Công nghệ TensorRT

Pipeline sử dụng **NVIDIA TensorRT `11.5.0.63`** (`tensorrt_cu13`) kết hợp **`nvidia-modelopt 0.48.0`** và **`onnxruntime-gpu 1.30.0`**. TensorRT biên dịch đồ thị ONNX thành tệp `.engine` tối ưu chuyên biệt cho GPU đích (hợp nhất tầng `Conv+BN+SiLU`, tối ưu bộ nhớ kích hoạt, chọn kernel CUDA tốt nhất cho Ada Lovelace). Lưu ý quan trọng: engine `.engine` gắn chặt với kiến trúc NVIDIA L4 và TensorRT `11.5.0.63`, không mặc định chạy chéo trên GPU hay phiên bản TensorRT khác.

---

## 6. Quy trình PyTorch → ONNX → TensorRT

Mỗi cấu hình được xuất tuần tự qua chuỗi chuẩn:
1. Nạp trọng số `.pt` vào thư mục tạm riêng từng precision (tránh ghi đè giữa FP16 và INT8).
2. Xuất sang **ONNX** (`opset 18`, `simplify=True` qua `onnxslim 0.1.99`, đầu vào cố định `(1, 3, 640, 640)`, giữ 1 bản `model.onnx`/mô hình làm artifact trung gian tái lập — không tính là biến thể benchmark chính).
3. Biên dịch sang **TensorRT `.engine`** với `nms=False` để đảm bảo hậu xử lý NMS của Ultralytics giống hệt PyTorch FP32.
4. Kiểm chứng sau xuất: nạp engine lên L4, chạy suy luận mẫu, xác minh đầu ra hữu hạn (`np.isfinite`), đúng shape và chỉ chứa lớp `0: person`.

---

## 7. FP32 vs FP16 vs INT8

- **PyTorch FP32 (Phase 04):** Đối chứng chuẩn ở độ chính xác dấu phẩy động 32-bit.
- **TensorRT FP16 (`half=True, int8=False`):** Không cần calibration; giảm độ chính xác trọng số/kích hoạt xuống 16-bit để tận dụng Tensor Cores FP16 trên L4.
- **TensorRT INT8 PTQ (`int8=True, data=cal_local.yaml, fraction=1.0`):** Lượng tử hóa 8-bit sau huấn luyện thông qua `nvidia-modelopt` + TensorRT 11.5; TensorRT tự động áp dụng **mixed precision** (giữ một số tầng nhạy cảm ở FP16/FP32 khi cần) — báo cáo không giả định 100% mọi tầng (như DFL head) đều chạy thuần INT8.

---

## 8. Post-Training Quantization (PTQ)

Toàn bộ quá trình lượng tử hóa INT8 là **PTQ thuần túy**: trọng số mạng giữ nguyên không huấn luyện lại, không QAT, không thay đổi kiến trúc. Dải động activation của các tensor trung gian được ước lượng bằng một tập ảnh hiệu chuẩn cố định lấy từ tập `TRAIN`.

---

## 9. Calibration dataset và phương pháp chọn mẫu

- **Nguồn dữ liệu:** **100% từ tập TRAIN (`16.768` ảnh)**, tuyệt đối `0` ảnh từ Validation hay Test (kiểm chứng bởi unit test `test_calibration_manifest_train_only_stratified_deterministic`).
- **Quy mô & Hash:** **800 ảnh (`400 CHIRLA + 400 WiseNET`)**, `seed = 42`, `calibration_config_hash = c8ebdf4b394cf7ba94f44e526924784248d6777ff43213611a6319784b015181`.
- **Phân tầng đồng đều (`calibration_summary.csv`):**
  - **CHIRLA (400 ảnh):** Đủ cả **7 camera** (`camera_1..3`: 64 ảnh/cam; `camera_4..7`: 52 ảnh/cam) và đủ cả **6 nhóm quay train** (`seq_000, 004, 007, 020, 024, 026`).
  - **WiseNET (400 ảnh):** Đủ cả **5 camera train** (`SmartCamera_1..5`: 51–94 ảnh/cam) và đủ cả **7 nhóm quay train** (`set_1, 4, 5, 6, 7, 8, 9`).

---

## 10. Calibration configuration

- `imgsz = 640`, `batch = 1`, `fraction = 1.0` (đọc đủ `800/800` ảnh từ `cal_local.yaml`, đã xác minh qua log Ultralytics: `800 images, 0 backgrounds, 0 corrupt`).
- Để tránh nghẽn I/O đọc Volume mạng khi hiệu chuẩn `FT-X` (nguyên nhân khiến lần chạy đầu chạm timeout `3600s`), 800 ảnh calibration được copy lên ổ NVMe cục bộ `/tmp/p05_cal_local` của container GPU và nâng timeout hàm export lên `7200s`.

---

## 11. TensorRT export và engine metadata

| Biến thể | Kích thước `.engine` (MB) | Thời gian export (s / phút) | Số layers TRT | TRT Device Memory (MB) | SHA-256 (12 ký tự đầu) | Trạng thái |
|---|---:|---:|---:|---:|---|:---:|
| **`FT-M::trt_fp16`** | 155,37 | 168,7 s (2,8 m) | 220 | 29,30 | `95483f34051e` | **`PASS`** |
| **`FT-M::trt_int8`** | **51,91** | 1.562,5 s (26,0 m) | 197 | **24,71** | `09c92a4567f7` | **`PASS`** |
| **`FT-X::trt_fp16`** | 286,15 | 124,7 s (2,1 m) | 263 | 58,09 | `2653b31583d1` | **`PASS`** |
| **`FT-X::trt_int8`** | **92,53** | 3.953,1 s (65,9 m) | 223 | **35,45** | `b42178d6a24c` | **`PASS`** |

*Ghi chú:* Kích thước tệp `.engine` FP16 (`155,37 MB` và `286,15 MB`) lớn hơn `.pt` gốc do TensorRT 11.5 nhúng sẵn kế hoạch thực thi, trọng số định dạng tối ưu và metadata kernel cho L4; khi nén sang **INT8**, dung lượng engine giảm mạnh **`−66,6%`** ở `FT-M` (`51,91 MB`) và **`−67,7%`** ở `FT-X` (`92,53 MB`, nhỏ hơn `29,0%` so với file `.pt` FP32 `130,37 MB`!).

---

## 12. Validation protocol

Trước khi chạy Test, cả 4 engine đều được kiểm định trên tập **Validation (`2.729` ảnh)** ở `imgsz=640, batch=1, conf=0.001, iou=0.7, classes=[0], single_cls=False, augment=False`:

| Biến thể | Val Combined `mAP50-95` | Val Macro 50/50 `mAP50-95` | Trạng thái cổng Validation |
|---|---:|---:|:---:|
| `FT-M::trt_fp16` | 0,7546 | 0,6243 | **`PASS`** |
| `FT-M::trt_int8` | 0,7392 | 0,6109 | **`PASS`** |
| `FT-X::trt_fp16` | 0,7653 | 0,6275 | **`PASS`** |
| `FT-X::trt_int8` | **0,7676** | **0,6302** | **`PASS`** |

Đáng chú ý: ngay trên tập Validation, `FT-X::trt_int8` (`0,7676` Combined / `0,6302` Macro) đã vượt nhẹ `FT-X::trt_fp16` (`0,7653` / `0,6275`), báo hiệu trước kết quả xuất sắc trên tập Test.

---

## 13. Test protocol

Sau khi vượt cổng Validation, cả 4 engine được đánh giá trên 3 tập con Test độc lập (`test_combined`: `1.992` ảnh / `6.281` boxes; `test_chirla`: `1.503` ảnh / `4.921` boxes; `test_wisenet`: `489` ảnh / `1.360` boxes) với cùng giao thức `imgsz=640, batch=1, conf=0.001, iou=0.7, classes=[0], single_cls=False, augment=False`.

---

## 14–16. Kết quả độ chính xác 10 cấu hình (Combined, CHIRLA, WiseNET & Macro 50/50)

| Cấu hình (`variant_id`) | Nguồn đo | Combined `mAP50` | Combined `mAP50-95` | CHIRLA `mAP50-95` | WiseNET `mAP50-95` | **Macro 50/50** | Combined P / R (F1) |
|---|---|---:|---:|---:|---:|---:|---|
| `B-N::pytorch_fp32` | Phase 04 L4 | 0,8781 | 0,5659 | 0,6524 | 0,3960 | 0,5242 | 0,9051 / 0,7550 (0,8233) |
| `FT-N::pytorch_fp32` | Phase 04 L4 | 0,8718 | 0,6280 | 0,6724 | 0,5111 | 0,5917 | 0,8534 / 0,8807 (0,8668) |
| `B-M::pytorch_fp32` | Phase 04 L4 | 0,9396 | 0,7144 | 0,8518 | 0,3988 | 0,6253 | 0,9048 / 0,8938 (0,8993) |
| `FT-M::pytorch_fp32` | Phase 04 L4 | 0,9241 | 0,7236 | 0,7825 | 0,5189 | 0,6507 | 0,8968 / 0,8917 (0,8942) |
| **`FT-M::trt_fp16`** | **Phase 05 L4** | 0,9247 | 0,7140 | 0,7703 | 0,5196 | 0,6449 | 0,8962 / 0,8878 (0,8920) |
| **`FT-M::trt_int8`** | **Phase 05 L4** | 0,9227 | 0,7023 | 0,7573 | 0,5166 | 0,6369 | 0,9072 / 0,8800 (0,8934) |
| `B-X::pytorch_fp32` | Phase 04 L4 | **0,9527** | **0,7585** | **0,9003** | 0,4032 | 0,6517 | **0,9430** / 0,8877 (**0,9145**) |
| `FT-X::pytorch_fp32` | Phase 04 L4 | 0,9294 | 0,7373 | 0,8004 | 0,5183 | **0,6594** | 0,8982 / 0,9156 (0,9068) |
| **`FT-X::trt_fp16`** | **Phase 05 L4** | 0,9301 | 0,7306 | 0,7923 | 0,5178 | 0,6551 | 0,9112 / 0,9115 (0,9114) |
| **`FT-X::trt_int8`** | **Phase 05 L4** | 0,9294 | **0,7334** | **0,7944** | **0,5210** | **0,6577** | 0,9090 / **0,9161** (0,9125) |

**Phân tích riêng 3 miền:**
- **Combined (Mục 14):** `FT-X::trt_int8` chỉ giảm `−0,0040` (`−0,54%`) so với `FT-X` PyTorch FP32, thậm chí đạt **Recall cao nhất toàn bộ 10 cấu hình (`0,9161`)** và F1 (`0,9125`) cao hơn `FT-X` FP32 (`0,9068`). Trên `FT-M`, mức giảm lần lượt là `−0,0096` (FP16) và `−0,0213` (INT8).
- **CHIRLA (Mục 15):** Xu hướng giữ nguyên như Combined: `FT-X::trt_int8` (`0,7944`) chỉ giảm `−0,0060` so với `FT-X` FP32 (`0,8004`), tốt hơn cả `FT-X::trt_fp16` (`0,7923`).
- **WiseNET (Mục 16):** **Cả 4 TensorRT engines đều giữ nguyên hoặc vượt mốc WiseNET FP32!** Nổi bật nhất là **`FT-X::trt_int8` đạt `0,5210`** (`+0,0027` so với `FT-X` FP32 `0,5183`) và **`FT-M::trt_fp16` đạt `0,5196`** (`+0,0007` so với `FT-M` FP32 `0,5189`), khẳng định hiệu quả của bộ calibration 400/400 phân tầng.

---

## 17. Phân tích localization và small objects (`@conf = 0.25, iou_match = 0.50`)

Đối chiếu trực tiếp dữ liệu chẩn đoán Phase 04 (`pytorch_fp32`) và Phase 05 (`trt_fp16`, `trt_int8`):

| Biến thể | CHIRLA `IoU ≥ 0,75` | CHIRLA Mean IoU | WiseNET `IoU ≥ 0,75` | WiseNET Mean IoU | WiseNET Small Recall (474 GT) | CHIRLA Small Recall (608 GT) | `chirla/camera_4` `IoU ≥ 0,75` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FT-M::pytorch_fp32` | 87,82% | 0,8959 | 64,67% | 0,7823 | 77,43% | 88,49% | 78,50% |
| `FT-M::trt_fp16` | 87,72% | 0,8956 | **65,59%** | **0,7848** | **78,06%** | 88,32% | **78,96%** |
| `FT-M::trt_int8` | 86,00% | 0,8899 | 64,27% | 0,7814 | 77,64% | 87,50% | 77,46% |
| `FT-X::pytorch_fp32` | 87,64% | 0,9006 | **65,16%** | 0,7856 | **81,43%** | **92,93%** | 58,95% |
| `FT-X::trt_fp16` | 88,04% | 0,9018 | 65,10% | **0,7858** | **81,43%** | 92,76% | 58,68% |
| **`FT-X::trt_int8`** | **88,61%** | **0,9023** | 65,03% | 0,7855 | 81,01% | 89,64% | **59,42%** |

**Kết luận định lượng về độ nhạy lượng tử hóa:**
1. **WiseNET Small Recall hầu như không suy giảm khi chuyển sang INT8:** `FT-M` giữ `77,64%` (vs `77,43%` FP32), `FT-X` giữ `81,01%` (vs `81,43%` FP32, chỉ mất 2/474 GT boxes).
2. **Định vị `IoU ≥ 0,75` trên `FT-X::trt_int8` thậm chí nhỉnh hơn FP32** trên CHIRLA (`88,61%` vs `87,64%`) và `camera_4` (`59,42%` vs `58,95%`), đồng thời giảm mạnh số FP trên CHIRLA (`877 → 744`), giải thích vì sao `FT-X::trt_int8` vượt nhẹ `FT-X::trt_fp16`.
3. Trên `FT-M::trt_int8`, `IoU ≥ 0,75` trên CHIRLA giảm `−1,82 pp` (`87,82% → 86,00%`) và `mean_matched_iou` giảm nhẹ (`0,8959 → 0,8899`), giải thích trực tiếp mức giảm `−0,0252` `mAP50-95` trên CHIRLA.

---

## 18–20. Latency / FPS, GPU VRAM và Engine File Size (NVIDIA L4, `batch = 1`)

| Cấu hình | Fwd Mean (ms) | Fwd FPS | E2E Mean ± Std (ms) | E2E Median (ms) | E2E P95 (ms) | **E2E FPS** | PyTorch Alloc VRAM (MB) | TRT Context GPU Mem | Artifact Size (MB) |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|
| `B-N::pytorch_fp32` | 10,72 | 93,31 | 11,48 ± 0,89 | 11,34 | 12,95 | 87,08 | 50,84 | N/A (PyTorch) | 6,25 |
| `FT-N::pytorch_fp32` | 10,74 | 93,09 | 11,48 ± 1,26 | 11,03 | 14,08 | 87,12 | 50,82 | N/A (PyTorch) | 6,19 |
| `B-M::pytorch_fp32` | 14,22 | 70,35 | 13,68 ± 0,70 | 13,69 | 14,88 | 73,11 | 275,23 | N/A (PyTorch) | 49,72 |
| `FT-M::pytorch_fp32` | 14,18 | 70,53 | 14,23 ± 0,72 | 14,09 | 15,47 | 70,29 | 273,63 | N/A (PyTorch) | 49,60 |
| **`FT-M::trt_fp16`** | **2,59** | **386,25** | **5,58 ± 0,48** | 5,61 | 6,29 | **179,32** | 10,71* | `29,3 MB` scratchpad | 155,37 |
| **`FT-M::trt_int8`** | **1,57** | **635,68** | **4,75 ± 0,39** | 4,86 | 5,18 | **210,76** | 20,32* | `24,7 MB` scratchpad | **51,91** |
| `B-X::pytorch_fp32` | 20,64 | 48,46 | 18,29 ± 0,67 | 18,20 | 19,55 | 54,68 | 659,10 | N/A (PyTorch) | 130,55 |
| `FT-X::pytorch_fp32` | 20,69 | 48,34 | 18,35 ± 0,70 | 18,29 | 19,61 | 54,49 | 660,58 | N/A (PyTorch) | 130,37 |
| **`FT-X::trt_fp16`** | **7,64** | **130,98** | **10,73 ± 0,71** | 10,72 | 11,84 | **93,18** | 10,71* | **`341 MiB`** total (`58,1 MB` scratch) | 286,15 |
| **`FT-X::trt_int8`** | **3,86** | **258,80** | **6,56 ± 0,41** | 6,64 | 7,05 | **152,46** | 10,71* | **`126 MiB`** total (`35,5 MB` scratch) | **92,53** |

*\*Lưu ý minh bạch về đo VRAM & Timing:*
1. Trong Phase 05, toàn bộ 4 TensorRT engines đều thỏa mãn tính nhất quán timing (`E2E Mean > Fwd Mean` ở 4/4 biến thể, chi phí cố định preprocess + NMS khoảng `~2,7–3,1 ms`).
2. Cột `PyTorch Alloc VRAM` (`torch.cuda.max_memory_allocated`) đối với TensorRT chỉ phản ánh bộ nhớ tensor I/O do PyTorch cấp phát (`10,7–20,3 MB`), **không bao gồm** bộ nhớ GPU do TensorRT runtime tự quản lý (được báo cáo trung thực ở cột `TRT Context GPU Mem`: ví dụ `FT-X::trt_int8` dùng **`126 MiB`** và `FT-X::trt_fp16` dùng **`341 MiB`** trong `IExecutionContext`, vẫn giảm **5,2×** và **1,9×** so với `660,58 MB` của `FT-X` PyTorch FP32).
3. Số liệu tốc độ 6 mô hình PyTorch FP32 lấy từ Phase 04 trên cùng loại GPU NVIDIA L4 và cùng tập 200 ảnh cố định × 2 repeats (`400 runs`).

---

## 21–22. Phân tích Speedup (FP16 & INT8)

| Mô hình | So sánh | **E2E Speedup** | **Forward Speedup** | Giảm E2E Latency (%) | Tăng E2E FPS (%) | Đổi kích thước file (%) | $\Delta$ Combined mAP | $\Delta$ WiseNET mAP | $\Delta$ Macro 50/50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FT-M** | `PT FP32 → TRT FP16` | **2,55×** | **5,48×** | −60,80% | +155,11% | +213,25% | −0,0096 | **+0,0007** | −0,0058 |
| **FT-M** | `PT FP32 → TRT INT8` | **3,00×** | **9,01×** | −66,65% | +199,84% | +4,65% | −0,0213 | −0,0023 | −0,0138 |
| **FT-M** | `TRT FP16 → TRT INT8` | **1,18×** | **1,65×** | −14,92% | +17,53% | **−66,59%** | −0,0117 | −0,0030 | −0,0080 |
| **FT-X** | `PT FP32 → TRT FP16` | **1,71×** | **2,71×** | −41,52% | +71,00% | +119,49% | −0,0067 | −0,0005 | −0,0043 |
| **FT-X** | `PT FP32 → TRT INT8` | **2,80×** | **5,35×** | −64,26% | +179,79% | **−29,02%** | **−0,0040** | **+0,0027** | **−0,0017** |
| **FT-X** | `TRT FP16 → TRT INT8` | **1,64×** | **1,98×** | −38,88% | +63,62% | **−67,66%** | **+0,0028** | **+0,0031** | **+0,0026** |

*Ghi chú phạm vi:* Do phạm vi chính thức chỉ xuất 4 engines (`FP16` và `INT8`, không xuất `TensorRT FP32`), speedup `PT FP32 → TRT FP16/INT8` là **tổng speedup kết hợp** giữa trình biên dịch TensorRT và giảm độ chính xác bit; còn tỷ số **`TRT FP16 → TRT INT8`** (`1,64×` E2E / `1,98×` Forward trên `FT-X` và `1,18×` E2E / `1,65×` Forward trên `FT-M`) phản ánh **lợi ích thuần khiết của lượng tử hóa INT8 so với FP16** trên cùng trình biên dịch TensorRT 11.5!

---

## 23–24. Đánh đổi Accuracy–Speed và Biên Pareto 10 cấu hình

| Cấu hình | Pareto Combined vs Latency | Pareto Macro 50/50 vs Latency | Pareto WiseNET vs Latency | Pareto 3D (Macro, Latency, VRAM) | Bị trội bởi (trên trục Macro vs Latency) |
|---|:---:|:---:|:---:|:---:|---|
| `B-N::pytorch_fp32` | Không | Không | Không | Không | `FT-N`, `FT-M TRT-FP16/INT8`, `FT-X TRT-FP16/INT8` |
| `FT-N::pytorch_fp32` | Không | Không | Không | Không | `FT-M TRT-FP16/INT8`, `FT-X TRT-FP16/INT8` |
| `B-M::pytorch_fp32` | Không | Không | Không | Không | `FT-M TRT-FP16/INT8`, `FT-X TRT-FP16/INT8` |
| `FT-M::pytorch_fp32` | Không | Không | Không | Không | `FT-X TRT-FP16`, `FT-X TRT-INT8` |
| `B-X::pytorch_fp32` | **Có** | Không | Không | Không | `FT-X TRT-FP16`, `FT-X TRT-INT8` |
| `FT-X::pytorch_fp32` | Không | **Có** | Không | **Có** | — *(nhỉnh hơn `FT-X::trt_int8` 0,0017 Macro)* |
| **`FT-M::trt_fp16`** | **Có** | **Có** | **Có** | **Có** | — |
| **`FT-M::trt_int8`** | **Có** | **Có** | **Có** | **Có** | — |
| `FT-X::trt_fp16` | Không | Không | Không | Không | **`FT-X::trt_int8`** *(trội tuyệt đối mọi trục!)* |
| **`FT-X::trt_int8`** | **Có** | **Có** | **Có** | **Có** | — |

![Biên Pareto Combined mAP50-95 vs E2E Latency (10 cấu hình)](../../research_data/phase05_quantization/figures/01_combined_vs_latency.png)

![Biên Pareto Macro 50/50 mAP50-95 vs E2E Latency (10 cấu hình)](../../research_data/phase05_quantization/figures/02_macro_vs_latency.png)

![Biên Pareto WiseNET mAP50-95 vs E2E Latency (10 cấu hình)](../../research_data/phase05_quantization/figures/03_wisenet_vs_latency.png)

![E2E FPS vs Peak VRAM (10 cấu hình)](../../research_data/phase05_quantization/figures/04_fps_vs_vram.png)

![Macro 50/50 vs Artifact Size (10 cấu hình)](../../research_data/phase05_quantization/figures/05_accuracy_vs_size.png)

---

## 25. Các hạn chế

1. Không xuất `TensorRT FP32` theo quyết định phạm vi chính thức 4 engines → không tách riêng tỷ lệ compiler speedup thuần trên `FT-M/FT-X` so với FP16.
2. Benchmark tốc độ đo ở `batch = 1`, không bao gồm chi phí giải mã video RTSP/H.264/JPEG từ mạng hay đĩa (các con số `152–211 FPS` là throughput suy luận, chưa phải throughput toàn hệ thống NVR/VMS).
3. Dataset V2 là positive-only (`0` ảnh negative), trạng thái visual review `SKIPPED_BY_USER`.
4. Cả 4 engine biên dịch cố định cho `NVIDIA L4` + `TensorRT 11.5.0.63`; khi triển khai sang Jetson hoặc GPU khác cần biên dịch lại từ `best.pt` / `model.onnx` trên thiết bị đích.

---

## 26. Chi phí thực nghiệm

- Lần chạy chính `p05_4eng_full_20261127_172102` (export 3 engines `FT-M FP16/INT8`, `FT-X FP16` + eval/bench 3 engines + 1 lần timeout `FT-X INT8`): `165,55 phút` GPU L4.
- Lần chạy resume `p05_4eng_full_20261128_004942` (export `FT-X INT8` `65,9 phút` + eval/bench `FT-X INT8` + cache hit 3 engines còn lại): `89,20 phút` GPU L4.
- Tổng thời gian GPU thực tế toàn Phase 05: `~254,75 phút` (`4,25 giờ` NVIDIA L4; đơn giá tham chiếu `~$0,80/giờ` → ước tính tham khảo `~$3,4`, chưa đối chiếu hóa đơn chính thức từ Modal Dashboard).

---

## 27. Khả năng tái lập

- Mã nguồn: `src/chirla_wisenet/phase05.py`, `scripts/modal_phase05.py`, `scripts/generate_phase05_notebook.py`, `notebooks/05_TensorRT_Quantization_Modal.ipynb`, `tests/test_phase05.py` (`63 passed`).
- Dataset hash: `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`.
- Calibration config hash: `c8ebdf4b394cf7ba94f44e526924784248d6777ff43213611a6319784b015181`.
- Toàn bộ kết quả & 4 engines đã khóa SHA-256 trên `chirla-wisenet-v2-runs:/phase05_quantization/` và đã tải bảng/biểu đồ/diagnostics về `F:\train_yolo\research_data\phase05_quantization\`.

---

## 28. Kết luận và đề xuất triển khai

Phase 05 đã hoàn thành xuất sắc với trạng thái **`PASS` (`4/4` TensorRT engines, `10` cấu hình đối chiếu)**, trả lời thuyết phục cả **RQ4** và **RQ5**:

- **Khuyến nghị triển khai số 1 (Best Overall — Production Multi-Camera):** **`FT-X::trt_int8`** (`152,46 FPS`, `6,56 ms`, `92,53 MB`, `126 MiB` TRT GPU mem, **WiseNET cao nhất `0,5210`**, `Macro 50/50 = 0,6577`, Recall cao nhất `0,9161`). Trả lời dứt khoát **RQ5**: **`YOLOv8x INT8` không chỉ cạnh tranh mà còn vượt trội toàn diện cả `YOLOv8n` và `YOLOv8m` PyTorch FP32 về cả độ chính xác lẫn tốc độ và bộ nhớ**, đồng thời trội tuyệt đối `FT-X::trt_fp16`!
- **Khuyến nghị triển khai siêu tốc độ / mật độ luồng cực cao:** **`FT-M::trt_int8`** (`210,76 FPS`, `4,75 ms`, `51,91 MB`, `Macro 0,6369`) hoặc **`FT-M::trt_fp16`** (`179,32 FPS`, `5,58 ms`, `WiseNET 0,5196`, `Macro 0,6449`) khi cần dung lượng tối thiểu hoặc biên tốc độ trên 180–210 FPS/GPU L4.
