# BÁO CÁO NGHIÊN CỨU PHASE 04: ĐÁNH GIÁ CUỐI CÙNG 6 MÔ HÌNH YOLOv8 TRƯỚC VÀ SAU FINE-TUNING TRÊN DATASET CHIRLA + WISENET V2 (NVIDIA L4)

**Dự án:** CHIRLA + WiseNET Multi-Camera Indoor Person Detection  
**Giai đoạn:** Phase 04 — Final Evaluation (6-Model Benchmark: `B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`)  
**Trạng thái thực nghiệm:** `PASS` (18/18 lượt đánh giá độ chính xác, 6/6 benchmark tốc độ/VRAM, 6/6 phân tích lỗi, 7/7 lưới dự đoán định tính)  
**Dataset Lock Hash (SHA-256):** `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`  
**Phần cứng chuẩn hóa duy nhất:** `NVIDIA L4` (22.08 GB VRAM, Modal Cloud) — FP32 (`half=False`), `imgsz=640`, `batch=1` (benchmark tốc độ), `Ultralytics 8.4.220`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`

---

## 1. Tóm tắt nghiên cứu

Báo cáo này trình bày kết quả đánh giá cuối cùng (Phase 04) cho **6 mô hình YOLOv8** thuộc 3 họ kích thước (`YOLOv8n`, `YOLOv8m`, `YOLOv8x`) trước và sau khi fine-tuning hai giai đoạn (Phase 03): ba mô hình COCO pretrained (`B-N`, `B-M`, `B-X`) và ba mô hình fine-tuned (`FT-N`, `FT-M`, `FT-X`). Toàn bộ 6 mô hình được đánh giá trên **cùng một phần cứng NVIDIA L4 của Modal Cloud**, **cùng Dataset CHIRLA + WiseNET V2 đã khóa** (tập Test gồm `1.992` ảnh và `6.281` nhãn `person`), **cùng cấu hình FP32 `imgsz=640`** và **cùng giao thức đánh giá Ultralytics (`classes=[0]`, `single_cls=False`, `conf=0.001`, `iou=0.7`)**.

Các phát hiện cốt lõi của nghiên cứu gồm:

1. **Fine-tuning cải thiện vượt bậc trên miền mục tiêu WiseNET ở cả 3 họ kích thước**: `mAP50-95` trên WiseNET tăng từ `0.3960 → 0.5111` (**+0.1151 / +29.05%**) ở `YOLOv8n`, từ `0.3988 → 0.5189` (**+0.1202 / +30.13%**) ở `YOLOv8m`, và từ `0.4032 → 0.5183` (**+0.1151 / +28.55%**) ở `YOLOv8x`. Đồng thời, chỉ số **Macro 50/50 mAP50-95** (trung bình cân bằng giữa CHIRLA và WiseNET) tăng ở cả 3 họ: `FT-N` (`+0.0675 / +12.88%`), `FT-M` (`+0.0254 / +4.07%`), và `FT-X` (`+0.0076 / +1.17%`, đạt đỉnh `0.6594`).
2. **Suy giảm cục bộ trên CHIRLA ở `FT-M` và `FT-X` có nguyên nhân thực nghiệm rõ ràng**: Trong khi `FT-N` tăng trên cả hai nguồn (`+0.0200` CHIRLA, `+0.1151` WiseNET, `+0.0621` Combined), `FT-M` và `FT-X` giảm `mAP50-95` trên CHIRLA (`−0.0693` và `−0.0998`), kéo Combined `mAP50-95` của `FT-X` giảm `−0.0212` (`0.7585 → 0.7373`) do CHIRLA chiếm tới `75.45%` số ảnh và `78.35%` số box Test. Phân tích lỗi định lượng (`error_diagnostics.json`) chứng minh đây **không phải do suy giảm khả năng phát hiện người** — trái lại, Recall của `FT-X` trên CHIRLA **tăng** (`0.9466 → 0.9569`, đặc biệt Small Recall nhảy từ `71.88% → 92.93%`) — mà do **dịch chuyển độ khít khung ở ngưỡng IoU cao (`IoU ≥ 0.75`)** (`94.98% → 87.64%`, tập trung mạnh ở `chirla/camera_4`: `99.48% → 58.95%`) kết hợp với việc GT gốc của CHIRLA được khởi tạo bởi chính `YOLOv8x` pretrained.
3. **Đánh đổi Accuracy–Latency–VRAM trên NVIDIA L4**: Cả 6 mô hình đều vượt xa ngưỡng thời gian thực 30 FPS trên NVIDIA L4 ở `batch=1` FP32 (`54.49–87.12 FPS` end-to-end). Fine-tuning hầu như không làm thay đổi độ trễ hay VRAM của từng họ (`FT-N`: `11.48 ms / 87.12 FPS / 50.82 MB`; `FT-M`: `14.23 ms / 70.29 FPS / 273.63 MB`; `FT-X`: `18.35 ms / 54.49 FPS / 660.58 MB`).
4. **Pareto frontier**: Trên trục **Combined mAP50-95 vs E2E Latency**, biên Pareto gồm `{FT-N, B-M, FT-M, B-X}` (`B-N` bị trội bởi `FT-N`; `FT-X` bị trội bởi `B-X`). Trên trục **Macro 50/50 mAP50-95 vs E2E Latency** và không gian 3D **(Macro, Latency, VRAM)**, chỉ duy nhất `B-N` bị trội hoàn toàn (bởi `FT-N`), còn cả 5 mô hình `{FT-N, B-M, FT-M, B-X, FT-X}` đều nằm trên biên Pareto.
5. **Khuyến nghị cho Phase 05 (FP16/INT8 Quantization)**: Chọn **`FT-X`** làm ứng viên chính (Macro 50/50 cao nhất `0.6594`, Recall cao nhất `0.9156`, dư địa giảm latency/VRAM lớn nhất từ `18.35 ms / 660.58 MB`), kèm **`FT-M`** (`0.6507` Macro, `0.5189` WiseNET, `70.29 FPS`) làm ứng viên cân bằng Pareto và **`B-X`** (tùy chọn đối chứng) nếu muốn theo dõi độ nhạy lượng tử hóa trên miền Combined thiên CHIRLA (`0.7585`).

---

## 2. Mục tiêu Phase 04

Phase 04 được thiết kế nhằm đóng vai trò **cổng kiểm định khoa học cuối cùng cho toàn bộ các mô hình FP32** trước khi chuyển sang Phase 05 (lượng tử hóa FP16/INT8 TensorRT). Cụ thể, Phase 04 thực hiện 9 mục tiêu:

1. Đo độ chính xác toàn diện của cả 6 mô hình (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`) theo chuẩn COCO trên cùng Dataset V2.
2. So sánh định lượng trước/sau fine-tuning (chênh lệch tuyệt đối và phần trăm tương đối) trên từng họ `n / m / x`.
3. Tách biệt đánh giá theo từng miền dữ liệu **CHIRLA** (`1.503` ảnh) và **WiseNET** (`489` ảnh) bên cạnh **Combined** (`1.992` ảnh) và **Macro 50/50**.
4. Đo **inference latency** (Forward thuần và End-to-End có kiểm soát), **FPS**, và **GPU VRAM** (Allocated, Reserved, Incremental) công bằng trên cùng NVIDIA L4.
5. Phân tích sâu các trường hợp suy giảm sau fine-tuning bằng bằng chứng thực nghiệm (TP/FP/FN, IoU≥0.75, kích thước box, phân rã theo camera).
6. Đánh giá sự đánh đổi đa mục tiêu **Accuracy – Latency – Memory**.
7. Xác định chính xác tập mô hình nằm trên **Pareto frontier** và quan hệ trội (dominance).
8. Thiết lập chuẩn tham chiếu FP32 sạch (không trộn lẫn kết quả T4 trước đó) làm nền tảng cho **Phase 05 — FP16/INT8 Quantization**.
9. Tổng hợp báo cáo nghiên cứu hoàn chỉnh bằng tiếng Việt cùng toàn bộ bảng biểu, đồ thị và lưới hình ảnh định tính có thể tái lập.

**Ràng buộc tuân thủ tuyệt đối trong Phase 04:** Không huấn luyện lại, không chỉnh sửa trọng số checkpoint, không áp dụng lượng tử hóa FP16/INT8, không sửa đổi Dataset V2 hay phân chia train/val/test.

---

## 3. Dataset và split

Toàn bộ thí nghiệm sử dụng **Dataset CHIRLA + WiseNET V2** đã khóa từ Notebook 01 (`01_Build_Dataset.ipynb`), được xác minh lại trực tiếp trên Modal Volume `chirla-wisenet-v2-data` trước khi chạy đánh giá:

- **Dataset Hash (SHA-256):** `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`
- **Build Code ID:** `3dea46dcd2c9b73e78936bc30e289dae6e322cf68451a566fedea6f8eac54629`
- **Run Key:** `951fc13ade678589828ed5c06387b42b155430f20d9abdfec289ba901371f163`
- **Schema:** `v2`, 1 lớp duy nhất `{0: "person"}`, **positive-only** (`0` ảnh negative).
- **Structural QA:** `PASS` (đã kiểm tra cấu trúc và 24 mẫu ngẫu nhiên).
- **Visual Review Status:** `SKIPPED_BY_USER` (ghi nhận rõ như một hạn chế trong Mục 16).

| Split | CHIRLA (ảnh) | WiseNET (ảnh) | Combined (ảnh) | Tỷ trọng CHIRLA / WiseNET |
|---|---:|---:|---:|---:|
| Train | 13.514 | 3.254 | **16.768** | 80.59% / 19.41% |
| Validation | 2.189 | 540 | **2.729** | 80.21% / 19.79% |
| **Test (Đánh giá Phase 04)** | **1.503** | **489** | **1.992** | **75.45% / 24.55%** |
| **Tổng cộng** | **17.206** | **4.283** | **21.489** | **80.07% / 19.93%** |

Tổng số bounding box toàn tập là **56.493**, riêng tập **Test** chứa **6.281 GT boxes**:
- **CHIRLA Test:** `1.503` ảnh, `4.921` GT boxes (`78.35%` tổng số box Test; gồm `245` Large, `4.068` Medium, `608` Small; phân bố trên 5 camera `camera_1..5`).
- **WiseNET Test:** `489` ảnh, `1.360` GT boxes (`21.65%` tổng số box Test; gồm `94` Large, `792` Medium, `474` Small; phân bố trên 5 camera `SmartCamera_1..5`).

**Lưu ý quan trọng về cấu trúc Test:** Do tỷ lệ ảnh (`75.45%` vs `24.55%`) và đặc biệt là tỷ lệ box (`78.35%` vs `21.65%`) nghiêng mạnh về CHIRLA, chỉ số **Combined mAP** tự nhiên bị chi phối gần 4:1 bởi CHIRLA. Vì vậy, báo cáo trình bày song song **Combined**, **CHIRLA riêng**, **WiseNET riêng**, và bổ sung chỉ số **Macro 50/50** (gán trọng số bằng nhau 50% CHIRLA + 50% WiseNET).

---

## 4. Sáu mô hình được đánh giá

Cả 6 checkpoint được tải trực tiếp từ Modal Volume `chirla-wisenet-v2-runs` (3 trọng số fine-tuned đã có sẵn từ Phase 03 tại `/runs/models/yolov8{n,m,x}/best.pt` và 3 trọng số COCO pretrained chuẩn tại `/runs/weights_cache/yolov8{n,m,x}.pt`), xác minh bằng hàm băm SHA-256 và kiểm tra dtype `torch.float32`.

| ID | Họ mô hình | Loại | `nc` | Số tham số | Dung lượng (MB) | Độ chính xác | SHA-256 (12 ký tự đầu) |
|---|---|---|---:|---:|---:|---|---|
| **B-N** | YOLOv8n | COCO Pretrained | 80 | 3.157.200 | 6.25 | FP32 | `f59b3d833e2f` |
| **FT-N** | YOLOv8n | Fine-tuned (`best.pt`) | 1 | 3.138.003 | 6.19 | FP32 | `c9748d11f106` |
| **B-M** | YOLOv8m | COCO Pretrained | 80 | 25.902.640 | 49.72 | FP32 | `5d4a90cdc7a2` |
| **FT-M** | YOLOv8m | Fine-tuned (`best.pt`) | 1 | 25.856.899 | 49.60 | FP32 | `ac93a4e084f2` |
| **B-X** | YOLOv8x | COCO Pretrained | 80 | 68.229.648 | 130.55 | FP32 | `3df4ada6b4da` |
| **FT-X** | YOLOv8x | Fine-tuned (`best.pt`) | 1 | 68.153.571 | 130.37 | FP32 | `c4c772901229` |

Sự chênh lệch rất nhỏ về số tham số (`~19k–76k` tham số) và dung lượng (`0.06–0.18 MB`) giữa mô hình Pretrained và Fine-tuned cùng họ xuất phát từ việc tầng classification head giảm từ 80 lớp COCO xuống 1 lớp `person`.

![Dung lượng file trọng số của 6 mô hình](../../research_data/phase04_final/figures/09_weights_size.png)

---

## 5. Môi trường NVIDIA L4

Toàn bộ các phép đo chính thức của Phase 04 (cả 18 lượt đánh giá độ chính xác, 6 lượt benchmark tốc độ/VRAM, 6 lượt chẩn đoán lỗi và 7 lưới dự đoán định tính) được thực thi trong một phiên GPU duy nhất trên **Modal Cloud**:

| Thành phần | Giá trị thực đo (`environment.json`) |
|---|---|
| Nền tảng thực thi | Modal Cloud (`scripts/modal_phase04.py`, `--detach`) |
| GPU | `NVIDIA L4` (Ada Lovelace, **22.08 GB** VRAM) |
| CUDA / PyTorch | `CUDA 13.2` / `PyTorch 2.15.0+cu132` |
| Ultralytics | `8.4.220` |
| Python / OpenCV / NumPy | `3.12.16` / `5.1.0` / `2.5.5` |
| Precision | `FP32` (`half=False`, kiểm tra trực tiếp `param.dtype == torch.float32`) |
| Modal Volumes tái sử dụng | `chirla-wisenet-v2-data` (Dataset V2), `chirla-wisenet-v2-runs` (Checkpoints & Phase 04 outputs) |

> **Ghi chú kỹ thuật:** Phiên bản `Ultralytics 8.4.220` phát ra cảnh báo không nghiêm trọng (`WARNING 'half' is deprecated and will be removed in the future. Use 'quantize' instead.`). Tuy nhiên, script Phase 04 đã xác minh tường minh toàn bộ tham số mô hình đều ở `FP32` (`torch.float32`) trong suốt quá trình đánh giá và benchmark. Cảnh báo này sẽ được tính đến khi viết pipeline Phase 05.

---

## 6. Evaluation protocol

Để đảm bảo **công bằng tuyệt đối** giữa 3 mô hình COCO 80 lớp (`B-N/M/X`) và 3 mô hình Fine-tuned 1 lớp (`FT-N/M/X`), giao thức đánh giá được chuẩn hóa nghiêm ngặt trong `src/chirla_wisenet/phase04.py` và `scripts/modal_phase04.py`:

1. **Lọc lớp chuẩn (`classes=[0]`, `single_cls=False`)**:
   - Trên COCO, lớp `0` là `person`. Việc truyền `classes=[0]` và `single_cls=False` đảm bảo các mô hình pretrained 80 lớp chỉ xuất và tính điểm cho dự đoán lớp `person`, tuyệt đối không gộp nhầm 79 lớp khác (ghế, bàn, balo, laptop...) thành `person`.
   - **Kiểm chứng Sanity Check trước khi đánh giá (trên 8 ảnh mẫu):**
     - `B-N`: phát hiện `60` box không phải `person` ở chế độ thô → `0` box sau lọc `classes=[0]`.
     - `B-M`: phát hiện `149` box không phải `person` ở chế độ thô → `0` box sau lọc `classes=[0]`.
     - `B-X`: phát hiện `167` box không phải `person` ở chế độ thô → `0` box sau lọc `classes=[0]`.
     - `FT-N`, `FT-M`, `FT-X`: `0` box ngoài lớp `person` ở cả hai chế độ.
2. **Tham số đánh giá COCO (`model.val`)**:
   - `imgsz=640`, `batch=16`, `conf=0.001`, `iou=0.7`, `max_det=300`, `half=False`, `rect=False`, `augment=False`, `plots=False`, `device=0`.
   - Mỗi mô hình được đánh giá trên 3 cấu hình YAML: `test_combined.yaml` (`1.992` ảnh), `test_chirla.yaml` (`1.503` ảnh), `test_wisenet.yaml` (`489` ảnh) → tổng cộng **18 lượt đánh giá độc lập**.
   - **Lưu ý về Precision/Recall trong bảng chính thức:** Ultralytics `box.mp` và `box.mr` được trích xuất tại **điểm vận hành tối ưu F1 (max-F1)** trên đường cong Precision–Recall (không phải tại ngưỡng cố định `conf=0.25`). Ngưỡng cố định `conf=0.25, iou=0.50` được dùng riêng trong module chẩn đoán lỗi (Mục 14–15) để so sánh trực tiếp TP/FP/FN và IoU giữa các mô hình.
3. **Giao thức Benchmark tốc độ & VRAM (`batch=1`, FP32)**:
   - Giải phóng bộ nhớ (`gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.reset_peak_memory_stats()`) trước mỗi mô hình.
   - **Chế độ 1 — Forward thuần (`forward_ms`, `forward_fps`)**: Tensor giả lập FP32 kích thước `(1, 3, 640, 640)` trên GPU; `30` lượt warmup + `200` lượt đo có đồng bộ `torch.cuda.synchronize()` và `torch.cuda.Event`.
   - **Chế độ 2 — End-to-End có kiểm soát (`e2e_ms`, `e2e_fps`)**: Tập cố định **200 ảnh Test thực** (150 ảnh CHIRLA + 50 ảnh WiseNET, cùng danh sách ảnh cố định cho cả 6 mô hình) được nạp sẵn dưới dạng mảng BGR trong RAM; `20` ảnh warmup + `200 ảnh × 2 lần lặp = 400 lượt đo` có `torch.cuda.synchronize()`.
   - **Phạm vi đo E2E (`e2e_scope`)**: Bao gồm `letterbox preprocess + chuyển CPU→GPU + fused FP32 forward + NMS postprocess`; **không** bao gồm thời gian đọc ổ đĩa và giải mã JPEG từ disk.
   - **Bộ nhớ GPU**: Ghi nhận đồng thời `peak_vram_allocated_mb`, `peak_vram_reserved_mb`, và `peak_vram_incremental_mb` (mức tăng thêm so với trạng thái nền).

---

## 7. Kết quả Combined (Test 1.992 ảnh)

Bảng tổng hợp độ chính xác chính thức trên toàn bộ tập **Combined Test (`1.992` ảnh, `6.281` GT boxes)** trên NVIDIA L4:

| Mô hình | Họ | Loại | mAP50 | mAP50-95 | Precision (max-F1) | Recall (max-F1) | F1 (max-F1) |
|---|---|---|---:|---:|---:|---:|---:|
| **B-N** | YOLOv8n | Pretrained | 0.8781 | 0.5659 | 0.9051 | 0.7550 | 0.8233 |
| **FT-N** | YOLOv8n | Fine-tuned | 0.8718 | 0.6280 | 0.8534 | 0.8807 | 0.8668 |
| **B-M** | YOLOv8m | Pretrained | 0.9396 | 0.7144 | 0.9048 | 0.8938 | 0.8993 |
| **FT-M** | YOLOv8m | Fine-tuned | 0.9241 | 0.7236 | 0.8968 | 0.8917 | 0.8942 |
| **B-X** | YOLOv8x | Pretrained | **0.9527** | **0.7585** | **0.9430** | 0.8877 | **0.9145** |
| **FT-X** | YOLOv8x | Fine-tuned | 0.9294 | 0.7373 | 0.8982 | **0.9156** | 0.9068 |

**Nhận xét chính trên Combined Test:**
- **`B-X` đạt đỉnh Combined mAP50-95 (`0.7585`) và mAP50 (`0.9527`)**, cao hơn `FT-X` (`0.7373`) khoảng `0.0212` (`2.12` điểm phần trăm). Tuy nhiên, **`FT-X` đạt Recall cao nhất toàn bộ 6 mô hình (`0.9156`)**, cao hơn `B-X` (`0.8877`) tới `+2.79` điểm phần trăm.
- **`FT-N` tạo bước nhảy lớn nhất trên Combined**: tăng `+0.0621` `mAP50-95` (`+10.97%`), tăng `+12.56 pp` Recall (`0.7550 → 0.8807`), nâng F1 từ `0.8233 → 0.8668`.
- **`FT-M` vượt `B-M` trên Combined mAP50-95** (`0.7236` vs `0.7144`, `+0.0092 / +1.28%`), dù `mAP50` giảm nhẹ (`0.9396 → 0.9241`).

![So sánh Combined mAP50-95 của 6 mô hình](../../research_data/phase04_final/figures/01_combined_map50_95.png)

![So sánh Precision và Recall (max-F1) trên Combined Test](../../research_data/phase04_final/figures/04_precision_recall.png)

---

## 8. Kết quả CHIRLA (Test 1.503 ảnh)

Tập **CHIRLA Test (`1.503` ảnh, `4.921` GT boxes)** chiếm `78.35%` số nhãn toàn tập Test và có đặc điểm quan trọng là nhãn gốc được khởi tạo bán tự động bằng `YOLOv8x` pretrained.

| Mô hình | Họ | Loại | CHIRLA mAP50 | CHIRLA mAP50-95 | CHIRLA Precision | CHIRLA Recall |
|---|---|---|---:|---:|---:|---:|
| **B-N** | YOLOv8n | Pretrained | 0.8932 | 0.6524 | 0.9191 | 0.7521 |
| **FT-N** | YOLOv8n | Fine-tuned | 0.8837 | 0.6724 | 0.8407 | 0.9032 |
| **B-M** | YOLOv8m | Pretrained | 0.9639 | 0.8518 | 0.9191 | 0.9112 |
| **FT-M** | YOLOv8m | Fine-tuned | 0.9364 | 0.7825 | 0.9048 | 0.9055 |
| **B-X** | YOLOv8x | Pretrained | **0.9757** | **0.9003** | **0.9699** | 0.9034 |
| **FT-X** | YOLOv8x | Fine-tuned | 0.9435 | 0.8004 | 0.9041 | **0.9309** |

**Nhận xét chính trên CHIRLA:**
- `B-X` đạt mức `mAP50-95 = 0.9003` và `Precision = 0.9699` — một con số cực kỳ cao đối với bài toán camera giám sát đa góc nhìn, phản ánh sự tương đồng rất chặt giữa phân bố khung dự đoán của `B-X` với quy ước nhãn gốc CHIRLA.
- Sau fine-tuning đa miền (gộp cả WiseNET), `FT-N` vẫn **tăng** `+0.0200` (`0.6524 → 0.6724`) và tăng mạnh Recall (`0.7521 → 0.9032`), nhưng `FT-M` giảm `−0.0693` (`0.8518 → 0.7825`) và `FT-X` giảm `−0.0998` (`0.9003 → 0.8004`). Dù vậy, **`FT-X` lại đạt CHIRLA Recall cao nhất (`0.9309`)** trong cả 6 mô hình.

---

## 9. Kết quả WiseNET (Test 489 ảnh)

Tập **WiseNET Test (`489` ảnh, `1.360` GT boxes)** đại diện cho miền camera giám sát có góc nhìn đa dạng, tỷ lệ người nhỏ/xa cao (`34.85%` là box Small so với `12.36%` ở CHIRLA), và nhãn độc lập không do YOLOv8x khởi tạo.

| Mô hình | Họ | Loại | WiseNET mAP50 | WiseNET mAP50-95 | WiseNET Precision | WiseNET Recall |
|---|---|---|---:|---:|---:|---:|
| **B-N** | YOLOv8n | Pretrained | 0.8458 | 0.3960 | 0.8513 | 0.7794 |
| **FT-N** | YOLOv8n | Fine-tuned | 0.8924 | 0.5111 | 0.8906 | 0.8228 |
| **B-M** | YOLOv8m | Pretrained | 0.8635 | 0.3988 | 0.8603 | 0.8243 |
| **FT-M** | YOLOv8m | Fine-tuned | **0.9099** | **0.5189** | **0.8917** | 0.8243 |
| **B-X** | YOLOv8x | Pretrained | 0.8655 | 0.4032 | 0.8531 | 0.8324 |
| **FT-X** | YOLOv8x | Fine-tuned | 0.9017 | 0.5183 | 0.8747 | **0.8684** |

**Nhận xét chính trên WiseNET (phát hiện nổi bật):**
- **Các mô hình COCO Pretrained bị trần nghiêm trọng trên WiseNET**: Tăng kích thước mô hình gấp 21.6 lần từ `B-N` (`3.16M`) lên `B-X` (`68.23M`) chỉ cải thiện `WiseNET mAP50-95` vỏn vẹn **`+0.0071`** (`0.3960 → 0.4032`)! Điều này chứng tỏ nút thắt cổ chai trên WiseNET là **lệch miền (domain & annotation shift)** chứ không phải dung lượng mạng.
- **Fine-tuning phá vỡ hoàn toàn trần hiệu năng này ở cả 3 họ**: Ngay cả mô hình nhỏ nhất **`FT-N` (`0.5111`) cũng vượt xa mô hình lớn nhất `B-X` (`0.4032`) tới `+0.1079` (`+10.79 pp`)** trên WiseNET với tốc độ nhanh hơn 1.6× và VRAM nhỏ hơn 13×!
- `FT-M` (`0.5189`) và `FT-X` (`0.5183`) gần như ngang bằng về `mAP50-95` trên WiseNET, trong đó `FT-M` nhỉnh hơn về Precision (`0.8917`) còn `FT-X` nổi trội về Recall (`0.8684`).

![So sánh CHIRLA vs WiseNET mAP50-95 của 6 mô hình](../../research_data/phase04_final/figures/02_chirla_vs_wisenet_map50_95.png)

---

## 10. So sánh Macro 50/50

Vì Combined Test có tỷ trọng 75.45% CHIRLA / 24.55% WiseNET (theo ảnh) và 78.35% / 21.65% (theo box), chỉ số **Macro 50/50** được tính làm **chỉ số bổ sung cân bằng giữa hai miền**:

$$\text{Macro}_{50/50} = \frac{1}{2}\left(\text{Metric}_{\text{CHIRLA}} + \text{Metric}_{\text{WiseNET}}\right)$$

| Mô hình | CHIRLA mAP50-95 | WiseNET mAP50-95 | Combined mAP50-95 | **Macro 50/50 mAP50-95** | Macro 50/50 mAP50 | Chênh lệch (CHIRLA − WiseNET) |
|---|---:|---:|---:|---:|---:|---:|
| **B-N** | 0.6524 | 0.3960 | 0.5659 | 0.5242 | 0.8695 | +0.2564 |
| **FT-N** | 0.6724 | 0.5111 | 0.6280 | 0.5917 | 0.8880 | +0.1613 |
| **B-M** | 0.8518 | 0.3988 | 0.7144 | 0.6253 | 0.9137 | +0.4530 |
| **FT-M** | 0.7825 | **0.5189** | 0.7236 | 0.6507 | **0.9231** | +0.2636 |
| **B-X** | **0.9003** | 0.4032 | **0.7585** | 0.6517 | 0.9206 | +0.4971 |
| **FT-X** | 0.8004 | 0.5183 | 0.7373 | **0.6594** | 0.9226 | +0.2821 |

**Ý nghĩa nghiên cứu:**
- Dưới góc nhìn cân bằng đa miền (`Macro 50/50`), **cả 3 mô hình Fine-tuned đều vượt đối thủ Pretrained cùng họ** và thu hẹp mạnh khoảng cách lệch miền (`CHIRLA − WiseNET` giảm từ `+0.4971` ở `B-X` xuống `+0.2821` ở `FT-X`, và từ `+0.4530` ở `B-M` xuống `+0.2636` ở `FT-M`).
- **`FT-X` đứng số 1 về Macro 50/50 mAP50-95 (`0.6594`)**, theo sát ngay sau là `B-X` (`0.6517`) và `FT-M` (`0.6507`, chỉ kém `FT-X` `0.0086` nhưng nhanh hơn 1.29× và nhẹ hơn 2.6×).

![So sánh Macro 50/50 mAP50-95 của 6 mô hình](../../research_data/phase04_final/figures/03_macro_50_50_map50_95.png)

---

## 11. Phân tích trước/sau fine-tuning

Bảng tổng hợp chênh lệch tuyệt đối ($\Delta_{\text{abs}}$) và tương đối ($\Delta_{\text{rel}}$) từ `before_after_comparison.csv`:

| Họ | Cặp so sánh | Combined mAP50-95 | CHIRLA mAP50-95 | WiseNET mAP50-95 | Macro 50/50 mAP50-95 | Combined Precision | Combined Recall | E2E FPS | Peak VRAM Alloc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLOv8n** | `B-N → FT-N` | **+0.0621 (+10.97%)** | **+0.0200 (+3.06%)** | **+0.1151 (+29.05%)** | **+0.0675 (+12.88%)** | −0.0517 (−5.71%) | **+0.1256 (+16.64%)** | +0.04 (+0.05%) | −0.02 MB (−0.04%) |
| **YOLOv8m** | `B-M → FT-M` | **+0.0092 (+1.28%)** | −0.0693 (−8.14%) | **+0.1202 (+30.13%)** | **+0.0254 (+4.07%)** | −0.0081 (−0.89%) | −0.0021 (−0.23%) | −2.82 (−3.86%) | −1.60 MB (−0.58%) |
| **YOLOv8x** | `B-X → FT-X` | −0.0212 (−2.79%) | −0.0998 (−11.09%) | **+0.1151 (+28.55%)** | **+0.0076 (+1.17%)** | −0.0448 (−4.75%) | **+0.0279 (+3.15%)** | −0.19 (−0.35%) | +1.48 MB (+0.22%) |

**Quy luật định lượng rút ra:**
1. **Lợi ích biên của fine-tuning tỷ lệ nghịch với dung lượng mô hình trên Combined, nhưng đồng đều (~+11.5 đến +12.0 pp) trên WiseNET**: Mô hình càng nhỏ (`YOLOv8n`), mức cải thiện tổng hợp càng lớn (`+10.97%` Combined, `+12.88%` Macro) do pretrained `B-N` ban đầu yếu trên cả hai miền.
2. **Chi phí suy luận gần như bằng 0**: Độ trễ E2E và Peak VRAM hầu như bất biến sau fine-tuning (`±0.05%` đến `±4.0%`, chủ yếu do biến thiên số box đầu vào NMS).

![Biến thiên trước và sau Fine-tuning theo từng miền](../../research_data/phase04_final/figures/05_before_after_deltas.png)

---

## 12. Latency / FPS / VRAM

Bảng đo tốc độ suy luận và bộ nhớ GPU công bằng trên **NVIDIA L4 (FP32, `imgsz=640`, `batch=1`, `200 ảnh × 2 repeats = 400 runs`)** từ `speed_benchmark.csv`:

| Mô hình | Forward Mean (ms) | Forward FPS | E2E Mean ± Std (ms) | E2E Median (ms) | E2E P90 (ms) | E2E P95 (ms) | **E2E FPS** | Preprocess / Infer / NMS (ms) | VRAM Alloc (MB) | VRAM Resv (MB) | VRAM Incr (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **B-N** | 10.716 | 93.31 | 11.484 ± 0.892 | 11.335 | 12.545 | 12.949 | **87.08** | 1.61 / 7.80 / 1.55 | 50.84 | 72.0 | 50.84 |
| **FT-N** | 10.743 | 93.09 | **11.478 ± 1.255** | 11.032 | 13.364 | 14.079 | **87.12** | 1.58 / 7.80 / 1.54 | **50.82** | **72.0** | **40.77** |
| **B-M** | 14.215 | 70.35 | 13.678 ± 0.697 | 13.686 | 14.627 | 14.876 | **73.11** | 1.51 / 10.16 / 1.48 | 275.23 | 360.0 | 269.95 |
| **FT-M** | 14.179 | 70.53 | 14.226 ± 0.718 | 14.093 | 15.163 | 15.474 | **70.29** | 1.58 / 10.45 / 1.58 | 273.63 | 368.0 | 258.11 |
| **B-X** | 20.637 | 48.46 | 18.287 ± 0.670 | 18.200 | 19.122 | 19.549 | **54.68** | 1.57 / 14.62 / 1.54 | 659.10 | 788.0 | 648.29 |
| **FT-X** | 20.689 | 48.34 | 18.352 ± 0.698 | 18.294 | 19.257 | 19.608 | **54.49** | 1.53 / 14.69 / 1.56 | 660.58 | 802.0 | 640.04 |

**Phân tích kỹ thuật về tốc độ và bộ nhớ trên NVIDIA L4:**
1. **Vì sao `E2E Mean` của `M/X` nhỏ hơn `Forward Mean` thuần?**: Trong `model.predict()` (E2E), Ultralytics tự động **fuse Conv2d + BatchNorm2d** trước khi suy luận, giúp giảm thời gian forward nội bộ xuống còn `10.16–10.45 ms` (`M`) và `14.62–14.69 ms` (`X`), trong khi bài đo `Forward` thuần chạy `model.model(x)` ở trạng thái nguyên bản chưa fuse. Chi phí cố định ngoài GPU forward là `preprocess ~1.51–1.61 ms` + `NMS ~1.48–1.58 ms` (~`3.1 ms` tổng cộng).
2. **Bối cảnh thời gian thực (25 FPS = 40 ms/khung, 30 FPS = 33.3 ms/khung)**: Ở chế độ single-stream (`batch=1`, FP32, đã giải mã khung hình trong RAM), ngay cả mô hình nặng nhất `FT-X` (`18.35 ms`, P95 `19.61 ms`, `54.49 FPS`) vẫn dư gần 45% ngân sách thời gian cho chuẩn 30 FPS trên NVIDIA L4. Tuy nhiên, trong hệ thống **nhiều camera đồng thời** (ví dụ 5–10 luồng camera tòa nhà), sự khác biệt giữa `FT-N` (`87.12 FPS`, `50.8 MB`), `FT-M` (`70.29 FPS`, `273.6 MB`) và `FT-X` (`54.49 FPS`, `660.6 MB`) sẽ quyết định số luồng tối đa và là lý do trực tiếp cho Phase 05 (FP16/INT8).
3. **Ổn định độ trễ**: Độ lệch chuẩn E2E rất thấp (`0.67–0.72 ms` cho `M/X`, `0.89–1.26 ms` cho `N`), P95 chỉ cao hơn Mean khoảng `1.2–2.6 ms`.

![So sánh FPS (Forward vs E2E) trên NVIDIA L4](../../research_data/phase04_final/figures/06_fps_l4.png)

![So sánh độ trễ E2E (Mean, Median, P95) trên NVIDIA L4](../../research_data/phase04_final/figures/07_e2e_latency_ms.png)

![So sánh Peak VRAM (Allocated vs Reserved) trên NVIDIA L4](../../research_data/phase04_final/figures/08_peak_vram.png)

---

## 13. Pareto frontier

Phân tích tối ưu đa mục tiêu từ `pareto_analysis.csv` xét 3 không gian mục tiêu:
- **Pareto A (2D):** Tối đa hóa `Combined mAP50-95`, tối thiểu hóa `E2E Mean Latency (ms)`.
- **Pareto B (2D):** Tối đa hóa `Macro 50/50 mAP50-95`, tối thiểu hóa `E2E Mean Latency (ms)`.
- **Pareto C (3D):** Tối đa hóa `Macro 50/50 mAP50-95`, tối thiểu hóa `E2E Mean Latency (ms)` và `Peak VRAM Allocated (MB)`.

| Mô hình | Combined mAP50-95 | Macro 50/50 mAP50-95 | E2E Mean (ms) | VRAM Alloc (MB) | Pareto A (Combined) | Bị trội bởi (A) | Pareto B (Macro) | Bị trội bởi (B) | Pareto C (3D) |
|---|---:|---:|---:|---:|:---:|---|:---:|---|:---:|
| **B-N** | 0.5659 | 0.5242 | 11.484 | 50.84 | Không | `FT-N` | Không | `FT-N` | Không |
| **FT-N** | 0.6280 | 0.5917 | **11.478** | **50.82** | **Có** | — | **Có** | — | **Có** |
| **B-M** | 0.7144 | 0.6253 | 13.678 | 275.23 | **Có** | — | **Có** | — | **Có** |
| **FT-M** | 0.7236 | 0.6507 | 14.226 | 273.63 | **Có** | — | **Có** | — | **Có** |
| **B-X** | **0.7585** | 0.6517 | 18.287 | 659.10 | **Có** | — | **Có** | — | **Có** |
| **FT-X** | 0.7373 | **0.6594** | 18.352 | 660.58 | Không | `B-X` | **Có** | — | **Có** |

**Kết luận Pareto:**
- **`B-N` bị trội tuyệt đối trên mọi không gian** bởi `FT-N` (`FT-N` cao hơn `+0.0621` Combined, `+0.0675` Macro, nhanh hơn nhẹ `11.478` vs `11.484 ms`, và tiêu thụ VRAM ít hơn `50.82` vs `50.84 MB`). Không có kịch bản nào nên dùng `B-N` thay cho `FT-N`.
- **`FT-M` là "điểm khuỷu tay" (knee point) cân bằng nhất**: Tăng độ trễ chỉ `+2.75 ms` so với `FT-N` (`11.48 → 14.23 ms`) nhưng thu được `+0.0956` Combined và `+0.0590` Macro, đạt `98.7%` Macro của `FT-X` trong khi nhanh hơn `29%` và tiết kiệm `58.6%` VRAM so với `FT-X`.
- **`FT-X` vs `B-X` phân tách rõ theo mục tiêu miền**: Nếu ưu tiên đánh giá cân bằng đa miền (`Macro 50/50`), `FT-X` dẫn đầu biên Pareto (`0.6594`); nếu bài toán chỉ quan tâm Combined thiên CHIRLA, `B-X` trội hơn `FT-X`.

![Biên Pareto Accuracy vs E2E Latency (Combined và Macro 50/50)](../../research_data/phase04_final/figures/10_11_accuracy_latency_pareto.png)

---

## 14. Phân tích lỗi và các trường hợp dự đoán

Để hiểu sâu bản chất hành vi của 6 mô hình tại ngưỡng vận hành cố định (`conf=0.25`, `iou_match=0.50`), toàn bộ `1.992` ảnh Test đã được chạy phân tích lỗi chi tiết (`error_diagnostics.json`).

### 14.1. Phân rã TP / FP / FN và độ khít khung (`IoU ≥ 0.75`) theo nguồn dữ liệu (`conf=0.25, iou=0.50`)

| Mô hình | Nguồn | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Tỷ lệ IoU ≥ 0.75 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B-N** | CHIRLA | 4.133 | 1.579 | 788 | 0.7236 | 0.8399 | 0.7774 | 0.8543 | 79.89% |
| **FT-N** | CHIRLA | 4.535 | 1.031 | 386 | 0.8148 | 0.9216 | 0.8649 | 0.8704 | 81.94% |
| **B-M** | CHIRLA | 4.714 | 1.086 | 207 | 0.8128 | 0.9579 | 0.8794 | 0.9159 | 90.16% |
| **FT-M** | CHIRLA | 4.597 | 767 | 324 | 0.8570 | 0.9342 | 0.8939 | 0.8959 | 87.82% |
| **B-X** | CHIRLA | 4.658 | **485** | 263 | **0.9057** | 0.9466 | **0.9257** | **0.9505** | **94.98%** |
| **FT-X** | CHIRLA | **4.709** | 877 | **212** | 0.8430 | **0.9569** | 0.8964 | 0.9006 | 87.64% |
| **B-N** | WiseNET | 1.079 | **224** | 281 | **0.8281** | 0.7934 | 0.8104 | 0.7454 | 52.83% |
| **FT-N** | WiseNET | 1.183 | 293 | 177 | 0.8015 | 0.8699 | 0.8343 | 0.7823 | **65.34%** |
| **B-M** | WiseNET | 1.160 | 273 | 200 | 0.8095 | 0.8529 | 0.8306 | 0.7433 | 51.64% |
| **FT-M** | WiseNET | 1.200 | 277 | 160 | 0.8125 | 0.8824 | 0.8460 | 0.7823 | 64.67% |
| **B-X** | WiseNET | 1.169 | 302 | 191 | 0.7947 | 0.8596 | 0.8259 | 0.7451 | 53.04% |
| **FT-X** | WiseNET | **1.217** | 284 | **143** | 0.8108 | **0.8949** | **0.8508** | **0.7856** | 65.16% |

### 14.2. Phân rã theo kích thước đối tượng (`Small` / `Medium` / `Large`, `@conf=0.25`)

| Mô hình | CHIRLA Small Recall (608 GT) | CHIRLA Med Recall (4.068 GT) | CHIRLA Large IoU (245 GT) | WiseNET Small Recall (474 GT) | WiseNET Med IoU (792 GT) | WiseNET Large IoU (94 GT) |
|---|---:|---:|---:|---:|---:|---:|
| **B-N** | 32.24% | 90.76% | 0.9446 | 56.12% | 0.7622 | 0.7588 |
| **FT-N** | **85.86%** | 92.92% | 0.9143 | **75.32%** | **0.8160** | **0.8188** |
| **B-M** | 83.22% | 97.42% | 0.9656 | 70.46% | 0.7637 | 0.7598 |
| **FT-M** | **88.49%** | 93.76% | 0.9505 | **77.43%** | **0.8273** | **0.7913** |
| **B-X** | 71.88% | 97.74% | **0.9884** | 73.00% | 0.7664 | 0.7601 |
| **FT-X** | **92.93%** | 95.85% | 0.9750 | **81.43%** | **0.8245** | **0.8186** |

**Điểm đáng chú ý:** Fine-tuning cải thiện vượt trội khả năng phát hiện **người ở xa/nhỏ (`Small`)** trên **cả hai nguồn**: `B-N → FT-N` tăng từ `32.24% → 85.86%` (+53.6 pp) trên CHIRLA và `56.12% → 75.32%` (+19.2 pp) trên WiseNET; `B-X → FT-X` tăng từ `71.88% → 92.93%` (+21.1 pp) trên CHIRLA và `73.00% → 81.43%` (+8.4 pp) trên WiseNET.

### 14.3. Minh họa định tính (7 lưới 7-panel: GT + 6 mô hình)

Mỗi hình ảnh dưới đây hiển thị cùng một khung hình Test với Ground Truth (panel đầu) và dự đoán trực tiếp của cả 6 mô hình (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`):

1. **CHIRLA — Người nhỏ/ở xa (`01_chirla_small_far.png`)**: Các mô hình FT bắt tốt hơn các người ở cuối hành lang mà `B-N` và đôi khi `B-X` bỏ sót.
   ![CHIRLA Small/Far](../../research_data/phase04_final/predictions/01_chirla_small_far.png)
2. **CHIRLA — Đông người/che khuất (`02_chirla_crowded.png`)**: So sánh khả năng tách khung và hạn chế trùng lặp trong cảnh nhiều người.
   ![CHIRLA Crowded](../../research_data/phase04_final/predictions/02_chirla_crowded.png)
3. **WiseNET — Người nhỏ/ở xa (`03_wisenet_small_far.png`)**: Các mô hình FT khít khung và bắt đủ đối tượng nhỏ vượt trội so với Pretrained.
   ![WiseNET Small/Far](../../research_data/phase04_final/predictions/03_wisenet_small_far.png)
4. **WiseNET — Đông người (`04_wisenet_crowded.png`)**: Các mô hình FT giảm bỏ sót và căn biên sát người thực tế hơn trên góc camera SmartCamera.
   ![WiseNET Crowded](../../research_data/phase04_final/predictions/04_wisenet_crowded.png)
5. **WiseNET — Cắt biên khung hình (`05_wisenet_edge_clipped.png`)**: Đối tượng bị cắt một phần ở mép ảnh — nơi mô hình FT thích nghi tốt với quy ước gán nhãn của WiseNET.
   ![WiseNET Edge Clipped](../../research_data/phase04_final/predictions/05_wisenet_edge_clipped.png)
6. **CHIRLA — Trường hợp Pretrained vượt Fine-tuned (`06_chirla_pretrained_better_than_ft.png`)**: Minh họa trực tiếp hiện tượng lệch biên/dư FP nhẹ của `FT-M/X` so với khung GT gốc kiểu YOLOv8x của CHIRLA.
   ![CHIRLA Pretrained Better Than FT](../../research_data/phase04_final/predictions/06_chirla_pretrained_better_than_ft.png)
7. **WiseNET — Trường hợp Fine-tuned vượt Pretrained (`07_wisenet_ft_better_than_pretrained.png`)**: Minh họa rõ lý do `WiseNET mAP50-95` nhảy vọt `+11.5 đến +12.0 pp` sau fine-tuning.
   ![WiseNET FT Better Than Pretrained](../../research_data/phase04_final/predictions/07_wisenet_ft_better_than_pretrained.png)

---

## 15. Phân tích khả năng suy giảm sau fine-tuning

Một câu hỏi nghiên cứu trung tâm của Phase 04 là: **Tại sao `FT-M` và `FT-X` giảm `mAP50-95` trên CHIRLA (`−0.0693` và `−0.0998`), kéo Combined của `FT-X` giảm `−0.0212` so với `B-X`?** Dữ liệu chẩn đoán Phase 04 cho phép tách bạch rạch ròi giữa **bằng chứng thực nghiệm đã chứng minh** và **giả thuyết cần kiểm chứng thêm**.

### 15.1. Bằng chứng thực nghiệm đã chứng minh từ `error_diagnostics.json`

1. **Suy giảm của `FT-X` trên CHIRLA không phải do mất khả năng phát hiện người, mà do mất độ khít ở ngưỡng IoU cao (`IoU ≥ 0.75`) và tăng FP**:
   - Trên CHIRLA (`@conf=0.25`), `FT-X` có Recall **cao hơn** `B-X` (`0.9569` vs `0.9466`, giảm FN từ `263 → 212`), và Recall lớp Small tăng mạnh (`71.88% → 92.93%`).
   - Tuy nhiên, tỷ lệ khung khớp đạt `IoU ≥ 0.75` của `FT-X` trên CHIRLA giảm mạnh từ **`94.98% → 87.64%` (`−7.34 pp`)**, `mean_matched_iou` giảm từ **`0.9505 → 0.9006`**, đồng thời số FP tăng từ `485 → 877` (Precision giảm `0.9057 → 0.8430`). Do `mAP50-95` lấy trung bình từ `IoU=0.50` đến `0.95`, việc mất khung ở dải `IoU 0.75–0.95` làm tụt `mAP50-95` nặng hơn nhiều so với `mAP50` (`−0.0998` vs `−0.0321`).
2. **Suy giảm độ khít tập trung cực mạnh ở `chirla/camera_4`, trong khi các camera khác ổn định hoặc tốt lên**:

| Camera | `B-X` Mean IoU | `FT-X` Mean IoU | `B-X` IoU≥0.75 | `FT-X` IoU≥0.75 | `B-X` F1 | `FT-X` F1 | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| `chirla/camera_1` | 0.9395 | 0.9058 | 90.99% | 89.18% | 0.9090 | 0.8434 | Tăng FP (`111 → 366`), Recall tăng (`0.897 → 0.914`) |
| `chirla/camera_2` | 0.9442 | **0.9476** | 99.88% | 99.88% | 0.9977 | **0.9988** | Không suy giảm |
| `chirla/camera_3` | 0.9543 | 0.9058 | 94.53% | 86.37% | 0.9166 | 0.8870 | Giảm IoU≥0.75 `−8.2 pp`, Recall tăng (`0.949 → 0.964`) |
| **`chirla/camera_4`** | **0.9819** | **0.7414** | **99.48%** | **58.95%** | 0.8938 | **0.9168** | **Tụt −40.5 pp IoU≥0.75** dù F1@0.5 tăng! |
| `chirla/camera_5` | 0.9488 | 0.9305 | 96.39% | **98.82%** | 0.8783 | **0.9884** | Cải thiện mạnh Precision (`0.814 → 1.000`) |
| `wisenet/SmartCamera_1..5` | 0.712–0.771 | **0.730–0.828** | 37.7–64.4% | **42.7–78.9%** | 0.713–0.906 | **Cải thiện IoU ở 5/5 camera** | `IoU≥0.75` tăng ở **toàn bộ 5 camera WiseNET** |

3. **Ngược chiều hoàn toàn trên WiseNET**: Trên cả 5 `SmartCamera_1..5`, `FT-X` tăng `IoU ≥ 0.75` tổng thể từ **`53.04% → 65.16%` (`+12.12 pp`)**, `mean_matched_iou` từ `0.7451 → 0.7856`. Điều này khẳng định fine-tuning đã kéo biên khung hồi quy của `FT-M/X` từ quy ước "chặt kiểu COCO/YOLOv8x" sang quy ước trung dung giữa CHIRLA và WiseNET.

### 15.2. Cơ chế và giả thuyết khoa học giải thích

- **Bằng chứng cấu trúc dataset (đã biết từ Phase 01):** GT gốc của CHIRLA được khởi tạo bởi chính `YOLOv8x` pretrained. Do đó, `B-X` trên CHIRLA (`mean_matched_iou = 0.9505`, riêng `camera_4` đạt `0.9819` với `99.48%` box có `IoU ≥ 0.75`!) thực chất đang hưởng lợi thế **self-consistency bias** (tự khớp với quy ước khung của chính mình). Khi `FT-X` học thêm nhãn thủ công của WiseNET (nơi `B-X` chỉ đạt `mean_matched_iou = 0.7451`), trọng số hồi quy DFL/box phải dung hòa giữa hai phong cách gán nhãn khác nhau → biên khung trên `camera_4` nới/dịch nhẹ khiến hàng loạt box vẫn đúng người (`F1@0.5` của `camera_4` tăng `0.8938 → 0.9168`!) nhưng trượt xuống dưới ngưỡng `IoU = 0.75–0.95`.
- **Giả thuyết bổ sung (chưa kiểm chứng bằng ablation riêng):** (i) Lịch học fine-tuning 2 giai đoạn với `box` loss weight mặc định có thể chưa tối ưu khi trộn hai nguồn có độ chặt nhãn khác nhau; (ii) Tỷ lệ ảnh train `80.6%` CHIRLA / `19.4%` WiseNET nhưng tập mẫu `camera_4` trong train có phân bố góc gần khác biệt; (iii) Sự tăng nhẹ FP trên `camera_1` và `camera_3` có thể bao gồm cả người thật chưa được gán nhãn đầy đủ trong tập positive-only (cần kiểm định thủ công vì `visual_review_status = SKIPPED_BY_USER`).

---

## 16. Các hạn chế của nghiên cứu

Báo cáo ghi nhận trung thực 6 hạn chế chính cần lưu ý khi diễn giải kết quả:

1. **Positive-only (`0` ảnh negative):** Dataset V2 không chứa khung hình trống không có người; do đó tỷ lệ báo động giả trên nền trống (empty-scene false alarm rate) chưa được đo trực tiếp.
2. **Số lượng group holdout hạn chế (2 group Test / nguồn):** Dù đã tách ở mức group để chống rò rỉ khung hình liên tiếp, các group Test vẫn đến từ cùng tòa nhà và cùng hệ thống camera (5 camera CHIRLA, 5 SmartCamera WiseNET), chưa đo được độ tổng quát ngoài tòa nhà (out-of-domain external test).
3. **Thiên lệch khởi tạo nhãn CHIRLA (`YOLOv8x-init bias`):** Như đã phân tích ở Mục 15, điểm tuyệt đối của `B-X` trên CHIRLA (`0.9003`) được nâng cao một phần nhờ tự tương thích với quy trình tạo nhãn gốc, khiến Combined mAP50-95 có xu hướng ưu ái `B-X`.
4. **Trạng thái kiểm duyệt trực quan `SKIPPED_BY_USER`:** Bước rà soát trực quan thủ công trên Dataset V2 đã được người dùng bỏ qua để chạy build một lần, nên một phần nhiễu nhãn ẩn (nếu có) chưa được loại trừ thủ công.
5. **Phạm vi benchmark tốc độ không gồm giải mã video/JPEG từ đĩa:** `E2E FPS` phản ánh chính xác tốc độ pipeline suy luận (letterbox + H2D + forward + NMS) nhưng trong triển khai thực tế cần cộng thêm chi phí giải mã RTSP/H.264/JPEG của hệ thống.
6. **Chỉ đo ở `batch=1`, FP32 trên một loại GPU (`NVIDIA L4`):** Hiệu năng đa luồng (`batch > 1`) và tăng tốc TensorRT FP16/INT8 nằm ngoài phạm vi Phase 04 và sẽ được giải quyết ở Phase 05.

---

## 17. Mô hình phù hợp cho từng mục tiêu ứng dụng

| Mục tiêu ứng dụng | Mô hình khuyến nghị | Cơ sở định lượng (NVIDIA L4, FP32) |
|---|---|---|
| **Triển khai thời gian thực đa luồng / biên nhẹ (Edge / High-FPS)** | **`FT-N`** | Nhanh nhất (`87.12 FPS`, `11.48 ms`), VRAM cực nhỏ (`50.82 MB`), dung lượng `6.19 MB`; trội tuyệt đối `B-N` (`+0.0621` Combined, `+0.1151` WiseNET). |
| **Cân bằng tốt nhất Accuracy – Speed – VRAM (Production khuyến nghị)** | **`FT-M`** | Đạt `0.6507` Macro (`98.7%` của `FT-X`), **WiseNET cao nhất (`0.5189`)**, `70.29 FPS` (`14.23 ms`), `273.63 MB` VRAM, nằm trên cả 3 biên Pareto. |
| **Độ chính xác đa miền cân bằng & Recall tối đa** | **`FT-X`** | **Macro 50/50 cao nhất (`0.6594`)**, **Recall cao nhất (`0.9156` Combined, `0.9309` CHIRLA, `0.8684` WiseNET)**, `54.49 FPS` trên L4. |
| **Kịch bản thuần CHIRLA / ưu tiên Combined nặng CHIRLA (không fine-tune)** | **`B-X`** | Combined mAP50-95 cao nhất (`0.7585`), CHIRLA mAP50-95 `0.9003`, Precision cao nhất (`0.9430`), nhưng yếu trên WiseNET (`0.4032`). |

---

## 18. Khuyến nghị lựa chọn checkpoint cho Phase 05 (FP16 / INT8 Quantization)

Dựa trên toàn bộ kết quả thực đo FP32 trên NVIDIA L4, đề xuất cấu hình ứng viên cho **Phase 05 — Lượng tử hóa FP16 & INT8 (TensorRT / ONNX / PTQ)** như sau:

1. **Ứng viên chính số 1 (Primary Quantization Target): `FT-X`** (`/runs/models/yolov8x/best.pt`, SHA-256 `c4c772901229`)
   - **Lý do:** Đạt `Macro 50/50 mAP50-95` cao nhất (`0.6594`), Recall cao nhất trên mọi miền (`0.9156`), WiseNET mạnh (`0.5183`), đồng thời có **dư địa nén lớn nhất** (`68.15M` tham số, `130.37 MB`, `18.35 ms`, `660.58 MB` VRAM). Lượng tử hóa FP16/INT8 trên `FT-X` có tiềm năng đưa mô hình chính xác nhất về gần tốc độ của `FT-M/FT-N` trong khi giảm mạnh VRAM.
2. **Ứng viên cân bằng Pareto (Secondary Target): `FT-M`** (`/runs/models/yolov8m/best.pt`, SHA-256 `ac93a4e084f2`)
   - **Lý do:** Đạt WiseNET cao nhất (`0.5189`), Macro `0.6507` sát `FT-X`, nằm trên biên Pareto ở mọi trục. So sánh `FT-X (INT8)` với `FT-M (FP16/FP32)` sẽ trả lời câu hỏi thực tế quan trọng: *mô hình lớn lượng tử hóa hay mô hình trung bình độ chính xác cao có lợi hơn trên L4?*
3. **Ứng viên đối chứng nhẹ & đối chứng pretrained (Optional Comparators):**
   - **`FT-N`** (`c9748d11f106`): Kiểm chứng mức suy hao độ chính xác khi lượng tử hóa INT8 trên mô hình siêu nhỏ (`3.14M` tham số — thường nhạy cảm với PTQ hơn mạng lớn).
   - **`B-X`** (`3df4ada6b4da`): Tùy chọn đối chứng nếu muốn đo riêng độ nhạy lượng tử hóa trên tiêu chí Combined thiên CHIRLA (`0.7585`).
4. **Lưu ý kỹ thuật cho Phase 05:**
   - Sử dụng **tập Validation (`2.729` ảnh)** hoặc tập con đại diện cân bằng CHIRLA/WiseNET từ **Train/Val** làm dữ liệu hiệu chuẩn INT8 (calibration set) — **tuyệt đối không dùng tập Test (`1.992` ảnh) để calibrate**.
   - Lưu ý cảnh báo deprecation của `Ultralytics 8.4.220` về tham số `half` → kiểm tra API `quantize` / TensorRT export chuẩn của phiên bản này khi xây dựng Phase 05.

---

## 19. Kết luận

Phase 04 đã hoàn tất đánh giá 6 mô hình YOLOv8 (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`) một cách **công bằng, khép kín và có thể tái lập** trên cùng phần cứng **NVIDIA L4** và cùng **Dataset CHIRLA + WiseNET V2**. Kết quả khẳng định hai kết luận khoa học cốt lõi:

1. **Fine-tuning là bắt buộc để vượt rào cản lệch miền trên WiseNET** (`+28.55%` đến `+30.13%` tương đối trên cả 3 họ kích thước) và cải thiện nhất quán độ chính xác cân bằng đa miền **Macro 50/50** (`FT-N: +12.88%`, `FT-M: +4.07%`, `FT-X: +1.17%`) mà không làm tăng chi phí suy luận hay VRAM.
2. **Hiện tượng giảm `mAP50-95` trên CHIRLA ở `FT-M/FT-X` bắt nguồn từ dịch chuyển độ khít biên ở ngưỡng `IoU ≥ 0.75`** (tập trung ở `chirla/camera_4`, tương tác với nhãn gốc CHIRLA khởi tạo từ `YOLOv8x`), trong khi khả năng phát hiện người nhỏ và tổng Recall thực tế đều cải thiện.

Toàn bộ dữ liệu chuẩn FP32 (bảng số liệu, biểu đồ, lưới dự đoán và thông số checkpoint) đã sẵn sàng làm nền tảng trực tiếp cho **Phase 05 — FP16/INT8 Quantization**.

---

## 20. Tài liệu tham khảo và thông tin tái lập thực nghiệm

### 20.1. Tài liệu và mã nguồn dự án
- Quy ước & thiết kế hệ thống: `PROJECT_SPEC.md`, `AGENTS.md`, `README.md`
- Báo cáo Dataset V2: `docs/reports/CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md`
- Báo cáo Baseline V1 (Colab T4, tham khảo lịch sử): `docs/reports/YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md`
- Báo cáo Fine-tuning Phase 03: `research_data/finetune_modal/reports/FINETUNE_REPORT.md`
- Mã nguồn lõi Phase 04: `src/chirla_wisenet/phase04.py`, `scripts/modal_phase04.py`, `scripts/generate_phase04_notebook.py`, `notebooks/04_Final_Evaluation.ipynb`, `tests/test_phase04.py`

### 20.2. Lệnh tái lập thực nghiệm
```powershell
# 1. Chạy bộ kiểm thử đơn vị (58 passed)
F:\train_yolo\.venv\Scripts\python.exe -m pytest -q

# 2. Tái tạo Notebook 04 xác định (deterministic)
F:\train_yolo\.venv\Scripts\python.exe F:\train_yolo\scripts\generate_phase04_notebook.py

# 3. Thực thi toàn bộ Phase 04 độc lập trên Modal Cloud (NVIDIA L4)
F:\train_yolo\.venv\Scripts\modal.exe run --detach F:\train_yolo\scripts\modal_phase04.py --cloud

# 4. Tải toàn bộ kết quả Phase 04 từ Modal Volume về Windows
F:\train_yolo\.venv\Scripts\modal.exe volume get --force chirla-wisenet-v2-runs phase04_final F:\train_yolo\research_data
```

### 20.3. Vị trí Artifacts đã lưu trữ trên Windows
- Thư mục gốc kết quả Phase 04: `F:\train_yolo\research_data\phase04_final\`
- Bảng số liệu chuẩn: `six_model_comparison.csv`, `before_after_comparison.csv`, `domain_comparison.csv`, `speed_benchmark.csv`, `pareto_analysis.csv`, `model_specs.csv`
- Metadata & Manifest: `environment.json`, `evaluation_config.json`, `dataset_info.json`, `run_manifest.json`
- Chẩn đoán chi tiết từng mô hình: `evaluations/{B-N,FT-N,B-M,FT-M,B-X,FT-X}/error_diagnostics.json`
- Đồ thị chất lượng xuất bản (10 PNG + 10 SVG): `figures/`
- Lưới ảnh dự đoán định tính (7 PNG): `predictions/`
