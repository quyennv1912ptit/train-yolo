# BÁO CÁO NGHIÊN CỨU KỸ THUẬT: ĐÁNH GIÁ BASELINE COCO PRETRAINED — YOLOv8n / YOLOv8m / YOLOv8x TRÊN DATASET CHIRLA + WISENET V2

<!-- ---

## THÔNG TIN TÀI LIỆU & TÁI LẬP THỰC NGHIỆM

| Trường thông tin | Giá trị xác minh thực tế từ `research_data/baseline_v1/` |
|---|---|
| **Trạng thái thực nghiệm** | **`PASS`** (hoàn tất 18/18 phép đánh giá `3 models × 6 subsets` và 3/3 benchmark tốc độ) |
| **Giai đoạn nghiên cứu** | Phase 02 — COCO Pretrained Zero-Shot Baseline (RQ1); **không** train, **không** fine-tune, **không** lượng tử hóa |
| **Bộ dữ liệu sử dụng** | `CHIRLA_WiseNET_Person_Detection` V2 (khóa bằng `dataset_lock.json`, `schema = 2`) |
| **Dataset Hash (`dataset_hash`)** | `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704` |
| **Candidate ID / Run Key** | `446b02c732ab97b81f8dfe9180124b7c39aa3504c75e1a9faa24d211a28dabad` / `951fc13ade678589828ed5c06387b42b155430f20d9abdfec289ba901371f163` |
| **Trạng thái Visual Review của Dataset** | `SKIPPED_BY_USER` (`NOT_VERIFIED`); Structural QA: `PASS` |
| **Notebook thực thi & `code_id`** | `notebooks/02_COCO_Baseline_Colab.ipynb` (`code_id = 51dbe639c2c9eb2cd30d9180414dc30aed6f8ce0cfe5a794ecba1e1fcb82a5ea`) |
| **Môi trường phần cứng** | Google Colab — **1× NVIDIA Tesla T4** (Total VRAM: **14,56 GB**, Free VRAM: **14,46 GB**, CUDA `13.0`) |
| **Môi trường phần mềm** | Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.220`, OpenCV `4.14.0`, NumPy `2.4.6`, Matplotlib `3.10.0`, `Linux-6.6.159+-x86_64-with-glibc2.39` |
| **Nguồn artifact gốc** | [`research_data/baseline_v1/`](../../research_data/baseline_v1/) (`baseline_results.csv`, `model_specs.csv`, `speed_benchmark.csv`, `figures/`, `predictions/`, `results/`) |

---

## TÓM TẮT NGHIÊN CỨU

Báo cáo này phân tích định lượng kết quả thực nghiệm **baseline zero-shot** của ba mô hình tiền huấn luyện COCO chính thức (**YOLOv8n**, **YOLOv8m**, **YOLOv8x**) cho bài toán phát hiện người một lớp (`0: person`) trên bộ dữ liệu giám sát đa camera trong nhà **CHIRLA + WiseNET V2** (`2.729` ảnh validation / `6.851` GT boxes và `1.992` ảnh test / `6.281` GT boxes; 100% ảnh dương). Toàn bộ thực nghiệm chạy tuần tự trên cùng một GPU NVIDIA Tesla T4 ở độ phân giải `imgsz = 640`, độ chính xác `FP32`, lọc chặt lớp `classes = [0]` với `single_cls = False`, `conf = 0.001`, `iou = 0.7`, không TTA.

Kết quả chính trên tập **Test Combined** (`1.992` ảnh) cho thấy độ chính xác tăng đơn điệu theo quy mô mô hình: **YOLOv8n** đạt `mAP50 = 0,8781`, `mAP50-95 = 0,5659` (`90,87 FPS` E2E, `56,81 MB` VRAM); **YOLOv8m** đạt `mAP50 = 0,9395`, `mAP50-95 = 0,7144` (`47,77 FPS` E2E, `269,37 MB` VRAM); và **YOLOv8x** đạt `mAP50 = 0,9527`, `mAP50-95 = 0,7585` (`18,50 FPS` E2E, `642,12 MB` VRAM).

Tuy nhiên, phân tích tách nguồn phát hiện một **khoảng cách hiệu năng đặc biệt lớn giữa CHIRLA và WiseNET**: trên **CHIRLA Test**, `mAP50-95` tăng mạnh từ `0,6524` (`n`) → `0,8518` (`m`) → **`0,9002`** (`x`, kèm `Precision = 0,9703`); trái lại trên **WiseNET Test**, cả ba mô hình đều bị chặn quanh ngưỡng **`0,40`** (`0,3959` → `0,3985` → `0,4031`), tức tăng gấp **21,61 lần** số tham số (`n → x`) chỉ mang lại **`+0,0071`** `mAP50-95` trên WiseNET dù `mAP50` đạt `0,8456–0,8655`. Hiện tượng này cung cấp bằng chứng thực nghiệm rõ nét về hai cơ chế: (1) rủi ro **thiên lệch vòng tròn (circular bias)** khi nhãn gốc CHIRLA được khởi tạo bằng chính YOLOv8x, và (2) **lệch miền định vị (localization domain shift)** trên WiseNET (nhiều đối tượng nhỏ `<1%` diện tích, góc camera trên cao, độ phân giải VGA `640×480` ở `set_11` và độ chặt khung nhãn thủ công PD-MAN khác COCO). Đây là cơ sở khoa học trực tiếp khẳng định sự cần thiết của giai đoạn **fine-tuning (Notebook 03)** trên dữ liệu kết hợp.

--- -->

## 1. THIẾT LẬP THỰC NGHIỆM VÀ KIỂM CHỨNG GIAO THỨC

### 1.1. Ba mô hình COCO Pretrained và thông số đo thực tế

Tất cả trọng số được tải từ nguồn phát hành chính thức của Ultralytics, lưu băm SHA-256 trong [`model_specs.csv`](../../research_data/baseline_v1/model_specs.csv) và chạy ở `FP32`, `imgsz = 640` trên cùng GPU `Tesla T4`:

| Mô hình | Checkpoint | SHA-256 (12 ký tự đầu) | Parameters | Tỷ lệ Params (vs `n`) | Weights (MB) | GFLOPs | Precision |
|---|---|---|---:|---:|---:|---|---|
| **YOLOv8n** | `yolov8n.pt` | `f59b3d833e2f` | 3.157.200 | 1,00× | 6,25 | N/A* | FP32 |
| **YOLOv8m** | `yolov8m.pt` | `5d4a90cdc7a2` | 25.902.640 | 8,20× | 49,72 | N/A* | FP32 |
| **YOLOv8x** | `yolov8x.pt` | `3df4ada6b4da` | 68.229.648 | 21,61× | 130,55 | N/A* | FP32 |

*\*Ghi chú kỹ thuật*: `GFLOPs` ghi nhận là `N/A` trong `model_specs.csv` vì môi trường Colab mặc định chưa cài gói `thop` nên `model.info()` không trả về giá trị FLOPs; báo cáo giữ nguyên `N/A` và không tự điền giá trị công bố chung.

### 1.2. Giao thức đánh giá và kiểm chứng lọc lớp `0: person`

Theo mã nguồn [`02_COCO_Baseline_Colab.ipynb`](../../notebooks/02_COCO_Baseline_Colab.ipynb) và [`src/chirla_wisenet/baseline.py`](../../src/chirla_wisenet/baseline.py), mọi phép đánh giá đều khóa cứng:
- `imgsz = 640`, `device = 0`, `seed = 42`, `conf = 0.001`, `iou = 0.7`, `classes = [0]`, `single_cls = False`, `augment = False` (no TTA), `half = False` (FP32).
- Batch size validation tự động theo VRAM T4 (`batch = 32` cho `n`, `16` cho `m`, `8` cho `x`) — không xảy ra OOM trong toàn bộ 18 lần chạy.
- **Kết quả sanity check lọc lớp `0: person`** trên 8 ảnh mẫu test (4 CHIRLA + 4 WiseNET) tại `conf = 0.25`:

| Mô hình | Tên lớp 0 | Dự đoán ngoài lớp `person` (không lọc) | Dự đoán ngoài lớp `person` (khi `classes=[0]`) | Dự đoán `person` giữ lại | Kết luận kiểm tra |
|---|---|---:|---:|---:|---|
| `yolov8n.pt` | `person` | 60 boxes | **0** | 34 boxes | **PASS** — không ép 79 lớp khác thành `person` |
| `yolov8m.pt` | `person` | 149 boxes | **0** | 29 boxes | **PASS** — không ép 79 lớp khác thành `person` |
| `yolov8x.pt` | `person` | 167 boxes | **0** | 29 boxes | **PASS** — không ép 79 lớp khác thành `person` |

Sanity check chứng minh nếu bật nhầm `single_cls=True` trên mô hình COCO 80 lớp, hàng trăm vật thể văn phòng (ghế, bàn, màn hình, ba lô — 60 đến 167 box chỉ trên 8 ảnh) sẽ bị gán nhầm thành `person`, làm sụp đổ hoàn toàn độ chính xác của benchmark.

---

## 2. KẾT QUẢ ĐÁNH GIÁ ĐỘ CHÍNH XÁC TRÊN VALIDATION VÀ TEST

### 2.1. Kết quả trên tập Validation (`2.729` ảnh, `6.851` GT boxes)

| Model | Subset | Images | GT Boxes | Precision | Recall | F1 | mAP50 | mAP50-95 | Pre / Inf / Post (ms/ảnh) | Val Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **YOLOv8n** | `val/combined` | 2.729 | 6.851 | **0,9526** | 0,7833 | 0,8597 | 0,8760 | 0,6290 | 1,40 / 2,77 / 3,56 | 830,31 |
| **YOLOv8n** | `val/chirla` | 2.189 | 5.568 | 0,9551 | 0,8132 | 0,8785 | 0,8931 | 0,7007 | 1,00 / 2,66 / 2,50 | 739,78 |
| **YOLOv8n** | `val/wisenet` | 540 | 1.283 | 0,9256 | 0,6880 | 0,7893 | 0,8251 | 0,3762 | 0,89 / 2,76 / 2,07 | 854,13 |
| **YOLOv8n** | `val/macro_50_50` *(bổ sung)* | 2.729 | 6.851 | 0,9403 | 0,7506 | 0,8339 | 0,8591 | 0,5384 | — | — |
| **YOLOv8m** | `val/combined` | 2.729 | 6.851 | 0,9277 | **0,8913** | 0,9091 | 0,9547 | 0,7427 | 0,68 / 13,85 / 1,23 | 982,91 |
| **YOLOv8m** | `val/chirla` | 2.189 | 5.568 | 0,9507 | 0,8843 | 0,9163 | 0,9576 | 0,8342 | 0,69 / 14,18 / 1,22 | 971,86 |
| **YOLOv8m** | `val/wisenet` | 540 | 1.283 | 0,9128 | **0,9127** | **0,9127** | **0,9462** | 0,4134 | 0,71 / 15,00 / 1,33 | 1.183,20 |
| **YOLOv8m** | `val/macro_50_50` *(bổ sung)* | 2.729 | 6.851 | 0,9317 | **0,8985** | **0,9145** | **0,9519** | 0,6238 | — | — |
| **YOLOv8x** | `val/combined` | 2.729 | 6.851 | 0,9382 | 0,8856 | **0,9111** | **0,9568** | **0,7771** | 0,75 / 53,27 / 1,14 | 1.098,89 |
| **YOLOv8x** | `val/chirla` | 2.189 | 5.568 | 0,9378 | 0,8885 | 0,9125 | **0,9600** | **0,8755** | 0,75 / 53,33 / 1,15 | 1.363,73 |
| **YOLOv8x** | `val/wisenet` | 540 | 1.283 | 0,9393 | 0,8807 | 0,9091 | 0,9410 | **0,4238** | 0,72 / 52,49 / 1,14 | 1.587,72 |
| **YOLOv8x** | `val/macro_50_50` *(bổ sung)* | 2.729 | 6.851 | 0,9386 | 0,8846 | 0,9108 | 0,9505 | **0,6496** | — | — |

### 2.2. Kết quả chính thức trên tập Test (`1.992` ảnh, `6.281` GT boxes)

| Model | Subset | Images | GT Boxes | Precision | Recall | F1 | mAP50 | mAP50-95 | Pre / Inf / Post (ms/ảnh) | Val Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **YOLOv8n** | `test/combined` | 1.992 | 6.281 | 0,9059 | 0,7548 | 0,8235 | 0,8781 | 0,5659 | 0,98 / 2,67 / 2,13 | 854,13 |
| **YOLOv8n** | `test/chirla` | 1.503 | 4.921 | 0,9198 | 0,7517 | 0,8273 | 0,8932 | 0,6524 | 1,08 / 2,68 / 2,58 | 763,61 |
| **YOLOv8n** | `test/wisenet` | 489 | 1.360 | 0,8514 | 0,7794 | 0,8138 | 0,8456 | 0,3959 | 0,99 / 2,80 / 2,25 | 877,97 |
| **YOLOv8n** | `test/macro_50_50` *(bổ sung)* | 1.992 | 6.281 | 0,8856 | 0,7655 | 0,8205 | 0,8694 | 0,5242 | — | — |
| **YOLOv8m** | `test/combined` | 1.992 | 6.281 | 0,9049 | **0,8939** | 0,8994 | 0,9395 | 0,7144 | 0,70 / 14,83 / 1,33 | 1.183,20 |
| **YOLOv8m** | `test/chirla` | 1.503 | 4.921 | 0,9189 | **0,9117** | 0,9153 | 0,9639 | 0,8518 | 0,69 / 14,64 / 1,31 | 1.171,38 |
| **YOLOv8m** | `test/wisenet` | 489 | 1.360 | **0,8603** | 0,8243 | 0,8419 | 0,8635 | 0,3985 | 0,80 / 15,08 / 1,42 | 1.380,18 |
| **YOLOv8m** | `test/macro_50_50` *(bổ sung)* | 1.992 | 6.281 | 0,8896 | **0,8680** | 0,8786 | 0,9137 | 0,6251 | — | — |
| **YOLOv8x** | `test/combined` | 1.992 | 6.281 | **0,9431** | 0,8874 | **0,9144** | **0,9527** | **0,7585** | 0,78 / 53,21 / 1,14 | 1.886,44 |
| **YOLOv8x** | `test/chirla` | 1.503 | 4.921 | **0,9703** | 0,9028 | **0,9353** | **0,9757** | **0,9002** | 0,76 / 53,46 / 1,15 | 2.146,41 |
| **YOLOv8x** | `test/wisenet` | 489 | 1.360 | 0,8530 | **0,8324** | **0,8425** | **0,8655** | **0,4031** | 0,73 / 52,51 / 1,12 | 2.367,77 |
| **YOLOv8x** | `test/macro_50_50` *(bổ sung)* | 1.992 | 6.281 | **0,9116** | 0,8676 | **0,8889** | **0,9206** | **0,6517** | — | — |

![Hình 1. mAP50-95 theo Model](../../research_data/baseline_v1/figures/01_map50_95_by_model.png)

![Hình 2. mAP50 theo Model](../../research_data/baseline_v1/figures/02_map50_by_model.png)

![Hình 3. Precision và Recall trên Test Combined](../../research_data/baseline_v1/figures/03_precision_recall.png)

### 2.3. Nhận xét trọng tâm về mAP50, mAP50-95, Precision và Recall

1. **Bước nhảy lớn nhất xảy ra từ `YOLOv8n` → `YOLOv8m`**: Trên `test/combined`, `YOLOv8m` vượt `YOLOv8n` tới **`+0,1485` `mAP50-95`** (+26,23% tương đối), **`+0,0615` `mAP50`** và đặc biệt **`+0,1391` `Recall`** (`0,7548` → `0,8939`). Điều này cho thấy `YOLOv8n` bỏ sót đáng kể người trong khung hình (nhất là người ở xa hoặc đông người — Recall chỉ `0,7517` trên CHIRLA và `0,7794` trên WiseNET).
2. **Lợi ích biên giảm mạnh từ `YOLOv8m` → `YOLOv8x`**: Dù tăng 2,63× tham số và 2,58× độ trễ, `YOLOv8x` chỉ tăng thêm **`+0,0441` `mAP50-95`** (`0,7144` → `0,7585`) và **`+0,0131` `mAP50`** (`0,9395` → `0,9527`) trên `test/combined`. Đáng chú ý, **Recall của `YOLOv8x` (`0,8874`) thấp hơn nhẹ so với `YOLOv8m` (`0,8939`)** trên cả `val/combined` và `test/combined`, trong khi **Precision tăng mạnh** (`0,9049` → `0,9431`). Như vậy, lợi thế của `YOLOv8x` đến chủ yếu từ độ chính xác định vị hộp (IoU cao) và giảm dự đoán thừa, chứ không phải tăng độ phủ phát hiện (Recall).
3. **Tính nhất quán giữa Validation và Test**: Cả ba mô hình đều có `mAP50-95` trên `test/combined` thấp hơn `val/combined` một cách có hệ thống (`n`: −0,0630; `m`: −0,0283; `x`: −0,0187), phù hợp với đặc trưng đã ghi nhận ở Báo cáo Dataset V2 rằng tập test có mật độ người dày hơn (`3,15` box/ảnh so với `2,51` ở val) và tỷ trọng WiseNET cao hơn (`24,55%` ảnh so với `19,79%` ở val).

---

## 3. PHÂN TÍCH SÂU SỰ KHÁC BIỆT GIỮA CHIRLA VÀ WISENET

| Mô hình | CHIRLA Test `mAP50` | WiseNET Test `mAP50` | Chênh lệch `mAP50` | CHIRLA Test `mAP50-95` | WiseNET Test `mAP50-95` | Chênh lệch `mAP50-95` | `mAP50 − mAP50-95` trên WiseNET |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLOv8n** | 0,8932 | 0,8456 | +0,0476 | 0,6524 | 0,3959 | **+0,2565** | **0,4497** |
| **YOLOv8m** | 0,9639 | 0,8635 | +0,1004 | 0,8518 | 0,3985 | **+0,4533** | **0,4650** |
| **YOLOv8x** | 0,9757 | 0,8655 | +0,1102 | **0,9002** | **0,4031** | **+0,4972** | **0,4625** |

![Hình 4. So sánh mAP50-95: CHIRLA vs WiseNET vs Combined (Test)](../../research_data/baseline_v1/figures/04_chirla_vs_wisenet_map.png)

Đây là **phát hiện khoa học quan trọng nhất** của giai đoạn baseline:

1. **Nghịch lý WiseNET — phát hiện được ở IoU 0,50 nhưng sụp đổ ở IoU cao (`0,50:0,95`)**:
   - Trên WiseNET Test, cả ba mô hình đạt `mAP50` khá tốt (`0,8456` – `0,8655`; trên WiseNET Val thậm chí đạt `0,9462` với `YOLOv8m`). Điều này chứng minh mô hình COCO pretrained **nhận diện được sự hiện diện của người**.
   - Tuy nhiên, `mAP50-95` rơi sâu xuống **`0,3959` – `0,4031`** (khoảng cách `mAP50 − mAP50-95` lên tới **0,45–0,47 điểm**, gấp gần 6 lần khoảng cách tương ứng trên CHIRLA của `YOLOv8x` là `0,0754`!).
   - **Nguyên nhân kỹ thuật**:
     - *Tỷ trọng đối tượng nhỏ cao*: WiseNET Test có **34,85% box Small (<1% diện tích)** (so với 12,36% ở CHIRLA Test) và có tập `set_11` ở độ phân giải VGA `640×480`. Với hộp nhỏ, sai lệch biên chỉ 2–4 pixel đã làm IoU tụt xuống dưới 0,75.
     - *Khác biệt quy ước vẽ khung (Annotation Tightness Shift)*: Nhãn thủ công PD-MAN của WiseNET có biên hộp bao khác với phong cách hộp chặt của COCO, kết hợp góc nhìn camera gắn trần góc nghiêng lớn.
     - *Bão hòa hoàn toàn theo dung lượng mô hình*: Tăng từ `YOLOv8n` (3,16M) lên `YOLOv8x` (68,23M — gấp 21,6×) chỉ cải thiện `mAP50-95` trên WiseNET Test đúng **`+0,0071`** (`0,3959 → 0,4031`). Điều này khẳng định **chỉ tăng kích thước mô hình pretrained không giải quyết được độ lệch miền của WiseNET — bắt buộc phải fine-tune**.

2. **Bằng chứng thực nghiệm về thiên lệch khởi tạo YOLOv8x trên CHIRLA**:
   - Trên CHIRLA Test, `YOLOv8x` zero-shot đạt tới **`mAP50 = 0,9757`**, **`mAP50-95 = 0,9002`** và **`Precision = 0,9703`** — mức điểm cao bất thường đối với đánh giá zero-shot ngoài miền (out-of-domain).
   - Kết quả này khớp trực tiếp với cảnh báo phương pháp luận trong `PROJECT_SPEC.md` và Báo cáo Dataset V2: bộ dữ liệu CHIRLA gốc sử dụng **chính YOLOv8x** để tạo bounding box ban đầu trước khi hiệu chỉnh thủ công. Do đó, các mô hình họ YOLOv8 (đặc biệt `YOLOv8x`) có lợi thế tự nhiên rất lớn về độ khớp biên hộp (IoU 0,75–0,95) trên CHIRLA.
   - **Hệ quả bắt buộc cho đánh giá thực nghiệm**: Vì CHIRLA chiếm `75,45%` số ảnh tập test (`1.503 / 1.992`), chỉ số `Combined Micro mAP50-95` (`0,7585` cho `x`) bị chi phối nặng bởi CHIRLA và cao hơn **`+0,1068`** so với trung bình cân bằng nguồn `Macro 50/50` (`0,6517`). Mọi báo cáo sau fine-tuning bắt buộc tiếp tục công bố tách riêng **CHIRLA**, **WiseNET**, **Macro 50/50** và **Combined Micro**.

---

## 4. BENCHMARK TỐC ĐỘ INFERENCE, LATENCY VÀ PEAK VRAM

Benchmark tốc độ được đo tách biệt khỏi `model.val()` trên cùng tập cố định **200 ảnh test** nạp sẵn vào RAM (loại trừ I/O đĩa), `batch = 1`, `FP32`, `imgsz = 640`, warmup 20 lượt, đồng bộ `torch.cuda.synchronize()` trên **1× NVIDIA Tesla T4** ([`speed_benchmark.csv`](../../research_data/baseline_v1/speed_benchmark.csv)):

| Mô hình | Forward Mean (ms) | Forward Median (ms) | Forward P95 (ms) | Forward FPS | E2E Mean (ms) | E2E Median (ms) | E2E P90 (ms) | E2E P95 (ms) | E2E FPS | Peak VRAM Batch=1 (MB) | Peak VRAM Val Batched (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLOv8n** | 9,203 | 7,811 | 14,125 | 108,66 | **11,005** | 10,604 | 12,319 | 14,068 | **90,87** | **56,81** | 877,97 *(b=32)* |
| **YOLOv8m** | 22,605 | 22,598 | 23,057 | 44,24 | **20,933** | 20,593 | 23,022 | 23,625 | **47,77** | **269,37** | 1.380,18 *(b=16)* |
| **YOLOv8x** | 63,976 | 64,130 | 64,888 | 15,63 | **54,042** | 54,507 | 56,415 | 57,113 | **18,50** | **642,12** | 2.367,77 *(b=8)* |

![Hình 5. E2E Latency và FPS trên Tesla T4](../../research_data/baseline_v1/figures/05_latency_and_fps.png)

![Hình 6. Accuracy vs Latency Trade-off](../../research_data/baseline_v1/figures/06_accuracy_vs_latency_scatter.png)

![Hình 7. Peak GPU VRAM (Batch=1, FP32)](../../research_data/baseline_v1/figures/07_peak_vram.png)

### Giải thích kỹ thuật quan trọng về chênh lệch `Forward Mean` và `E2E Mean`

Một chi tiết thú vị trong bảng đo thực tế là với `YOLOv8m` (`20,93 ms` vs `22,61 ms`) và `YOLOv8x` (`54,04 ms` vs `63,98 ms`), thời gian **E2E Predict lại nhanh hơn Forward thuần**. Kiểm tra mã nguồn [`02_COCO_Baseline_Colab.ipynb`](../../notebooks/02_COCO_Baseline_Colab.ipynb) giải thích chính xác hai nguyên nhân:
1. **Kích thước tensor đầu vào khác nhau (Square vs Rectangular Letterbox)**: Phép đo `Forward thuần` truyền tensor vuông cố định `(1, 3, 640, 640)` (**409.600 pixel**), trong khi `model.predict()` trên ảnh thực CHIRLA (`1080×720`, tỷ lệ 3:2) và WiseNET (`1280×720` tỷ lệ 16:9; `640×480` tỷ lệ 4:3) tự động dùng letterbox chữ nhật (`640×448`, `640×384`, `640×480` — ít hơn **25%–40% số pixel**).
2. **Hợp nhất tầng Conv+BN (`fuse()`)**: Lệnh `model.predict()` của Ultralytics tự động hợp nhất Conv2d + BatchNorm2d trước khi suy luận, giúp giảm chi phí tính toán trên mô hình sâu (`m`, `x`), trong khi `model.model(dummy)` gọi trực tiếp trước `predict()` chưa qua bước hợp nhất này.

*Lưu ý*: Toàn bộ số liệu tốc độ trên phản ánh hiệu năng của **1× NVIDIA Tesla T4 ở FP32 batch=1** trên Google Colab, không suy diễn sang thiết bị biên (Jetson/CPU) hay chế độ TensorRT FP16/INT8.

---

## 5. SO SÁNH TỔNG HỢP BA MÔ HÌNH VÀ ĐÁNH ĐỔI ACCURACY–LATENCY–MEMORY

| Tiêu chí so sánh (trên Test) | YOLOv8n | YOLOv8m | YOLOv8x | Tỷ lệ `m / n` | Tỷ lệ `x / m` | Tỷ lệ `x / n` |
|---|---:|---:|---:|---:|---:|---:|
| **Parameters** | 3,16M | 25,90M | 68,23M | 8,20× | 2,63× | 21,61× |
| **Weights (MB)** | 6,25 | 49,72 | 130,55 | 7,96× | 2,63× | 20,89× |
| **Combined `mAP50-95`** | 0,5659 | 0,7144 | **0,7585** | +0,1485 | +0,0441 | +0,1925 |
| **Macro 50/50 `mAP50-95`** *(bổ sung)* | 0,5242 | 0,6251 | **0,6517** | +0,1010 | +0,0265 | +0,1275 |
| **CHIRLA `mAP50-95`** | 0,6524 | 0,8518 | **0,9002** | +0,1994 | +0,0485 | +0,2479 |
| **WiseNET `mAP50-95`** | 0,3959 | 0,3985 | **0,4031** | +0,0025 | +0,0046 | +0,0071 |
| **Combined `mAP50`** | 0,8781 | 0,9395 | **0,9527** | +0,0615 | +0,0131 | +0,0746 |
| **Combined `Precision / Recall`** | 0,9059 / 0,7548 | 0,9049 / **0,8939** | **0,9431** / 0,8874 | −0,001 / +0,139 | +0,038 / −0,007 | +0,037 / +0,133 |
| **E2E Latency Mean (ms)** | **11,01** | 20,93 | 54,04 | 1,90× | 2,58× | 4,91× |
| **E2E FPS (batch=1, T4)** | **90,87** | 47,77 | 18,50 | 0,53× | 0,39× | 0,20× |
| **Peak VRAM Batch=1 (MB)** | **56,81** | 269,37 | 642,12 | 4,74× | 2,38× | 11,30× |

- **YOLOv8n**: Tốc độ vượt trội (**90,87 FPS**, **11,01 ms**, **56,81 MB** VRAM), nhưng Recall thấp (`0,7548`) và hụt `mAP50-95` lớn trên CHIRLA (`0,6524`). Đây là ứng viên có **dư địa cải thiện lớn nhất** khi fine-tune.
- **YOLOv8m**: Điểm cân bằng Pareto nổi bật nhất ở trạng thái zero-shot — đạt **47,77 FPS** (vượt xa ngưỡng thời gian thực 25–30 FPS của camera giám sát), thu về tới **77% tổng mức tăng `mAP50-95`** của `YOLOv8x` (`+0,1485 / +0,1925`) và đạt **Recall cao nhất** (`0,8939`) với độ trễ chỉ bằng **38,7%** và VRAM bằng **42,0%** so với `YOLOv8x`.
- **YOLOv8x**: Đạt `mAP50-95` (`0,7585`), `mAP50` (`0,9527`) và `Precision` (`0,9431`) cao nhất trên Test Combined, nhưng dưới ngưỡng thời gian thực 25 FPS ở FP32 trên T4 (**18,50 FPS**, **54,04 ms**, **642,12 MB** VRAM), tạo động lực trực tiếp cho nghiên cứu lượng tử hóa **FP16/INT8 PTQ** ở Phase 05 (RQ4 & RQ5).

<!-- ---

## 6. PHÂN TÍCH TRỰC QUAN & HẠN CHẾ CỦA THỰC NGHIỆM BASELINE

Hệ thống đã xuất 7 bảng ảnh đối chiếu trực tiếp 4 khung `[Ground Truth | YOLOv8n | YOLOv8m | YOLOv8x]` tại ngưỡng hiển thị `VIS_CONF = 0.25` (khác với `VAL_CONF = 0.001` dùng để tính AP) tại [`research_data/baseline_v1/predictions/`](../../research_data/baseline_v1/predictions/):
- CHIRLA: `01_chirla_small_person.png`, `02_chirla_crowded.png`, `03_chirla_general.png`.
- WiseNET: `04_wisenet_small_person.png`, `05_wisenet_crowded.png`, `06_wisenet_clipped_or_edge.png`, `07_wisenet_general.png`.

Các hạn chế cần ghi nhận rõ khi diễn giải kết quả baseline:
1. **Chỉ có ảnh dương (`negative = 0`)**: Chưa đánh giá được tỷ lệ báo động giả (false positive rate) trên khung hình hoàn toàn trống người.
2. **Thiên lệch khởi tạo nhãn ở CHIRLA**: `mAP50-95 = 0,9002` của `YOLOv8x` trên CHIRLA Test không nên hiểu là hiệu năng tổng quát hóa ngoài miền thuần túy.
3. **Độ phủ camera chưa trọn vẹn**: WiseNET thiếu `SmartCamera_6`; CHIRLA test thiếu `camera_6` và `camera_7`.
4. **Dataset Visual Review**: Trạng thái `SKIPPED_BY_USER (NOT_VERIFIED)` vẫn được giữ nguyên; cần kiểm tra 21 group sheets của Dataset V2 nếu dùng cho công bố chính thức.

---

## 7. KẾT LUẬN TRƯỚC KHI FINE-TUNING (CHUẨN BỊ PHASE 03)

1. **Đã thiết lập mốc baseline (RQ1) đầy đủ, tái lập và khóa chặt theo `dataset_hash = e035c889...`**: Cả 3 mô hình `B-N`, `B-M`, `B-X` đều hoàn tất `PASS` trên cùng giao thức FP32 `imgsz=640`, `classes=[0]`, `single_cls=False`.
2. **Động lực rõ ràng và định lượng cho Fine-tuning (RQ2 & RQ3)**:
   - **Mục tiêu trọng tâm số 1 — Thu hẹp khoảng cách định vị trên WiseNET**: Nâng `WiseNET mAP50-95` từ mốc `~0,40` (`0,3959–0,4031`) lên cao hơn rõ rệt nhờ học đúng đặc trưng camera trên cao, người nhỏ (`<1%`) và biên hộp PD-MAN.
   - **Mục tiêu trọng tâm số 2 — Nâng Recall và `mAP50-95` cho `YOLOv8n`**: Kiểm chứng xem sau fine-tuning, `FT-N` (6,25 MB, 90,87 FPS) có thu hẹp được khoảng cách `-0,1485` đến `-0,1925` `mAP50-95` so với `B-M` và `B-X` hay không.
   - **Mục tiêu trọng tâm số 3 — Tiền đề lượng tử hóa `YOLOv8x` (RQ4 & RQ5)**: `B-X` ở FP32 chỉ đạt `18,50 FPS` trên T4; cần đo sau fine-tuning (`FT-X`) và nén FP16/INT8 xem `FT-X INT8` có vượt mốc 30–48 FPS để cạnh tranh trực tiếp với `FT-M` hay không.
3. **Kỷ luật thực nghiệm cho Phase 03**: Mọi quyết định chọn epoch tốt nhất và điều chỉnh siêu tham số chỉ được thực hiện trên tập `val` (`2.729` ảnh); tuyệt đối giữ nguyên tập `test` (`1.992` ảnh) và cùng giao thức đánh giá cho đến bước so sánh cuối cùng 6 mô hình (`B-N/M/X` vs `FT-N/M/X`). -->
