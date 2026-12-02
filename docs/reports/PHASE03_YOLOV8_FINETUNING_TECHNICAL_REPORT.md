# BÁO CÁO NGHIÊN CỨU KỸ THUẬT PHASE 03: QUÁ TRÌNH FINE-TUNING HAI GIAI ĐOẠN BA MÔ HÌNH YOLOv8n / YOLOv8m / YOLOv8x TRÊN DATASET CHIRLA + WISENET V2
<!-- 
---

## THÔNG TIN TÀI LIỆU & XÁC MINH THỰC NGHIỆM

| Trường thông tin | Giá trị xác minh thực tế từ logs, `args.yaml`, `results.csv` và JSON |
|---|---|
| **Giai đoạn nghiên cứu** | Phase 03 — Two-Stage Fine-tuning (`YOLOv8n`, `YOLOv8m`, `YOLOv8x`) trên Dataset V2 |
| **Trạng thái thực nghiệm** | **`PASS`** (`experiment_manifest.json`: hoàn tất cả 3 mô hình, 0 NaN/Inf loss) |
| **Bộ dữ liệu & khóa toàn vẹn** | `CHIRLA_WiseNET_Person_Detection` V2 (`schema = 2`, `1` lớp `0: person`, positive-only) |
| **Dataset Hash (`SHA-256`)** | `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704` |
| **Nền tảng & Phần cứng** | Modal Cloud — `1× NVIDIA L4` (**22,08 GB** VRAM), `4 vCPU`, `16 GB RAM`, `CUDA 13.2` |
| **Môi trường phần mềm** | Python `3.12.16`, PyTorch `2.15.0+cu132`, Ultralytics `8.4.220`, OpenCV `5.1.0`, NumPy `2.5.5` |
| **Chế độ dữ liệu train thực tế** | `Natural` (`16.768` ảnh: `13.514` CHIRLA [80,59%] + `3.254` WiseNET [19,41%]); `use_domain_balancing = False` |
| **Seed & Số lần lặp** | `seed = 42`, `deterministic = True`, chạy **1 seed duy nhất** |
| **Mã nguồn & Artifacts** | `src/chirla_wisenet/finetune.py`, `scripts/modal_finetune_yolov8.py`, `research_data/finetune_modal/` |
| **Biểu đồ đi kèm** | 12 biểu đồ vector thực nghiệm tại [`assets/phase03/`](assets/phase03/) |

---

## TÓM TẮT NGHIÊN CỨU

Báo cáo này trình bày phân tích kỹ thuật chuyên sâu toàn bộ quá trình **fine-tuning hai giai đoạn** cho ba biến thể kiến trúc **YOLOv8n** (`3,16M` → `3,14M` tham số), **YOLOv8m** (`25,90M` → `25,86M`) và **YOLOv8x** (`68,23M` → `68,15M`) trên bộ dữ liệu giám sát đa camera trong nhà **CHIRLA + WiseNET V2** (`21.489` ảnh, `56.493` bounding box, 1 lớp `0: person`). Toàn bộ thông số huấn luyện, diễn biến hội tụ theo từng epoch, quy trình chọn checkpoint và kết quả đánh giá được truy xuất trực tiếp từ các tệp thực nghiệm (`results.csv`, `args.yaml`, `stage_meta.json`, `*_checkpoint_selection.json`, `*_final_result.json`) và đối chiếu với mốc đánh giá cuối công bằng trên cùng GPU NVIDIA L4 của Phase 04.

Quy trình huấn luyện áp dụng chiến lược hai giai đoạn với `AdamW` và lịch giảm tốc độ học cosine (`cos_lr = True`): **Stage A (Conservative adaptation)** đóng băng 10 tầng backbone (`freeze = 10`, chiếm `40,31%–45,77%` số tham số) trong `3` epoch với `lr0 = 2e-4`, tắt Mosaic (`mosaic = 0.0`) nhằm thích nghi tầng detection head mới (1 lớp) mà không phá vỡ đặc trưng thị giác tiền huấn luyện COCO; tiếp theo **Stage B (Controlled full fine-tuning)** mở khóa toàn bộ mạng (`freeze = 0`), khởi tạo mới optimizer/scheduler với `lr0 = 5e-5`, `warmup_epochs = 3.0`, `patience = 12`, `nbs = 32` (batch hiệu dụng cố định `32` thông qua tích lũy gradient `1× / 2× / 4×` cho `n / m / x`), và bật Mosaic nhẹ (`mosaic = 0.2`).

Cả ba mô hình đều hội tụ ổn định (không có `NaN/Inf`) và dừng sớm theo đúng cơ chế Early Stopping (`patience = 12`): **YOLOv8n** đạt đỉnh tại epoch `24` và dừng tại epoch `36` (tổng `73,8` phút); **YOLOv8m** đạt đỉnh rất sớm tại epoch `3` và dừng tại epoch `15` (tổng `71,1` phút); **YOLOv8x** thực thi thành công cơ chế **true same-stage resume** (`resume = last.pt`), đạt đỉnh tại epoch `22` và dừng tại epoch `34` (tổng `343,2` phút). Trên mốc đánh giá cuối công bằng NVIDIA L4 (Phase 04), fine-tuning mang lại bước nhảy đồng loạt trên miền mục tiêu **WiseNET** ở cả ba họ (`+0,1151` đến `+0,1202` `mAP50-95`, tương đương **`+28,55%` đến `+30,13%`**) và cải thiện nhất quán chỉ số cân bằng đa miền **Macro 50/50** (`n: +12,88%`, `m: +4,07%`, `x: +1,17%`). Tuy nhiên, trên **CHIRLA**, trong khi `YOLOv8n` tăng `+0,0200`, `YOLOv8m` và `YOLOv8x` ghi nhận suy giảm `mAP50-95` (`−0,0693` và `−0,0998`). Phân tích chẩn đoán định lượng chứng minh hiện tượng này gắn liền với sự **sụt giảm độ khít khung ở ngưỡng `IoU ≥ 0,75`** (tập trung mạnh ở `chirla/camera_4`: `99,48% → 58,95%`) trong khi Recall tổng thể và Recall người nhỏ của `FT-X` trên CHIRLA thực tế đều **tăng**, đặt ra ranh giới rõ ràng giữa bằng chứng đã đo được và giả thuyết về catastrophic forgetting hay lệch quy ước nhãn.

--- -->

## MỤC LỤC

1. [Chương 1 — Giới thiệu và mục tiêu fine-tuning](#chương-1--giới-thiệu-và-mục-tiêu-fine-tuning)
2. [Chương 2 — Dataset huấn luyện](#chương-2--dataset-huấn-luyện)
3. [Chương 3 — Môi trường phần cứng và phần mềm](#chương-3--môi-trường-phần-cứng-và-phần-mềm)
4. [Chương 4 — Kiến trúc YOLOv8n/m/x](#chương-4--kiến-trúc-yolov8nmx)
5. [Chương 5 — Chiến lược huấn luyện hai giai đoạn](#chương-5--chiến-lược-huấn-luyện-hai-giai-đoạn)
6. [Chương 6 — Hyperparameter chi tiết](#chương-6--hyperparameter-chi-tiết)
7. [Chương 7 — Data augmentation](#chương-7--data-augmentation)
8. [Chương 8 — Quá trình hội tụ theo epoch](#chương-8--quá-trình-hội-tụ-theo-epoch)
9. [Chương 9 — Chọn checkpoint tốt nhất](#chương-9--chọn-checkpoint-tốt-nhất)
10. [Chương 10 — Thời gian và tài nguyên huấn luyện](#chương-10--thời-gian-và-tài-nguyên-huấn-luyện)
11. [Chương 11 — Kết quả trước và sau fine-tuning](#chương-11--kết-quả-trước-và-sau-fine-tuning)
12. [Chương 12 — Phân tích catastrophic forgetting và domain trade-off](#chương-12--phân-tích-catastrophic-forgetting-và-domain-trade-off)
13. [Chương 13 — Phân tích trường hợp dự đoán](#chương-13--phân-tích-trường-hợp-dự-đoán)
14. [Chương 14 — Hạn chế và tính tái lập](#chương-14--hạn-chế-và-tính-tái-lập)
15. [Chương 15 — Kết luận](#chương-15--kết-luận)
16. [Tài liệu tham khảo](#tài-liệu-tham-khảo)

<!-- ---

## CHƯƠNG 1 — GIỚI THIỆU VÀ MỤC TIÊU FINE-TUNING

### 1.1. Bài toán phát hiện người và động lực từ Baseline Phase 02
Bài toán nghiên cứu tập trung vào **phát hiện toàn thân người một lớp (`0: person`)** trong hệ thống camera giám sát đa góc nhìn trong nhà, không sử dụng theo dõi đa khung (tracking), tái định danh (Re-ID) hay suy luận khuôn mặt.

Kết quả đánh giá zero-shot của các mô hình COCO pretrained ở Phase 02 (`YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md`) đã chỉ ra một nút thắt thực nghiệm rõ rệt: dù các mô hình COCO đạt điểm rất cao trên CHIRLA Test (`mAP50-95 = 0,6524 / 0,8518 / 0,9002` cho `n / m / x`), cả ba kích thước đều bị **chặn trần quanh ngưỡng `0,40` trên WiseNET Test** (`0,3959 / 0,3985 / 0,4031`). Việc tăng dung lượng mạng gấp `21,61×` từ `YOLOv8n` lên `YOLOv8x` chỉ cải thiện WiseNET `mAP50-95` vỏn vẹn `+0,0071`. Điều này chứng tỏ đặc trưng và quy ước định vị học từ ảnh đời thường COCO không khớp trực tiếp với góc máy trên cao, tỷ lệ đối tượng nhỏ (`42,53%` box Small) và độ phân giải VGA (`640×480` ở `set_11`) của WiseNET.

### 1.2. Đặc thù thách thức của CHIRLA và WiseNET
- **CHIRLA:** Ghi hình tại 4 không gian văn phòng/hành lang (Đại học Alicante) ở độ phân giải `1080×720` (30 FPS); tỷ trọng box cỡ trung bình cao (`80,09%` Medium); quy trình gán nhãn bán tự động khởi tạo bằng `YOLOv8x + Deep SORT` và hiệu chỉnh thủ công. Điều này tạo ra rủi ro lệch biên khi huấn luyện chung với nguồn khác.
- **WiseNET (PD-MAN):** Ghi hình tại tầng 3 tòa nhà I3M (Dijon) bằng mạng Raspberry Pi SmartCamera (`1280×720` và `640×480`); nhãn thủ công trực tiếp mỗi 5 frame (`0-based`); nhiều người ở xa hành lang, bị cắt biên khung hình hoặc che khuất bởi cửa/tường.

### 1.3. Mục tiêu của Phase 03 và lý do huấn luyện đồng thời 3 quy mô `n / m / x`
Phase 03 đặt ra 4 mục tiêu cụ thể:
1. **Cải thiện độ chính xác phát hiện người (`mAP50-95`, `mAP50`, `Precision`, `Recall`)**, đặc biệt phá vỡ trần hiệu năng `~0,40` trên miền WiseNET và cải thiện cân bằng đa miền (`Macro 50/50`).
2. **Hạn chế catastrophic forgetting và suy giảm miền CHIRLA** thông qua học chuyển giao bảo thủ (hai giai đoạn, tốc độ học thấp, `AdamW` + cosine decay).
3. **Khảo sát tính quy mô (scaling behavior) trên ba họ `YOLOv8n / m / x`:** `YOLOv8n` đại diện mô hình siêu nhẹ cho biên/đa luồng (dễ thiếu dung lượng khi zero-shot), `YOLOv8m` đại diện điểm cân bằng accuracy–latency, và `YOLOv8x` đại diện năng lực biểu diễn lớn nhất (đồng thời có rủi ro quá khớp hoặc đánh đổi miền cao nhất và là ứng viên chủ lực cho Phase 05 Quantization).
4. **Đảm bảo tính tái lập và chống rò rỉ dữ liệu:** Tuyệt đối chỉ dùng tập `Train` để cập nhật trọng số và tập `Validation` để chọn checkpoint; không dùng tập `Test` cho bất kỳ quyết định tối ưu nào.

---

## CHƯƠNG 2 — DATASET HUẤN LUYỆN

Toàn bộ quá trình huấn luyện sử dụng **Dataset CHIRLA + WiseNET V2** đã khóa toàn vẹn SHA-256 (`dataset_hash = e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`) từ Notebook 01 (`CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md`).

### 2.1. Phân chia tập dữ liệu theo nhóm quay (Group-level Split)
Để chống rò rỉ khung hình liên tiếp giữa các tập, `config/splits.yaml` khóa cứng toàn bộ các camera thuộc cùng một phiên quay (`seq_*` của CHIRLA, `set_*` của WiseNET) vào duy nhất một split:

| Split | Nhóm quay CHIRLA | Nhóm quay WiseNET | CHIRLA (ảnh) | WiseNET (ảnh) | Tổng (ảnh) | Tỷ lệ toàn tập | Tỷ trọng CHIRLA / WiseNET |
|---|---|---|---:|---:|---:|---:|---:|
| **Train** | `seq_000, 004, 007, 020, 024, 026` (6 nhóm) | `set_1, 4, 5, 6, 7, 8, 9` (7 nhóm) | **13.514** | **3.254** | **16.768** | 78,03% | **80,59% / 19,41%** |
| **Validation** | `seq_002, 025` (2 nhóm) | `set_2, 10` (2 nhóm) | **2.189** | **540** | **2.729** | 12,70% | 80,21% / 19,79% |
| **Test** *(chỉ đánh giá cuối)* | `seq_001, 006` (2 nhóm) | `set_3, 11` (2 nhóm) | **1.503** | **489** | **1.992** | 9,27% | 75,45% / 24,55% |
| **Tổng cộng** | **10 nhóm** | **11 nhóm** | **17.206** | **4.283** | **21.489** | **100,00%** | **80,07% / 19,93%** |

- **Định dạng nhãn:** Chuẩn YOLO (`0 xc yc w h` chuẩn hóa `[0, 1]`), 1 lớp duy nhất `{0: "person"}`. Tổng cộng **56.493 bounding box** (CHIRLA: `44.854` [79,40%]; WiseNET: `11.639` [20,60%]; mật độ trung bình `2,63` box/ảnh; tập Test có `6.281` box).
- **Tính chất Positive-only:** 100% ảnh đều chứa ít nhất 1 nhãn `person` hợp lệ (`0` ảnh negative).

### 2.2. Mất cân bằng nguồn dữ liệu và ảnh hưởng thực tế tới quá trình Fine-tuning
Mặc dù `src/chirla_wisenet/finetune.py` có hỗ trợ tạo danh sách cân bằng `train_balanced.yaml` (oversampling WiseNET lên 40%), cấu hình **thực tế đã chạy** trong cả 3 mô hình (`active_train_mode = "natural"`, `data = .../train_natural.yaml`) sử dụng **phân bố tự nhiên 80,59% CHIRLA / 19,41% WiseNET** (tỷ lệ ~4,15 : 1).

Ảnh hưởng định lượng của phân bố tự nhiên này đối với quá trình tối ưu:
1. **Gradient bị chi phối ~4:1 bởi CHIRLA** trong mỗi mini-batch trung bình, giúp bảo vệ biểu diễn trên CHIRLA không bị cuốn trôi hoàn toàn, nhưng vẫn đủ ~20% tín hiệu WiseNET (~6,2 ảnh WiseNET trên mỗi batch hiệu dụng `32`) để kéo mạnh đầu hồi quy thích nghi với quy ước box WiseNET.
2. **Validation Combined của Ultralytics (`val/combined`, 80,21% CHIRLA)** là chỉ số trực tiếp chi phối Early Stopping và lưu `weights/best.pt` trong vòng lặp huấn luyện; do đó quá trình hội tụ có xu hướng ưu tiên thời điểm cân bằng thiên về CHIRLA hơn là tối đa hóa thuần túy WiseNET.

> **Xác nhận kỷ luật dữ liệu:** Tập `Test` (`1.992` ảnh) hoàn toàn không xuất hiện trong `train_natural.yaml` (được kiểm tra tự động bằng unit test `test_train_manifests_natural_and_balanced_have_zero_val_test_leakage`), và không được sử dụng cho huấn luyện, early stopping hay chọn checkpoint.

--- -->

## CHƯƠNG 3 — MÔI TRƯỜNG PHẦN CỨNG VÀ PHẦN MỀM

Toàn bộ dữ liệu dưới đây được trích xuất trực tiếp từ `research_data/finetune_modal/environment.json`, `scripts/modal_finetune_yolov8.py` và `stage_meta.json`:

| Thành phần | Giá trị xác minh thực tế |
|---|---|
| **Nền tảng Cloud** | Modal.com (`modal.App("chirla-wisenet-v2-finetune")`, chế độ `--detach` / `--step cloud`) |
| **GPU & Số lượng** | `1× NVIDIA L4` (kiến trúc Ada Lovelace, tổng VRAM thực đo **22,08 GB**) |
| **CPU & RAM container GPU** | `4 vCPU`, `16.384 MB` (16 GB) RAM, `timeout = 6 giờ` / hàm GPU (`8 giờ` cho cloud orchestrator) |
| **Hệ điều hành** | `Linux-4.19.0-gvisor-x86_64-with-glibc2.41` (container Debian slim) |
| **CUDA / PyTorch / Ultralytics** | `CUDA 13.2` / `PyTorch 2.15.0+cu132` / `Ultralytics 8.4.220` |
| **Python & Thư viện lõi** | Python `3.12.16`, OpenCV `5.1.0`, NumPy `2.5.5`, PyYAML, Pandas, Matplotlib |
| **Độ chính xác huấn luyện** | **AMP (`amp = True`)** — Automatic Mixed Precision (FP16 forward/backward kết hợp master weights FP32); đánh giá cuối ở **FP32 (`half = False`)** |
| **Physical Batch / Gradient Accum** | `YOLOv8n`: `batch=32, accum=1×` \| `YOLOv8m`: `batch=16, accum=2×` \| `YOLOv8x`: `batch=8, accum=4×` (cố định `nbs = 32`) |
| **Data Loader** | `workers = 4`, `cache = False` (đọc ảnh từ Modal Volume `/data`, chỉ lưu tệp `.cache` nhãn), `imgsz = 640`, `deterministic = True` |
| **Lưu trữ bền vững & Checkpoint** | 2 Modal Volumes độc lập: `chirla-wisenet-v2-data` (`/data`, read-only khi train) và `chirla-wisenet-v2-runs` (`/runs`). Callback `on_fit_epoch_end` gọi `RUNS_VOL.commit()` mỗi **2 epoch**; `save_period = 5` ở Stage B; đồng bộ checkpoint cuối bằng `atomic_sync_file()` (copy `.sync_tmp` + xác minh SHA-256 + `os.replace`). |

---

## CHƯƠNG 4 — KIẾN TRÚC YOLOv8n / m / x

### 4.1. Cấu trúc tổng thể Backbone – Neck – Decoupled Head
Họ kiến trúc **YOLOv8** (Jocher et al., Ultralytics 2023) sử dụng thiết kế **anchor-free** gồm ba khối chính:
- **Backbone (Tầng `0..9`, CSPDarknet cải tiến với khối `C2f` và `SPPF`):** Trích xuất đặc trưng đa tỷ lệ ở các stride `8, 16, 32` (`P3, P4, P5`). Khối `C2f` thay thế `C3` của YOLOv5 giúp tăng dòng chảy gradient và giữ giàu thông tin không gian cho vật thể nhỏ. Tầng `9` là khối `SPPF` (Spatial Pyramid Pooling Fast).
- **Neck (Tầng `10..21`, PAN-FPN):** Kết hợp nhánh top-down (upsample + concat + `C2f`) và bottom-up (downsample + concat + `C2f`) để trộn ngữ nghĩa mức cao với biên độ phân giải cao.
- **Detection Head (Tầng `22`, Decoupled Anchor-Free `Detect`):** Tách hoàn toàn hai nhánh **Regression (Box + Distribution Focal Loss — DFL)** và **Classification (Binary Cross-Entropy — BCE)**, không dùng anchor box cố định mà dự đoán trực tiếp khoảng cách 4 cạnh `(l, t, r, b)` thông qua phân phối rời rạc (`reg_max = 16`).

### 4.2. So sánh quy mô tham số và chuyển đổi từ 80 lớp COCO sang 1 lớp `person`
Khi khởi tạo từ trọng số COCO pretrained (`nc = 80`) sang Dataset V2 (`nc = 1`), Ultralytics tự động **giữ nguyên toàn bộ trọng số Backbone, Neck và nhánh Regression (Box/DFL) của Head**, chỉ **thay thế và khởi tạo lại lớp tích chập cuối cùng của nhánh Classification** (`cv3` từ 80 kênh đầu ra xuống 1 kênh cho lớp `person`).

| Biến thể | Tham số COCO (`nc=80`) | Tham số Fine-tuned (`nc=1`) | Chênh lệch tham số | Dung lượng `.pt` (Before → After) | Tỷ lệ quy mô (vs `n`) | Tham số bị đóng băng Stage A (`freeze=10`) |
|---|---:|---:|---:|---|---:|---:|
| **YOLOv8n** | 3.157.200 | 3.138.003 | −19.197 (−0,61%) | 6,25 MB → 6,19 MB | 1,00× | 1.272.656 (**40,31%**) |
| **YOLOv8m** | 25.902.640 | 25.856.899 | −45.741 (−0,18%) | 49,72 MB → 49,60 MB | 8,24× | 11.855.856 (**45,77%**) |
| **YOLOv8x** | 68.229.648 | 68.153.571 | −76.077 (−0,11%) | 130,55 MB → 130,37 MB | 21,72× | 30.943.120 (**45,35%**) |

**Ý nghĩa thực nghiệm:** Vì nhánh phân loại 1 lớp bị khởi tạo lại hoàn toàn từ đầu (`random init` theo quy tắc bias prior của Ultralytics), nếu mở khóa toàn bộ backbone ngay ở bước 1 với learning rate lớn, gradient nhiễu lớn từ tầng phân loại mới khởi tạo sẽ lan ngược vào backbone tiền huấn luyện COCO và làm hỏng các bộ lọc đặc trưng tổng quát — đây chính là cơ sở trực tiếp của chiến lược hai giai đoạn ở Chương 5.

---

## CHƯƠNG 5 — CHIẾN LƯỢC HUẤN LUYỆN HAI GIAI ĐOẠN

Theo tài liệu chính thức của Ultralytics ([Finetuning Guide](https://docs.ultralytics.com/guides/finetuning-guide/), [Train Mode](https://docs.ultralytics.com/modes/train/)) và triển khai thực tế trong `src/chirla_wisenet/finetune.py` + `scripts/modal_finetune_yolov8.py`, toàn bộ quá trình huấn luyện được tách làm hai giai đoạn tuần tự:

### 5.1. Stage A — Conservative Adaptation (Thích nghi bảo thủ)
- **Tầng đóng băng thực tế (`freeze = 10`):** Đóng băng toàn bộ các tầng `model.0.` đến `model.9.` (trọn vẹn Backbone từ Conv đầu vào đến khối `SPPF`), giữ mở khóa toàn bộ Neck (`model.10..21`) và Detection Head (`model.22`). Kết quả kiểm tra trực tiếp bằng hàm `_inspect_freeze()` xác minh tỷ lệ tham số đóng băng là **40,31%** (`YOLOv8n`), **45,77%** (`YOLOv8m`), và **45,35%** (`YOLOv8x`).
- **Mục tiêu:** Cho phép tầng Classification Head mới khởi tạo (1 lớp `person`) và khối Neck hội tụ nhanh về phân bố ảnh giám sát CHIRLA + WiseNET mà không làm xáo trộn trọng số Backbone COCO.
- **Thiết lập thực tế:** `epochs = 3` (chạy đủ 3/3 epoch với `patience = 0`), `optimizer = AdamW`, `lr0 = 2e-4`, `lrf = 0.1`, `warmup_epochs = 1.0`, `cos_lr = True`, `weight_decay = 5e-4`, `mosaic = 0.0` (tắt hoàn toàn Mosaic để đầu ra phân loại học trên phân bố khung hình nguyên bản ổn định), `save_period = -1`.

### 5.2. Stage B — Controlled Full Fine-tuning (Tinh chỉnh toàn mạng có kiểm soát)
- **Chuyển giao từ Stage A sang Stage B:** Nạp trọng số tốt nhất của Stage A (`{model}_stage_a/weights/best.pt`) vào `YOLO(str(stage_a_ckpt))` rồi gọi `model.train(**t_args)` với `freeze = 0` (mở khóa **100% tham số**).
- **Trạng thái Optimizer khi chuyển Stage (quan trọng):** Như ghi chú tường minh trong `stage_meta.json` (`"Stage B khởi tạo optimizer/cosine LR mới từ Stage A"`), chuyển từ Stage A sang Stage B **không phải là `resume=True` liên tục cùng trạng thái moment của AdamW**, mà là khởi tạo một phiên huấn luyện mới với tập trọng số đã thích nghi từ Stage A, kèm trạng thái optimizer AdamW mới, `warmup_epochs = 3.0`, `lr0 = 5e-5` (giảm 4× so với Stage A), và `lrf = 0.05` (LR cuối mục tiêu $5\times 10^{-5} \times 0.05 = 2.5\times 10^{-6}$).
- **Số epoch tối đa vs thực tế:** Tối đa `45` epoch, `patience = 12`. Thực tế cả 3 mô hình đều dừng sớm do Early Stopping: `YOLOv8n` chạy `36` epoch (best `24`), `YOLOv8m` chạy `15` epoch (best `3`), `YOLOv8x` chạy `34` epoch (best `22`).
- **Cơ chế True Same-Stage Resume đã kiểm chứng thực tế:** Trong `scripts/modal_finetune_yolov8.py`, nếu một stage đang ở `status == "RUNNING"` và tồn tại `weights/last.pt` chứa đầy đủ `optimizer` state với `epoch >= 0`, hệ thống xác minh khớp `(model, dataset_hash, stage)` qua `verify_resume_compatibility()` rồi gọi `model.train(resume=True)`. Cơ chế này **thực sự đã kích hoạt và chạy thành công trên `YOLOv8x` Stage B** (`args.yaml`: `resume: "/runs/logs/yolov8x_stage_b/weights/last.pt"`, `meta_b.resumed_from_last: true`) sau khi phiên client cục bộ bị gián đoạn ở epoch 3, khôi phục trọn vẹn optimizer state và lịch cosine LR mà không mất tiến độ.

### 5.3. Phân biệt cơ chế thiết kế dự kiến và cơ chế thực tế đã kích hoạt

| Cơ chế | Thiết kế trong mã nguồn | Trạng thái kích hoạt thực tế trong Phase 03 |
|---|---|---|
| Two-stage (`freeze=10` → `freeze=0`) | Có (`finetune.py`) | **Đã kích hoạt** trên cả 3 mô hình |
| Domain-balanced training (`60/40`) | Hỗ trợ qua `--balanced` | **Không bật** (`active_train_mode = "natural"`) |
| `close_mosaic = 10` (tắt Mosaic 10 epoch cuối của 45 epoch, tức epoch 36–45) | Bật trong `args_b` | **`YOLOv8m` (dừng ep 15) và `YOLOv8x` (dừng ep 34) KHÔNG chạm ngưỡng ep 36**; `YOLOv8n` chỉ chạm đúng epoch cuối `36` (sau khi `best.pt` đã chốt ở ep `24`) |
| OOM Recovery (tự giảm batch 1/2) | Có (`modal_finetune_yolov8.py`) | **Không cần kích hoạt** (VRAM L4 22,08 GB đủ cho `batch = 32 / 16 / 8`) |
| True Same-Stage Resume | Có (`verify_resume_compatibility`) | **Đã kích hoạt thành công** trên `YOLOv8x` Stage B (`resumed_from_last = True`) |

---

## CHƯƠNG 6 — HYPERPARAMETER CHI TIẾT

Toàn bộ giá trị trong bảng dưới đây được trích xuất **nguyên văn** từ `logs/{model}_{stage_a,stage_b}/args.yaml` và `stage_meta.json`:

| Thông số | YOLOv8n (Stage A / Stage B) | YOLOv8m (Stage A / Stage B) | YOLOv8x (Stage A / Stage B) |
|---|---|---|---|
| **Optimizer** | `AdamW` / `AdamW` | `AdamW` / `AdamW` | `AdamW` / `AdamW` |
| **Stage A `lr0` / `lrf`** | `2e-4` / `0.1` | `2e-4` / `0.1` | `2e-4` / `0.1` |
| **Stage B `lr0` / `lrf`** | `5e-5` / `0.05` | `5e-5` / `0.05` | `5e-5` / `0.05` |
| **Momentum (`beta1` AdamW)** | `0.937` / `0.937` | `0.937` / `0.937` | `0.937` / `0.937` |
| **Freeze layers** | `10` (40,31%) / `0` (0%) | `10` (45,77%) / `0` (0%) | `10` (45,35%) / `0` (0%) |
| **Physical Batch / `nbs` / Accum** | `32` / `32` / `1×` | `16` / `32` / `2×` | `8` / `32` / `4×` |
| **Weight decay** | `0.0005` / `0.0005` | `0.0005` / `0.0005` | `0.0005` / `0.0005` |
| **Scheduler (`cos_lr`)** | Cosine (`True`) / Cosine (`True`) | Cosine (`True`) / Cosine (`True`) | Cosine (`True`) / Cosine (`True`) |
| **Warmup (`epochs` / `mom` / `bias_lr`)** | `1.0` / `0.8` / `0.1` (A) \| `3.0` / `0.8` / `0.1` (B) | `1.0` / `0.8` / `0.1` (A) \| `3.0` / `0.8` / `0.1` (B) | `1.0` / `0.8` / `0.1` (A) \| `3.0` / `0.8` / `0.1` (B) |
| **Loss weights (`box` / `cls` / `dfl`)** | `7.5` / `0.5` / `1.5` | `7.5` / `0.5` / `1.5` | `7.5` / `0.5` / `1.5` |
| **AMP (Mixed Precision)** | `True` / `True` | `True` / `True` | `True` / `True` |
| **Image size (`imgsz`)** | `640` | `640` | `640` |
| **Patience (Early Stopping)** | `0` (tắt) / `12` | `0` (tắt) / `12` | `0` (tắt) / `12` |
| **Max Epochs / Epoch thực tế** | `3`→`3` (A) / `45`→**`36`** (B) | `3`→`3` (A) / `45`→**`15`** (B) | `3`→`3` (A) / `45`→**`34`** (B) |
| **Workers / Seed / Deterministic** | `4` / `42` / `True` | `4` / `42` / `True` | `4` / `42` / `True` |
| **Resume thực tế** | `False` / `False` | `False` / `False` | `False` / **`True` (`last.pt`)** |

### Phân tích vai trò kỹ thuật của các siêu tham số cốt lõi
1. **Tường minh `optimizer = "AdamW"` (cấm `optimizer = "auto"`):** Theo tài liệu Ultralytics ([Finetuning Guide](https://docs.ultralytics.com/guides/finetuning-guide/)), `optimizer="auto"` tự động ghi đè `lr0` và `momentum` (mã nguồn `finetune.py` chặn cứng bằng `Stop('BLOCKED')`). AdamW tách biệt hiệu ứng suy giảm trọng số (decoupled weight decay, Loshchilov & Hutter 2019), giúp bước cập nhật ổn định cho fine-tuning với tốc độ học nhỏ.
2. **Tốc độ học rất thấp (`2e-4` ở Stage A, `5e-5` ở Stage B) & Cosine Decay:** Thấp hơn 20×–200× so với mặc định SGD (`0.01`), nhằm giữ độ dịch chuyển trọng số $\|\Delta \theta\|$ nhỏ quanh điểm hội tụ COCO, giảm thiểu rủi ro phá hủy biểu diễn tiền huấn luyện. Lịch cosine đưa tốc độ học từ `lr0` về $\eta_{\min} = \text{lr0} \times \text{lrf}$ theo dạng đường cong trơn:
   $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T}\pi\right)\right)$$
3. **Đồng nhất hóa batch hiệu dụng qua `nbs = 32` và Gradient Accumulation:** Trên NVIDIA L4 (`22,08 GB` VRAM), `YOLOv8x` không thể chạy `batch = 32` ở `imgsz = 640` mà không có nguy cơ OOM. Nhờ công thức tích lũy nội bộ của Ultralytics $\text{accumulate} = \max(\text{round}(\text{nbs}/\text{batch}), 1)$, cả 3 mô hình đều cập nhật trọng số với **batch hiệu dụng bằng đúng `32`** (`32×1`, `16×2`, `8×4`), giữ công bằng động lực học tối ưu giữa ba quy mô. Tuy nhiên, lưu ý rằng thống kê **BatchNorm** vẫn được tính trên physical mini-batch (`8` đối với `YOLOv8x`), nên nhiễu thống kê BatchNorm ở `YOLOv8x` lớn hơn so với `YOLOv8n` (`32`).
4. **Mixed Precision (`amp = True`):** Khai thác nhân Tensor Core trên NVIDIA L4 để tăng tốc tính toán và giảm bộ nhớ kích hoạt trong khi vẫn giữ độ ổn định số học (0 lần xuất hiện `NaN/Inf` trên toàn bộ 94 epoch của 3 mô hình).

---

## CHƯƠNG 7 — DATA AUGMENTATION

Tất cả các phép biến đổi dữ liệu dưới đây được xác minh trực tiếp từ `args.yaml` thực tế; các phép biến đổi bị tắt (`0.0`) được liệt kê tường minh để tránh nhầm lẫn:

| Phép biến đổi | Stage A | Stage B | Trạng thái & Lý do cho camera giám sát người trong nhà |
|---|---:|---:|---|
| **`fliplr` (Lật ngang)** | `0.5` | `0.5` | **Bật** — Hành lang và dáng người đối xứng trái–phải tự nhiên, tăng gấp đôi đa dạng góc di chuyển. |
| **`hsv_h` / `hsv_s` / `hsv_v`** | `0.01 / 0.4 / 0.3` | `0.015 / 0.5 / 0.35` | **Bật (mức vừa phải)** — Mô phỏng biến thiên đèn huỳnh quang, bóng đổ và cân bằng trắng giữa camera CHIRLA và WiseNET. |
| **`translate` (Dịch chuyển)** | `0.05` | `0.08` | **Bật (nhẹ)** — Giúp mô hình thích nghi với người bị cắt một phần ở mép khung hình (đặc biệt phổ biến ở WiseNET). |
| **`scale` (Co giãn tỷ lệ)** | `0.25` | `0.35` | **Bật (vừa phải)** — Tăng độ bền với sự chênh lệch kích thước người giữa góc gần và cuối hành lang (`Small` vs `Large`). |
| **`mosaic` (Ghép 4 ảnh)** | **`0.0` (Tắt)** | **`0.2` (Nhẹ)** | **Tắt ở Stage A, bật nhẹ 20% ở Stage B** — Thấp hơn nhiều so với mặc định `1.0` của Ultralytics để tránh thu nhỏ quá mức người vốn đã rất nhỏ (`<1%` diện tích) trên WiseNET, đồng thời vẫn tạo thêm ngữ cảnh đông người/che khuất. |
| **`close_mosaic`** | `0` | `10` *(cấu hình)* | **Cấu hình tắt 10 epoch cuối (ep 36–45)** — Thực tế do dừng sớm ở ep `15` (`m`) và ep `34` (`x`), chỉ `YOLOv8n` chạm đúng ep `36`. |
| **`flipud`, `degrees`, `shear`, `perspective`** | `0.0` | `0.0` | **Tắt hoàn toàn** — Camera giám sát cố định không có người lộn ngược; xoay/nghiêng khung hình trên bbox trục song song làm phình giả diện tích hộp GT và giảm độ chính xác định vị IoU cao. |
| **`mixup`, `copy_paste`, `erasing`** | `0.0` | `0.0` | **Tắt hoàn toàn** — Tránh tạo bóng ma mờ chồng lấn (ghosting) dễ gây báo động giả hoặc làm mất đối tượng nhỏ ở hành lang. |

---

## CHƯƠNG 8 — QUÁ TRÌNH HỘI TỤ THEO EPOCH

Toàn bộ phân tích và biểu đồ trong chương này sử dụng trực tiếp dữ liệu từng epoch từ 6 tệp `results.csv` thực tế (`logs/{yolov8n,yolov8m,yolov8x}_{stage_a,stage_b}/results.csv`), không nội suy hay làm mượt giả.

### 8.1. Tóm tắt diễn biến Stage A (3 epoch, `freeze = 10`)

| Mô hình | Ep 1→3 `train/box` | Ep 1→3 `train/cls` | Ep 1→3 `train/dfl` | Ep 1→3 `val/box` | Ep 1→3 `val mAP50` | Ep 1→3 `val mAP50-95` | `lr/pg0` (Ep 1→3) |
|---|---|---|---|---|---|---|---|
| **YOLOv8n** | `0,9369 → 0,7387` | `0,6435 → 0,4723` | `1,0596 → 0,9618` | `1,1328 → 1,0875` | `0,8938 → 0,9002` | `0,6228 → 0,6557 (ep2) → 0,6493` | `1,996e-4 → 6,50e-5` |
| **YOLOv8m** | `0,7692 → 0,6065` | `0,4747 → 0,3458` | `1,0383 → 0,9532` | `1,0143 → 1,0231` | `0,9166 → 0,9308 (ep2) → 0,9194` | `0,7307 → 0,7119 → 0,7136` | `1,998e-4 → 6,50e-5` |
| **YOLOv8x** | `0,7691 → 0,5993` | `0,4673 → 0,3256` | `1,0660 → 0,9701` | `1,0523 → 0,8859` | `0,9003 → 0,9425` | `0,6870 → 0,7719` | `1,999e-4 → 6,50e-5` |

Stage A hoàn thành xuất sắc vai trò ổn định hóa đầu phân loại mới: chỉ sau 3 epoch, `YOLOv8n` nâng `val mAP50-95` từ `0,6290` (baseline V1) lên `0,6557` (ep 2), `YOLOv8m` đạt `0,7307` (ep 1), và `YOLOv8x` hội tụ mượt lên `0,7719` (ep 3).

### 8.2. Diễn biến hội tụ Stage B (`freeze = 0`, `patience = 12`)

| Mô hình | Số ep chạy | Best Fitness Ep | Best `val mAP50-95` | Best `val mAP50` | Best `val P / R` | `train/box` (Ep1→Cuối) | `val/box` (Ep1→Best→Cuối) | `train/cls` (Ep1→Cuối) | `val/cls` (Ep1→Best→Cuối) | Lý do dừng |
|---|---:|---:|---:|---:|---|---|---|---|---|---|
| **YOLOv8n** | **36** | **24** | `0,70265` | `0,89998` | `0,8805 / 0,8336` | `0,8924 → 0,5612` | `1,5319 → 0,9562 → 0,9459` | `0,6088 → 0,3228` | `1,7977 → 0,5625 → 0,5654` | **Early Stopping** (`36 − 24 = 12`) |
| **YOLOv8m** | **15** | **3** | `0,75867` | `0,93980` | `0,9083 / 0,8651` | `0,7893 → 0,5668` | `1,0418 → 0,9385 → 0,9274` | `0,5017 → 0,3088` | `0,6400 → 0,5288 → 0,4970` | **Early Stopping** (`15 − 3 = 12`) |
| **YOLOv8x** | **34** | **22** | `0,76852` | `0,94007` | `0,9102 / 0,8805` | `0,7519 → 0,4659` | `1,1591 → 0,8853 → 0,8866` | `0,4519 → 0,2277` | `0,6826 → 0,4483 → 0,4452` | **Early Stopping** (`34 − 22 = 12`) |

**Phân tích động lực học hội tụ từng mô hình:**
1. **`YOLOv8n` (ổn định nhất và học sâu nhất):** Ở epoch 1 Stage B, `val/box_loss` (`1,5319`) và `val/cls_loss` (`1,7977`) tăng vọt ngắn hạn do mở khóa toàn bộ backbone cùng lúc bật `mosaic = 0.2`, sau đó nhanh chóng giảm mượt và cải thiện liên tục tới **epoch 24** (`val mAP50-95 = 0,70265`, vượt xa mốc baseline `0,6290`). Sau epoch 24, `train loss` tiếp tục giảm (`box: 0,5612`, `cls: 0,3228`) trong khi `val mAP` đi ngang → dấu hiệu bão hòa nhẹ và dừng chuẩn xác tại epoch 36.
2. **`YOLOv8m` (đạt đỉnh rất sớm tại epoch 3):** Ngay khi kết thúc giai đoạn warmup (`warmup_epochs = 3.0`, `lr/pg0` đạt đỉnh `4,975e-5` tại epoch 3), `YOLOv8m` chạm ngay đỉnh `val mAP50-95 = 0,75867` (vượt baseline `0,7427`). Từ epoch 4 đến epoch 15, dù `val/box_loss` (`0,9385 → 0,9274`) và `val/cls_loss` (`0,5288 → 0,4970`) vẫn giảm nhẹ, điểm `val mAP50-95` không vượt lại mốc `0,75867` do bắt đầu xuất hiện đánh đổi nhẹ trên CHIRLA val (như xác nhận ở Chương 9), dẫn tới dừng sớm tại epoch 15.
3. **`YOLOv8x` (khoảng cách train–val mở rộng về cuối):** `train/box_loss` giảm sâu xuống `0,4659` và `train/cls_loss` xuống `0,2277` ở epoch 34 — thấp nhất trong cả 3 mô hình — nhưng `val/box_loss` chững lại quanh `0,885–0,887` sau epoch 22 (`best_fitness_ep = 22`, `val mAP50-95 = 0,76852`, vẫn thấp hơn nhẹ mốc baseline `0,7771` trên Combined val do CHIRLA val giảm `0,0306`). Đây là dấu hiệu rõ rệt của **overfitting vào phân bố train kết hợp dịch chuyển định vị giữa hai miền** ở mô hình dung lượng lớn `68,15M` tham số.

![Hình 1. Stage B — Train Box Loss theo Epoch](assets/phase03/01_train_box_loss.svg)
*Hình 1. Diễn biến Train Box Loss theo epoch trong Stage B của YOLOv8n (36 ep), YOLOv8m (15 ep) và YOLOv8x (34 ep) từ `results.csv`.*

![Hình 2. Stage B — Train Classification Loss theo Epoch](assets/phase03/02_train_cls_loss.svg)
*Hình 2. Diễn biến Train Classification Loss (BCE) theo epoch trong Stage B của cả ba mô hình.*

![Hình 3. Stage B — Train DFL Loss theo Epoch](assets/phase03/03_train_dfl_loss.svg)
*Hình 3. Diễn biến Train Distribution Focal Loss (DFL) theo epoch trong Stage B.*

![Hình 4. Stage B — Validation Combined mAP50-95 theo Epoch](assets/phase03/04_val_map50_95_by_epoch.svg)
*Hình 4. Đường cong Validation Combined mAP50-95 theo epoch trong Stage B, đánh dấu epoch tốt nhất (ep 24 cho `n`, ep 3 cho `m`, ep 22 cho `x`) trước khi Early Stopping (`patience=12`) kích hoạt.*

![Hình 5. Stage B — Learning Rate theo Epoch](assets/phase03/05_learning_rate_by_epoch.svg)
*Hình 5. Lịch tốc độ học `lr/pg0` thực đo từ `results.csv`: warmup tuyến tính 3 epoch lên `~4,97e-5`, sau đó giảm trơn theo hàm cosine.*

![Hình 6. Stage B — So sánh Train Loss và Validation Loss](assets/phase03/06_train_vs_val_loss.svg)
*Hình 6. Đối chiếu trực tiếp Train Loss (nét liền) và Validation Loss (nét đứt) cho Box & Cls trên từng mô hình cùng đường thẳng đứng đánh dấu Best Fitness Epoch.*

---

## CHƯƠNG 9 — CHỌN CHECKPOINT TỐT NHẤT

Quá trình chọn checkpoint của Phase 03 gồm **hai tầng độc lập**, hoàn toàn chỉ sử dụng tập **Validation (`2.729` ảnh)** và được xác minh trực tiếp qua `src/chirla_wisenet/finetune.py` và `*_checkpoint_selection.json`:

### 9.1. Tầng 1 — Chọn `weights/best.pt` trong vòng lặp huấn luyện Ultralytics
Tại cuối mỗi epoch Stage B, Ultralytics tính hàm **fitness** trên `val/combined`:
$$\text{Fitness}_{\text{Ultralytics}} = 0.1 \times \text{mAP50} + 0.9 \times \text{mAP50-95}$$
Epoch đạt `Fitness` cao nhất được ghi đè vào `weights/best.pt` (tương ứng **ep 24** của `n`, **ep 3** của `m`, **ep 22** của `x`), trong khi `weights/last.pt` lưu trạng thái tại epoch dừng cuối cùng (**ep 36**, **ep 15**, **ep 34**). Ngoài ra, `save_period = 5` lưu thêm các mốc trung gian `epoch{0,5,10,...}.pt`.

### 9.2. Tầng 2 — Domain-Aware Validation Checkpoint Selection (`select_best_checkpoint_by_val`)
Sau khi Stage B kết thúc, pipeline đánh giá lại tập ứng viên gồm `{best.pt, last.pt, 3 tệp epoch*.pt mới nhất}` (tổng **5 ứng viên / mô hình**) ở **FP32 (`half = False`, `classes = [0]`)** trên cả ba tập con validation (`val_combined`, `val_chirla`, `val_wisenet`) và tính điểm chọn đa miền đã đăng ký trước:
$$\text{SelectionScore} = 0.5 \times \text{Val\_Macro}_{50/50} + 0.5 \times \text{Val\_Combined\_mAP50-95}$$
trong đó $\text{Val\_Macro}_{50/50} = \frac{1}{2}(\text{Val\_CHIRLA} + \text{Val\_WiseNET})$, kèm cờ cảnh báo `chirla_drop_warning = True` nếu CHIRLA val giảm hơn `0,03` so với Baseline V1.

| Mô hình | Ứng viên thắng cuộc | `val_combined` | `val_chirla` | `val_wisenet` | `val_macro_50_50` | **`SelectionScore`** | `chirla_val_drop` | Cảnh báo CHIRLA (`>0,03`) | Ứng viên hạng 2 (`SelectionScore`) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| **YOLOv8n** | **`best.pt`** (ep 24) | 0,7027 | 0,7691 | 0,4027 | 0,5859 | **0,644301** | −0,0684 *(tăng)* | `False` | `epoch30.pt` (`0,643511`) |
| **YOLOv8m** | **`best.pt`** (ep 3) | 0,7588 | 0,8341 | 0,4211 | 0,6276 | **0,693219** | +0,0001 | `False` | `epoch10.pt` (`0,681847`) |
| **YOLOv8x** | **`best.pt`** (ep 22) | 0,7687 | 0,8449 | 0,4197 | 0,6323 | **0,700478** | **+0,0306** | **`True`** | `epoch20.pt` (`0,699561`) |

**Phát hiện đáng chú ý từ bảng chọn checkpoint:**
- Ở cả 3 mô hình, `best.pt` vượt qua `last.pt` và mọi checkpoint `epoch*.pt`, chứng tỏ Early Stopping đã ngăn việc dùng các trọng số muộn kém tổng quát hơn (`last.pt` thấp hơn `best.pt` từ `0,0010` đến `0,0168` điểm `SelectionScore`).
- Riêng trên `YOLOv8x`, `epoch25.pt` đạt `val_wisenet = 0,4367` và `val_macro = 0,6359` cao hơn `best.pt` (`0,4197` / `0,6323`), nhưng lại giảm CHIRLA val sâu hơn (`0,0403` vs `0,0306`), nên hàm điểm kết hợp `0.5*Macro + 0.5*Combined` đã chọn `best.pt` (`0,7005` vs `0,6989`) để giữ cân bằng hơn.
- `best.pt` thắng cuộc được đồng bộ nguyên tử (`atomic_sync_file` + SHA-256) vào `/runs/models/{model}/best.pt` để dùng làm checkpoint duy nhất đánh giá trên Test (Phase 03 & Phase 04).

---

## CHƯƠNG 10 — THỜI GIAN VÀ TÀI NGUYÊN HUẤN LUYỆN

Bảng đối chiếu đầy đủ giữa thời gian đồng hồ tường (`meta_a/b.duration_seconds` trong `final_result.json`) và thời gian thuần trong `results.csv` (`time`):

| Mô hình | Physical Batch / Accum | Stage A (Wall / CSV thuần) | Stage B (Wall / CSV thuần) | **Tổng Wall Time** | Số ep (A + B) | TB phút / ep Stage B | Val/Infer Peak VRAM *(đã log)* | Train Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **YOLOv8n** | `32 / 1×` | 29,69 m / 3,25 m* | 44,10 m / 43,68 m | **73,79 phút** | 3 + 36 = **39** | **1,22 phút/ep** | `355,35 MB` (val b=16) / `64,68 MB` (infer b=1) | *Chưa log vào CSV* |
| **YOLOv8m** | `16 / 2×` | 8,66 m / 8,06 m | 62,47 m / 61,72 m | **71,14 phút** | 3 + 15 = **18** | **4,16 phút/ep** | `983,61 MB` (val b=16) / `453,16 MB` (infer b=1) | *Chưa log vào CSV* |
| **YOLOv8x** | `8 / 4×` | 20,12 m / 19,17 m | 323,06 m / 321,66 m | **343,19 phút** | 3 + 34 = **37** | **9,50 phút/ep** | `1.859,66 MB` (val b=16) / `1.134,50 MB` (infer b=1) | `~7,45 GB` *(console ep 3)* |

*\*Giải thích chênh lệch Stage A của `YOLOv8n` (`29,69 phút` wall vs `3,25 phút` CSV thuần):* `YOLOv8n` là mô hình chạy đầu tiên trên Modal Volume `/data` mới khởi tạo, nên `meta_a.duration_seconds` bao gồm khoảng `~26,4 phút` quét và tạo tệp `.cache` nhãn lần đầu cho `16.768` ảnh train + `2.729` ảnh val trên hệ thống tệp mạng. Từ `YOLOv8m` và `YOLOv8x` trở đi, `.cache` đã tồn tại nên chi phí khởi động chỉ còn `~0,6–1,0 phút`.

- **Tổng thời gian GPU huấn luyện 3 mô hình:** `73,79 + 71,14 + 343,19 = 488,12 phút` (**8,14 giờ** GPU NVIDIA L4).
- **Ghi chú về chi phí Modal và Train Peak VRAM:** Hóa đơn thực tế (USD) từ Modal dashboard không được lưu trong tệp artifact dự án (chỉ có mức giá tham chiếu `~$0,80/giờ` ghi chú trong mã nguồn `modal_finetune_yolov8.py`, tương ứng ước tính tham khảo ~\$6,5 cho 8,14 giờ GPU, **chưa xác minh qua hóa đơn thực tế**). Tương tự, `results.csv` của Ultralytics không ghi cột GPU VRAM lúc train; do đó Train Peak VRAM của `YOLOv8n` và `YOLOv8m` được ghi nhận trung thực là `NOT_LOGGED`, còn `YOLOv8x` chỉ có một điểm quan sát console ở epoch 3 (`7,45 GB` trên `22,08 GB` L4).

![Hình 11. Thời gian huấn luyện thực tế trên NVIDIA L4](assets/phase03/11_training_duration.svg)
*Hình 11. Phân rã thời gian huấn luyện thực tế (phút) giữa Stage A và Stage B trên NVIDIA L4 cho cả ba mô hình.*

---

## CHƯƠNG 11 — KẾT QUẢ TRƯỚC VÀ SAU FINE-TUNING

Để đảm bảo công bằng tuyệt đối về phần cứng và giao thức (cùng NVIDIA L4, FP32, `imgsz=640`, `Ultralytics 8.4.220`), bảng dưới đây sử dụng **số liệu đánh giá cuối chính thức của Phase 04** (`research_data/phase04_final/six_model_comparison.csv` & `before_after_comparison.csv`), đồng thời ghi chú đối chiếu tính nhất quán với kết quả tự báo cáo của Phase 03 (`finetune_modal/reports/FINETUNE_REPORT.md`):

### 11.1. Bảng tổng hợp Test `mAP50-95` trước và sau Fine-tuning (NVIDIA L4, `1.992` ảnh)

| Model | Combined Before | Combined After | $\Delta$ Comb (pp / %) | CHIRLA Before | CHIRLA After | $\Delta$ CHIRLA (pp / %) | WiseNET Before | WiseNET After | $\Delta$ WiseNET (pp / %) | Macro 50/50 (Before → After) |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---|
| **YOLOv8n** | 0,5659 | **0,6280** | **+0,0621 (+10,97%)** | 0,6524 | **0,6724** | **+0,0200 (+3,06%)** | 0,3960 | **0,5111** | **+0,1151 (+29,05%)** | `0,5242 → 0,5917` (**+12,88%**) |
| **YOLOv8m** | 0,7144 | **0,7236** | **+0,0092 (+1,28%)** | **0,8518** | 0,7825 | −0,0693 (−8,14%) | 0,3988 | **0,5189** | **+0,1202 (+30,13%)** | `0,6253 → 0,6507` (**+4,07%**) |
| **YOLOv8x** | **0,7585** | 0,7373 | −0,0212 (−2,79%) | **0,9003** | 0,8004 | −0,0998 (−11,09%) | 0,4032 | **0,5183** | **+0,1151 (+28,55%)** | `0,6517 → 0,6594` (**+1,17%**) |

### 11.2. So sánh `mAP50`, `Precision`, `Recall` và đối chiếu Phase 03 vs Phase 04

| Model | Combined `mAP50` (Before → After) | Combined Precision (Before → After) | Combined Recall (Before → After) | Combined F1 (Before → After) | Đối chiếu Phase 03 vs Phase 04 (`After mAP50-95`) |
|---|---|---|---|---|---|
| **YOLOv8n** | `0,8781 → 0,8718` (−0,72%) | `0,9051 → 0,8534` (−5,71%) | `0,7550 → 0,8807` (**+16,64%**) | `0,8233 → 0,8668` | Phase 03: `0,627912` \| Phase 04: `0,628001` ($\Delta = 0,000089$) |
| **YOLOv8m** | `0,9396 → 0,9241` (−1,65%) | `0,9048 → 0,8968` (−0,89%) | `0,8938 → 0,8917` (−0,23%) | `0,8993 → 0,8942` | Phase 03: `0,723600` \| Phase 04: `0,723600` (khớp tuyệt đối) |
| **YOLOv8x** | `0,9527 → 0,9294` (−2,44%) | `0,9430 → 0,8982` (−4,75%) | `0,8877 → 0,9156` (**+3,15%**) | `0,9145 → 0,9068` | Phase 03: `0,737334` \| Phase 04: `0,737334` (khớp tuyệt đối) |

*Ghi chú minh bạch:* Phase 03 so sánh các mô hình FT chạy trên NVIDIA L4 với mốc baseline lịch sử chạy trên Colab T4 (`BASELINE_V1_REFERENCE`), trong khi Phase 04 chạy lại cả 6 mô hình trên cùng NVIDIA L4 — sai khác số học giữa hai báo cáo gần như bằng 0 (`≤ 0,0001` cho `mAP50-95`), khẳng định độ tái lập cao của giao thức đánh giá.

![Hình 7. Combined Test mAP50-95: Trước vs Sau Fine-tuning](assets/phase03/07_combined_before_after.svg)
*Hình 7. So sánh Combined Test mAP50-95 (`1.992` ảnh) trước và sau fine-tuning trên NVIDIA L4.*

![Hình 8. CHIRLA Test mAP50-95: Trước vs Sau Fine-tuning](assets/phase03/08_chirla_before_after.svg)
*Hình 8. So sánh CHIRLA Test mAP50-95 (`1.503` ảnh): `YOLOv8n` tăng nhẹ, trong khi `YOLOv8m` và `YOLOv8x` giảm.*

![Hình 9. WiseNET Test mAP50-95: Trước vs Sau Fine-tuning](assets/phase03/09_wisenet_before_after.svg)
*Hình 9. So sánh WiseNET Test mAP50-95 (`489` ảnh): cả ba họ tăng đồng loạt `+0,1151` đến `+0,1202` (`+28,55%` đến `+30,13%`).*

![Hình 10. Macro 50/50 Test mAP50-95: Trước vs Sau Fine-tuning](assets/phase03/10_macro_50_50_before_after.svg)
*Hình 10. So sánh chỉ số cân bằng đa miền Macro 50/50 mAP50-95: cả ba mô hình fine-tuned đều vượt đối thủ pretrained.*

![Hình 12. Đánh đổi miền CHIRLA vs WiseNET](assets/phase03/12_chirla_wisenet_tradeoff.svg)
*Hình 12. Không gian đánh đổi 2D giữa CHIRLA Test mAP50-95 và WiseNET Test mAP50-95 kèm các đường đồng mức Macro 50/50. Mũi tên thể hiện hướng dịch chuyển từ Pretrained sang Fine-tuned.*

---

## CHƯƠNG 12 — PHÂN TÍCH CATASTROPHIC FORGETTING VÀ DOMAIN TRADE-OFF

Để tránh suy diễn chủ quan chỉ từ chênh lệch `mAP50-95`, chương này tách biệt nghiêm ngặt 4 tầng lập luận dựa trên dữ liệu thực đo từ `research_data/phase04_final/evaluations/*/error_diagnostics.json` (`@conf = 0.25, iou_match = 0.50`).

### 12.1. Quan sát định lượng đã đo được
1. **Sự phân kỳ theo quy mô mô hình:**
   - `YOLOv8n` cải thiện **cả hai nguồn**: CHIRLA `+0,0200`, WiseNET `+0,1151`, CHIRLA Small Recall nhảy từ `32,24% → 85,86%`, WiseNET Small Recall `56,12% → 75,32%`. Do `B-N` ban đầu thiếu năng lực phát hiện người nhỏ trên cả hai miền, fine-tuning mang lại lợi ích ròng ở mọi phía.
   - `YOLOv8m` và `YOLOv8x` tăng mạnh WiseNET (`+0,1202` và `+0,1151`) nhưng giảm CHIRLA `mAP50-95` (`−0,0693` và `−0,0998`).
2. **Tách biệt phát hiện (Recall @ IoU=0,50) với định vị chặt (IoU ≥ 0,75) trên `B-X → FT-X`:**
   - Trên **CHIRLA (`4.921` GT boxes)**: `FT-X` có **Recall cao hơn `B-X`** (`0,9569` vs `0,9466`; FN giảm từ `263 → 212`; riêng CHIRLA Small Recall nhảy từ **`71,88% → 92,93%`**). Tuy nhiên, `mean_matched_iou` giảm từ **`0,9505 → 0,9006`**, tỷ lệ hộp khớp đạt **`IoU ≥ 0,75` giảm từ `94,98% → 87,64%` (`−7,34 pp`)**, và số FP tăng từ `485 → 877` (Precision giảm `0,9057 → 0,8430`).
   - Trên **WiseNET (`1.360` GT boxes)**: Chiều biến thiên **đảo ngược hoàn toàn** — `mean_matched_iou` tăng từ `0,7451 → 0,7856`, tỷ lệ **`IoU ≥ 0,75` tăng mạnh từ `53,04% → 65,16%` (`+12,12 pp`)**, Recall tăng `0,8596 → 0,8949` (FN giảm `191 → 143`), và FP giảm (`302 → 284`).
3. **Phân rã theo từng camera trên `B-X → FT-X`:**
   - Sự sụt giảm `IoU ≥ 0,75` trên CHIRLA tập trung cực mạnh ở **`chirla/camera_4`**: `mean_matched_iou` tụt từ **`0,9819 → 0,7414`** và `IoU ≥ 0,75` tụt **`99,48% → 58,95%` (`−40,53 pp`)**, mặc dù `F1@0,50` trên chính `camera_4` lại **tăng** (`0,8938 → 0,9168`, FP giảm `92 → 62`)!
   - Ngược lại, `chirla/camera_2` hầu như không đổi (`IoU ≥ 0,75: 99,88% → 99,88%`), `chirla/camera_5` cải thiện mạnh (`F1: 0,8783 → 0,9884`, `IoU ≥ 0,75: 96,39% → 98,82%`), và **cả 5/5 camera WiseNET (`SmartCamera_1..5`) đều tăng `IoU ≥ 0,75`**.

### 12.2. Các giả thuyết giải thích
- **Giả thuyết H1 (Annotation-style compromise & CHIRLA YOLOv8x-init bias):** Nhãn gốc CHIRLA được khởi tạo bởi chính `YOLOv8x` pretrained, khiến `B-X` đạt mức tương thích siêu chặt (`0,9819` trên `camera_4`). Khi fine-tuning đồng thời với nhãn thủ công WiseNET (có biên khung rộng/khác biệt hơn), đầu hồi quy DFL của `FT-M/FT-X` dịch chuyển về quy ước trung dung, làm tụt điểm trên dải `IoU 0,75–0,95` của CHIRLA trong khi nâng mạnh dải này trên WiseNET.
- **Giả thuyết H2 (Domain-specific representation shift / partial forgetting):** Việc mở khóa toàn mạng (`freeze = 0`) với `batch = 8` trên `YOLOv8x` (tạo nhiễu BatchNorm lớn hơn) và phân bố camera train khác biệt ở `camera_4` có thể làm thay đổi nhẹ các đặc trưng trích xuất biên ở góc máy gần.
- **Giả thuyết H3 (Unlabeled true persons trên tập positive-only):** Một phần trong lượng FP tăng thêm của `FT-X` trên `camera_1` (`111 → 366`) và `camera_3` (`260 → 448`) có thể là người thật bị bỏ sót trong GT gốc (vì Visual Review bị bỏ qua).

### 12.3. Mức độ bằng chứng hỗ trợ và những điều CHƯA thể kết luận
- **Bằng chứng mạnh hỗ trợ H1:** Thực tế `B-X` đạt `0,9819` IoU trên `camera_4`, `FT-X` tăng `F1@0,50` nhưng giảm `40,53 pp` ở `IoU ≥ 0,75` trên đúng camera đó, đồng thời tăng `IoU ≥ 0,75` trên 5/5 camera WiseNET.
- **Những điều CHƯA thể kết luận dứt khoát:**
  1. **Không thể khẳng định đã chứng minh hoàn toàn H1 hay loại trừ hoàn toàn catastrophic forgetting** chỉ từ phép đo trên CHIRLA + WiseNET, vì dự án chưa chạy thực nghiệm kiểm soát (ablation) fine-tuning riêng lẻ từng miền (CHIRLA-only vs WiseNET-only) và chưa đánh giá trên **tập person validation ngoài miền độc lập** (như COCO val2017 person).
  2. **Không thể kết luận bản chất mọi FP tăng thêm trên `camera_1/3`** là lỗi dự đoán sai hay lỗi thiếu nhãn GT khi chưa kiểm định trực quan toàn bộ mẫu lỗi.

<!-- ---

## CHƯƠNG 13 — PHÂN TÍCH TRƯỜNG HỢP DỰ ĐOÁN

Dựa trên 7 lưới ảnh định tính thực tế (7-panel: GT + 6 mô hình `B-N, FT-N, B-M, FT-M, B-X, FT-X`) đã kết xuất trên tập Test ở Phase 04 (`research_data/phase04_final/predictions/`), các nhóm hành vi đặc trưng sau được ghi nhận:

1. **Người nhỏ / ở xa hành lang (`CHIRLA` & `WiseNET`):** Các mô hình fine-tuned (`FT-N/M/X`) cải thiện vượt bậc độ phủ ở cuối hành lang (`CHIRLA Small Recall`: `B-N 32,2% → FT-N 85,9%`, `B-X 71,9% → FT-X 92,9%`; `WiseNET Small Recall`: `B-N 56,1% → FT-N 75,3%`, `B-X 73,0% → FT-X 81,4%`).
   - Minh họa thực tế: [`01_chirla_small_far.png`](../../research_data/phase04_final/predictions/01_chirla_small_far.png) và [`03_wisenet_small_far.png`](../../research_data/phase04_final/predictions/03_wisenet_small_far.png).
2. **Đông người và che khuất một phần (`Crowded`):** Trên cả hai miền, các mô hình FT duy trì khả năng tách đối tượng chồng lấp tốt, giảm FN trong cảnh nhiều người di chuyển cùng lúc.
   - Minh họa thực tế: [`02_chirla_crowded.png`](../../research_data/phase04_final/predictions/02_chirla_crowded.png) và [`04_wisenet_crowded.png`](../../research_data/phase04_final/predictions/04_wisenet_crowded.png).
3. **Người bị cắt biên khung hình (`Edge-clipped` trên WiseNET):** Mô hình pretrained thường cắt thiếu hoặc bỏ sót người mới bước vào mép khung hình SmartCamera; sau fine-tuning, khung dự đoán khớp sát quy ước GT WiseNET hơn.
   - Minh họa thực tế: [`05_wisenet_edge_clipped.png`](../../research_data/phase04_final/predictions/05_wisenet_edge_clipped.png).
4. **Trường hợp Pretrained vượt Fine-tuned (`CHIRLA`) vs Fine-tuned vượt Pretrained (`WiseNET`):**
   - Trên CHIRLA ([`06_chirla_pretrained_better_than_ft.png`](../../research_data/phase04_final/predictions/06_chirla_pretrained_better_than_ft.png)), có thể quan sát trực tiếp hiện tượng `FT-M/FT-X` có biên khung hơi lệch nhẹ so với GT hoặc sinh thêm FP ở vùng nền/bóng người so với `B-X`.
   - Trên WiseNET ([`07_wisenet_ft_better_than_pretrained.png`](../../research_data/phase04_final/predictions/07_wisenet_ft_better_than_pretrained.png)), mô hình FT khắc phục đồng thời cả lỗi bỏ sót (FN) và lỗi lệch biên rộng (bbox mismatch) của bản pretrained.

---

## CHƯƠNG 14 — HẠN CHẾ VÀ TÍNH TÁI LẬP

### 14.1. Các hạn chế phương pháp luận và dữ liệu
1. **Dataset positive-only (`0` ảnh negative):** Không thể đo trực tiếp tỷ lệ false positive trên khung hình hoàn toàn trống không có người.
2. **Rủi ro chất lượng nhãn & Visual Review bị bỏ qua (`SKIPPED_BY_USER`):** Độ tin cậy nhãn chưa được kiểm duyệt trực quan thủ công trên mẫu đại diện trước khi khóa V2.
3. **Mất cân bằng nguồn (`80,6% / 19,4%`) và khác biệt quy ước nhãn:** Chỉ thực nghiệm chế độ `Natural`; chưa chạy thử nghiệm so sánh với chế độ `Balanced 60/40` đã cài đặt sẵn.
4. **Số lượng recording group độc lập còn hạn chế:** Chỉ có `2` group validation và `2` group test mỗi nguồn, nằm trong cùng hệ thống tòa nhà/camera của CHIRLA và WiseNET — chưa chứng minh độ tổng quát ngoài tòa nhà (cross-building generalization).
5. **Chỉ chạy 1 seed duy nhất (`seed = 42`) và 1 bộ cấu hình hyperparameter:** Không có khoảng tin cậy đa seed ($\text{mean} \pm \text{std}$ qua 3–5 seed) và chưa chạy ablation cho `lr0`, `freeze`, hay `box/dfl` loss weight.
6. **Ảnh hưởng từ nhãn CHIRLA hỗ trợ bởi YOLOv8x:** Gây thiên lệch tự tương thích có lợi cho `B-X` khi đánh giá thuần trên CHIRLA.
7. **Nguy cơ quên kiến thức ngoài miền chưa được đo trực tiếp:** Tầng đầu ra 1 lớp không còn giữ 79 lớp COCO khác; khả năng giữ độ chính xác lớp `person` trên COCO val2017 chưa được kiểm định.
8. **Giới hạn phần cứng & log:** Toàn bộ huấn luyện thực hiện trên `1× NVIDIA L4`; Peak VRAM lúc train không được ghi tự động vào `results.csv` (`YOLOv8n/m`: `NOT_LOGGED`).

### 14.2. Tính tái lập (Reproducibility)
- Mọi thành phần đều được khóa phiên bản và băm SHA-256: `dataset_hash`, `args.yaml`, `stage_meta.json`, `environment.json`, và SHA-256 của toàn bộ 6 checkpoint (`best.pt`, `last.pt`).
- Mã nguồn huấn luyện được kiểm thử tự động (`tests/test_finetune.py`, `58 passed` toàn dự án).
- Ghi nhận trung thực: `YOLOv8x` Stage B đã chạy qua cơ chế `resume=True` từ `last.pt` (giữ nguyên `seed=42`, `deterministic=True`, optimizer & scheduler state).

---

## CHƯƠNG 15 — KẾT LUẬN

Trả lời trực tiếp 10 câu hỏi nghiên cứu cốt lõi của Phase 03:

1. **Chiến lược fine-tuning đã sử dụng là gì?** Fine-tuning hai giai đoạn (Stage A đóng băng backbone `freeze = 10` trong 3 epoch → Stage B mở khóa toàn mạng `freeze = 0` tối đa 45 epoch) với `AdamW`, `cos_lr = True`, `AMP`, batch hiệu dụng cố định `nbs = 32` và chọn checkpoint đa miền trên Validation.
2. **Stage A/B hoạt động ra sao?** Stage A thích nghi nhanh đầu phân loại 1 lớp trong 3 epoch mà không gây sốc gradient vào backbone; Stage B khởi tạo mới optimizer/cosine LR với `lr0 = 5e-5` và `warmup = 3.0`, dừng sớm chính xác sau `patience = 12` epoch không cải thiện fitness trên cả 3 mô hình.
3. **Hyperparameter nào có ảnh hưởng quan trọng?** Tốc độ học thấp (`5e-5` ở Stage B), `AdamW` tường minh (chặn `auto`), `nbs = 32` (cân bằng batch hiệu dụng qua tích lũy gradient), `patience = 12` (ngăn overfitting ở `YOLOv8m` ngay từ ep 15 và `YOLOv8x` ở ep 34), và tắt các augmentation phá vỡ hình học camera cố định (`flipud/degrees/shear/mixup = 0.0`, `mosaic = 0.2`).
4. **Mô hình nào học ổn định nhất?** **`YOLOv8n`** học ổn định nhất: cải thiện đều đặn suốt 24 epoch Stage B (`val mAP50-95` từ `0,6228 → 0,7027`), tăng đồng thời cả CHIRLA (`+0,0200`) lẫn WiseNET (`+0,1151`), không kích hoạt cảnh báo `chirla_drop_warning`.
5. **Mô hình nào cải thiện tốt nhất?** Về mức tăng ròng sau fine-tuning, **`YOLOv8n`** cải thiện mạnh nhất (`+0,0621` / `+10,97%` Combined, `+0,0675` / `+12,88%` Macro 50/50, `+16,64%` Recall). Về đỉnh chất lượng tuyệt đối sau fine-tuning, **`FT-X`** đạt đỉnh Macro 50/50 (`0,6594`) và Recall (`0,9156`), còn **`FT-M`** đạt đỉnh WiseNET (`0,5189`) và là điểm cân bằng Pareto tối ưu.
6. **WiseNET cải thiện bao nhiêu?** Cải thiện đồng loạt và đặc biệt lớn ở cả 3 họ trên Test NVIDIA L4: **`+0,1151` (`+29,05%`)** ở `YOLOv8n`, **`+0,1202` (`+30,13%`)** ở `YOLOv8m`, và **`+0,1151` (`+28,55%`)** ở `YOLOv8x`.
7. **Vì sao kết quả CHIRLA có sự đánh đổi?** Trên `FT-M/FT-X`, suy giảm CHIRLA `mAP50-95` (`−0,0693` và `−0,0998`) xuất phát chủ yếu từ sự **giảm tỷ lệ hộp có `IoU ≥ 0,75`** (tập trung ở `chirla/camera_4`: `99,48% → 58,95%`) trong bối cảnh GT CHIRLA ban đầu được tạo hỗ trợ bởi `YOLOv8x` pretrained, còn fine-tuning kéo đầu hồi quy dung hòa với nhãn thủ công WiseNET; thực tế Recall và phát hiện người nhỏ trên CHIRLA của `FT-X` đều **tăng**.
8. **Có thể khẳng định đã ngăn catastrophic forgetting không?** **Không thể khẳng định tuyệt đối.** Chiến lược hai giai đoạn đã giúp giữ `Macro 50/50` tăng ở cả 3 mô hình và giữ Recall cao, nhưng việc CHIRLA `mAP50-95` giảm ở `m/x` và việc chưa đánh giá trên tập person ngoài miền độc lập (như COCO val2017) khiến không thể tuyên bố đã loại trừ hoàn toàn catastrophic forgetting.
9. **Fine-tuning có thực sự tốt hơn pretrained trong mọi tiêu chí không?** **Không.** Fine-tuning vượt trội toàn diện ở `YOLOv8n`, vượt trội mạnh trên WiseNET và `Macro 50/50` ở cả 3 họ, nhưng `B-X` pretrained vẫn cao hơn `FT-X` trên Combined `mAP50-95` (`0,7585` vs `0,7373`), CHIRLA `mAP50-95` (`0,9003` vs `0,8004`) và Precision (`0,9430` vs `0,8982`).
10. **Bài học kỹ thuật và khuyến nghị cho thực nghiệm tiếp theo:**
    - Trong **Phase 05 (Quantization)**, ưu tiên lượng tử hóa FP16/INT8 trên **`FT-X`** (ứng viên chính) và **`FT-M`** (đối chứng cân bằng Pareto), sử dụng tập Validation cho hiệu chuẩn INT8.
    - Cho các vòng cải tiến mô hình tương lai (sau chuỗi Phase 05): thử nghiệm ablation **Balanced 60/40**, tăng `patience` hoặc hạ `lr0` Stage B cho `YOLOv8m/x` (`2e-5`), kiểm định trực quan lỗi `chirla/camera_4`, bổ sung tập negative và đánh giá ngoài miền COCO person val.

---

## TÀI LIỆU THAM KHẢO

1. Ultralytics Documentation — *Model Training (`train` mode)*: [https://docs.ultralytics.com/modes/train/](https://docs.ultralytics.com/modes/train/)
2. Ultralytics Documentation — *Finetuning Guide (Freezing, AdamW, Cosine LR)*: [https://docs.ultralytics.com/guides/finetuning-guide/](https://docs.ultralytics.com/guides/finetuning-guide/)
3. Ultralytics Documentation — *Configuration & Hyperparameters (`cfg`)*: [https://docs.ultralytics.com/usage/cfg/](https://docs.ultralytics.com/usage/cfg/)
4. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization (AdamW)*. ICLR 2019.
5. Domínguez-Dáger, B., Escalona, F., Gomez-Donoso, F., & Cazorla, M. (2025). *CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis*. arXiv:2502.06681.
6. Marroquin, R., Dubois, J., & Nicolle, C. (2019). *WiseNET: An indoor multi-camera multi-space dataset with contextual information and annotations for people detection and tracking*. Data in Brief, 27, 104654.
7. Báo cáo nội bộ dự án:
   - [CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md](CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md)
   - [YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md](YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md)
   - [PHASE04_SIX_MODEL_FINAL_EVALUATION.md](PHASE04_SIX_MODEL_FINAL_EVALUATION.md)
   - [FINETUNE_REPORT.md](../../research_data/finetune_modal/reports/FINETUNE_REPORT.md) -->
