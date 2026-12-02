# NGHIÊN CỨU ĐÁNH GIÁ, TINH CHỈNH VÀ TỐI ƯU HÓA MÔ HÌNH YOLOv8 CHO BÀI TOÁN PHÁT HIỆN NGƯỜI TRÊN BỘ DỮ LIỆU CHIRLA VÀ WISENET

---

## 1. TÓM TẮT NGHIÊN CỨU

Nghiên cứu này giải quyết bài toán phát hiện toàn thân người một lớp (`0: person`) trong môi trường giám sát đa camera trong nhà, nơi các mô hình phát hiện đối tượng tổng quát thường gặp suy giảm hiệu năng do lệch miền góc máy, kích thước đối tượng nhỏ và khác biệt quy ước gán nhãn. Nghiên cứu xây dựng bộ dữ liệu kết hợp **CHIRLA + WiseNET V2** gồm **21.489 ảnh** (`56.493` khung giới hạn, 100% ảnh dương) chia độc lập theo nhóm quay (`16.768` Train, `2.729` Validation, `1.992` Test), sau đó thực hiện chuỗi thực nghiệm thống nhất trên ba quy mô kiến trúc **YOLOv8n**, **YOLOv8m** và **YOLOv8x** gồm: đánh giá tiền huấn luyện COCO, tinh chỉnh hai giai đoạn (two-stage fine-tuning), so sánh công bằng sáu mô hình FP32 và lượng tử hóa sau huấn luyện **NVIDIA TensorRT FP16/INT8 (PTQ)** trên cùng GPU **NVIDIA L4**.

Kết quả thực nghiệm trên tập Test (`1.992` ảnh) cho thấy các mô hình COCO tiền huấn luyện đạt độ chính xác cao trên CHIRLA (`mAP50-95` từ `0,6524` đến `0,9003`) nhưng bị chặn quanh ngưỡng `0,40` trên WiseNET (`0,3960`–`0,4032`) bất kể quy mô mạng. Tinh chỉnh hai giai đoạn giúp nâng mạnh độ chính xác trên WiseNET ở cả ba họ (`+0,1151` đến `+0,1202` điểm phần trăm, tương đương `+28,55%` đến `+30,13%`) và cải thiện nhất quán chỉ số cân bằng đa miền **Macro 50/50** (`YOLOv8n`: `+12,88%`, `YOLOv8m`: `+4,07%`, `YOLOv8x`: `+1,17%`), dù xuất hiện đánh đổi giảm `mAP50-95` trên CHIRLA ở `YOLOv8m` (`−0,0693`) và `YOLOv8x` (`−0,0998`) do dịch chuyển độ khít khung ở ngưỡng `IoU ≥ 0,75`. Sau lượng tử hóa TensorRT cho `FT-M` và `FT-X` (hiệu chuẩn INT8 trên 800 ảnh Train phân tầng 400/400), `FT-X::trt_int8` đạt **`152,46 FPS`** (`6,56 ms`, tăng tốc `2,80×` so với `FT-X` PyTorch FP32), dung lượng `92,53 MB`, bộ nhớ GPU TensorRT `126 MiB`, giữ `Macro 50/50 = 0,6577` (`−0,0017`) và đạt `WiseNET mAP50-95 = 0,5210` cao nhất trong 10 cấu hình; trong khi `FT-M::trt_int8` đạt tốc độ cao nhất **`210,76 FPS`** (`4,75 ms`, `Macro = 0,6369`). Nghiên cứu khẳng định không tồn tại một cấu hình đơn lẻ tối ưu cho mọi tiêu chí, song kết hợp tinh chỉnh đa miền với lượng tử hóa TensorRT mở rộng đáng kể biên đánh đổi độ chính xác–tốc độ cho triển khai giám sát thời gian thực.

---

## 2. GIỚI THIỆU

Phát hiện người (person detection) là bước nền tảng trong các hệ thống giám sát an ninh, phân tích lưu lượng di chuyển và quản lý tòa nhà thông minh. Khác với ảnh đời thường trong các tập chuẩn như MS COCO, dữ liệu từ mạng camera giám sát cố định trong nhà có nhiều đặc thù gây khó khăn cho bộ phát hiện đối tượng: góc nhìn trên cao tạo biến dạng phối cảnh mạnh, nền tĩnh lặp lại liên tục, ánh sáng nhân tạo không đồng đều, người thường xuyên bị che khuất một phần bởi bàn ghế hoặc khung cửa, và sự chênh lệch lớn về kích thước giữa người ở gần camera với người ở cuối hành lang.

Bên cạnh các yếu tố thị giác, bài toán chuyển miền (domain shift) giữa các hệ thống camera khác nhau đặt ra thách thức đáng kể. Khi kết hợp hai nguồn dữ liệu độc lập là **CHIRLA** và **WiseNET**, sự khác biệt về độ phân giải cảm biến, phân bố tỷ lệ khung hình, mật độ đối tượng nhỏ và đặc biệt là quy trình tạo nhãn (bán tự động hỗ trợ bởi mô hình ở CHIRLA so với gán nhãn thủ công định kỳ ở WiseNET) có thể tạo ra sự đánh đổi trực tiếp khi huấn luyện chung. Đồng thời, trong môi trường triển khai thực tế xử lý nhiều luồng camera đồng thời trên GPU tầm trung, mô hình không chỉ cần độ chính xác cao mà còn phải đáp ứng yêu cầu chặt chẽ về độ trễ suy luận, thông lượng (FPS), bộ nhớ GPU (VRAM) và kích thước tệp triển khai.

Xuất phát từ các yêu cầu trên, nghiên cứu xác lập năm mục tiêu thực nghiệm có hệ thống:
1. Xây dựng và khóa một bộ dữ liệu giám sát đa camera chuẩn hóa, chống rò rỉ dữ liệu theo nhóm quay từ hai nguồn CHIRLA và WiseNET.
2. Đánh giá năng lực nhận diện ban đầu (zero-shot baseline) của ba biến thể tiền huấn luyện COCO (`YOLOv8n`, `YOLOv8m`, `YOLOv8x`) để nhận diện khoảng trống hiệu năng giữa hai miền.
3. Thiết kế và thực thi quy trình tinh chỉnh hai giai đoạn (two-stage fine-tuning) trên dữ liệu kết hợp, đồng thời phân tích định lượng cơ chế cải thiện cũng như các trường hợp suy giảm cục bộ.
4. So sánh công bằng sáu mô hình FP32 (ba mô hình tiền huấn luyện và ba mô hình sau tinh chỉnh) trên cùng phần cứng **NVIDIA L4** về cả độ chính xác lẫn tốc độ và bộ nhớ.
5. Áp dụng lượng tử hóa sau huấn luyện **NVIDIA TensorRT FP16 và INT8 (PTQ)** cho hai mô hình tinh chỉnh chủ lực (`FT-M`, `FT-X`), đánh giá tổng hợp 10 cấu hình trên biên Pareto để đề xuất phương án triển khai phù hợp cho từng nhu cầu.

Phạm vi nghiên cứu được giới hạn nghiêm ngặt ở bài toán phát hiện toàn thân người một lớp (`0: person`), loại bỏ hoàn toàn siêu dữ liệu định danh, theo dõi đa khung (tracking) và nhận diện khuôn mặt.

---

## 3. DỮ LIỆU VÀ PHƯƠNG PHÁP THỰC NGHIỆM

### 3.1. Tổng quan hai nguồn dữ liệu gốc

Nghiên cứu sử dụng hai tập dữ liệu video giám sát đa camera trong nhà có tính bổ trợ cao:
- **CHIRLA** (Domínguez-Dáger et al., 2025; Đại học Alicante, giấy phép CC BY 4.0): gồm 70 video AVI (`596.345` khung hình) từ 7 camera cố định độ phân giải `1080×720` (30 FPS) đặt tại 4 không gian văn phòng/hành lang liên thông. Nhãn `BboxP` (toàn thân người) được tạo bán tự động bằng `YOLOv8x + Deep SORT` kết hợp hiệu chỉnh thủ công qua giao diện đồ họa, đánh số frame bắt đầu từ 1 (`base 1`). Đối tượng chủ yếu thuộc cỡ trung bình (`80,09%` box có diện tích chuẩn hóa từ `1%` đến `<10%` diện tích ảnh).
- **WiseNET** (Marroquin et al., 2019; Đại học Bourgogne, áp dụng điều khoản bảo thủ CC BY-NC-SA 4.0 của gói dữ liệu gốc): gồm 62 video AVI (`121.771` khung hình) từ 6 camera thông minh Raspberry Pi với hai độ phân giải `1280×720` (29–30 FPS) và `640×480` (25 FPS). Nghiên cứu chỉ sử dụng tập nhãn phát hiện thủ công trực tiếp **PD-MAN** theo chu kỳ công bố chính thức mỗi 5 khung hình từ chỉ số 0 (`0, 5, 10, …`), không sử dụng nhãn tự động hay khung nội suy trung gian. WiseNET chứa tỷ lệ đối tượng cỡ nhỏ (`<1%` diện tích ảnh) cao gấp ba lần CHIRLA (`42,53%` so với `13,87%`), đóng vai trò đối trọng độc lập giúp giảm thiểu thiên lệch tự tương thích với họ mô hình YOLOv8.

### 3.2. Quy trình xây dựng và khóa Dataset V2

Từ 132 video AVI gốc, quy trình Dataset Builder V2 sử dụng **106 video hợp lệ** (`58` CHIRLA, `48` WiseNET) và loại `26` video không có ánh xạ nhãn dương sạch. Các nguyên tắc xử lý cốt lõi gồm:
1. **Lấy mẫu theo phân đoạn thời gian và khử trùng cục bộ:** Chọn khung hình phân bố đều theo các khoảng thời gian (temporal bins) để hạn chế lặp khung gần nhau, đạt khoảng cách thời gian trung vị `0,600 s` (CHIRLA train) và `0,200 s` (WiseNET train).
2. **Chính sách chỉ giữ ảnh dương (coverage-aware positive-only):** Không biến các khung thiếu nhãn hoặc nhãn rỗng thành ảnh nền (negative) vì cả hai nguồn gốc đều không cam kết nhãn âm sạch tuyệt đối.
3. **Chuẩn hóa định dạng YOLO:** Chuyển toàn bộ hộp giới hạn về một lớp duy nhất `0 xc yc w h` (giữ nguyên độ phân giải ảnh gốc dưới dạng JPEG chất lượng 94), cắt biên hợp lệ trong `[0, 1]`.
4. **Chia tập độc lập theo nhóm quay (group-level split):** Toàn bộ camera thuộc cùng một phiên quay (`seq_*` ở CHIRLA, `set_*` ở WiseNET) được khóa cứng vào đúng một tập (`Train`, `Validation` hoặc `Test`) để triệt tiêu rò rỉ khung hình xuyên tập.
5. **Kiểm định chất lượng tự động (QA) và khóa toàn vẹn:** Xác minh không có trùng lặp chính xác (exact duplicate) xuyên tập, toàn vẹn ảnh–nhãn và khóa bằng hàm băm SHA-256 (`dataset_hash = e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`).

### 3.3. Thống kê Dataset V2

**Bảng 1.** Thống kê số lượng ảnh, bounding box và nhóm quay của Dataset CHIRLA + WiseNET V2 (nguồn: `dataset_lock.json`, `dataset_info.json`).

| Nguồn dữ liệu | Nhóm quay (Train / Val / Test) | Train (ảnh) | Validation (ảnh) | Test (ảnh) | Tổng ảnh | Tổng GT boxes | Tỷ trọng ảnh |
|---|---|---:|---:|---:|---:|---:|---:|
| **CHIRLA** | `seq_000,004,007,020,024,026` / `002,025` / `001,006` | 13.514 | 2.189 | 1.503 | 17.206 | 44.854 | 80,07% |
| **WiseNET** | `set_1,4,5,6,7,8,9` / `2,10` / `3,11` | 3.254 | 540 | 489 | 4.283 | 11.639 | 19,93% |
| **Tổng cộng** | **13 Train / 4 Val / 4 Test** | **16.768** | **2.729** | **1.992** | **21.489** | **56.493** | **100,00%** |

Tập **Test** gồm `1.992` ảnh và `6.281` nhãn `person`, trong đó CHIRLA đóng góp `4.921` box (`78,35%`) và WiseNET đóng góp `1.360` box (`21,65%`). Sự mất cân bằng xấp xỉ **4 : 1** nghiêng về CHIRLA khiến chỉ số gộp (`Combined mAP`) phản ánh mạnh hiệu năng trên CHIRLA; do đó nghiên cứu bổ sung chỉ số cân bằng hai miền **Macro 50/50**. Ngoài ra, dù kiểm định cấu trúc tự động đạt `PASS`, bước duyệt trực quan thủ công (Human Visual Review) của Dataset V2 ở trạng thái `SKIPPED_BY_USER (NOT_VERIFIED)`, được ghi nhận như một hạn chế chất lượng dữ liệu ở Mục 8.

![Hình 2. Phân bố số lượng ảnh của Dataset V2 theo nguồn dữ liệu và tập chia](assets/complete_study/fig01_dataset_v2_split.svg)
*Hình 2. Phân bố số lượng ảnh Dataset CHIRLA + WiseNET V2 theo nguồn dữ liệu (CHIRLA, WiseNET) và tập chia (Train, Validation, Test).*

### 3.4. Kiến trúc YOLOv8n / YOLOv8m / YOLOv8x và môi trường thực nghiệm

Họ mô hình **YOLOv8** (Ultralytics) áp dụng kiến trúc phát hiện một giai đoạn không dùng hộp neo (anchor-free) gồm ba thành phần: **Backbone** (`tầng 0–9`, CSPDarknet dùng khối `C2f` và `SPPF` trích xuất đặc trưng ở stride `8, 16, 32`), **Neck** (`tầng 10–21`, PAN-FPN kết hợp đặc trưng đa tỷ lệ theo hai chiều), và **Decoupled Detection Head** (`tầng 22`, tách riêng nhánh hồi quy khung giới hạn dùng Distribution Focal Loss — DFL và nhánh phân loại dùng Binary Cross-Entropy). Ba biến thể `n`, `m`, `x` chia sẻ cùng cấu trúc topo nhưng khác nhau về hệ số độ sâu và độ rộng kênh, đại diện cho ba phân khúc nhẹ, trung bình và lớn. Khi tinh chỉnh từ trọng số COCO (`80` lớp) sang `1` lớp `person`, toàn bộ Backbone, Neck và nhánh hồi quy khung được kế thừa, chỉ tầng tích chập đầu ra cuối của nhánh phân loại được thay đổi từ `80` kênh xuống `1` kênh.

**Bảng 2.** Thông số kiến trúc các biến thể YOLOv8 và môi trường phần cứng–phần mềm chính thức (nguồn: `model_specs.csv`, `environment.json`).

| Hạng mục | Thông số xác minh thực tế |
|---|---|
| **YOLOv8n** (`B-N` / `FT-N`) | `3.157.200` / `3.138.003` tham số; `6,25 MB` / `6,19 MB` (`.pt`, FP32) |
| **YOLOv8m** (`B-M` / `FT-M`) | `25.902.640` / `25.856.899` tham số; `49,72 MB` / `49,60 MB` (`.pt`, FP32) |
| **YOLOv8x** (`B-X` / `FT-X`) | `68.229.648` / `68.153.571` tham số; `130,55 MB` / `130,37 MB` (`.pt`, FP32) |
| **GPU chuẩn hóa chính (Phase 03–05)** | Modal Cloud — `1× NVIDIA L4` (Ada Lovelace, `22,08 GB` VRAM), `CUDA 13.2` |
| **GPU lịch sử Baseline ban đầu (Phase 02)** | Google Colab — `1× NVIDIA Tesla T4` (`14,56 GB` VRAM, `CUDA 13.0`); *chỉ dùng tham khảo Validation, không trộn tốc độ T4 vào bảng L4* |
| **Ngăn xếp phần mềm (Phase 03–05)** | Python `3.12.16`, PyTorch `2.15.0+cu132`, Ultralytics `8.4.220`, TensorRT `11.5.0.63`, `nvidia-modelopt 0.48.0`, `onnxruntime-gpu 1.30.0`, ONNX `1.21.0` |

### 3.5. Thiết kế thực nghiệm và giao thức đánh giá thống nhất

Toàn bộ chuỗi thực nghiệm được tổ chức thành năm giai đoạn liên tiếp trên cùng một Dataset V2 đã khóa, tuân thủ nghiêm ngặt quy tắc tách biệt dữ liệu: tập **Train** chỉ dùng để cập nhật trọng số và hiệu chuẩn PTQ INT8; tập **Validation** chỉ dùng cho dừng sớm (Early Stopping), chọn checkpoint và kiểm định cổng TensorRT; tập **Test** hoàn toàn bị cách ly khỏi mọi quyết định huấn luyện hay chọn cấu hình và chỉ dùng cho đo kết quả cuối cùng.

```mermaid
flowchart LR
    P1["Dataset V2 (Khóa SHA-256)<br/>21.489 ảnh / 56.493 boxes"] --> P2["Baseline COCO Zero-Shot<br/>B-N, B-M, B-X (FP32)"]
    P2 --> P3["Fine-tuning 2 Giai đoạn<br/>Stage A (freeze=10) -> Stage B<br/>FT-N, FT-M, FT-X"]
    P3 --> P4["Đánh giá Công bằng 6 Mô hình<br/>NVIDIA L4 (FP32, imgsz=640)<br/>Chẩn đoán lỗi & Pareto"]
    P4 --> P5["TensorRT PTQ (FT-M, FT-X)<br/>FP16 & INT8 (800 ảnh Train Cal)<br/>Đối chiếu 10 cấu hình"]
```
*Hình 1. Sơ đồ quy trình nghiên cứu thực nghiệm thống nhất từ xây dựng dữ liệu đến lượng tử hóa TensorRT.*

**Giao thức đánh giá độ chính xác (áp dụng đồng nhất cho cả 10 cấu hình):** `imgsz = 640`, `conf = 0.001`, `iou = 0.7`, `max_det = 300`, `classes = [0]`, `single_cls = False`, không dùng TTA (`augment = False`). Việc khóa `classes = [0]` với `single_cls = False` đã được kiểm chứng trực tiếp trên 8 ảnh mẫu: loại bỏ hoàn toàn `60 / 149 / 167` dự đoán ngoài lớp `person` (bàn, ghế, màn hình…) của các mô hình COCO 80 lớp xuống còn `0`. Các chỉ số đánh giá gồm:
- **`mAP50` và `mAP50-95`:** Diện tích trung bình dưới đường cong Precision–Recall lần lượt tại ngưỡng `IoU = 0,50` và trung bình trên 10 ngưỡng `IoU ∈ [0,50; 0,95]` bước `0,05` (phản ánh đồng thời khả năng phát hiện và độ khít khung).
- **Precision & Recall:** Trích xuất tại điểm tối ưu F1 (`max-F1`) trên đường cong Precision–Recall trong báo cáo chính; riêng phân tích chẩn đoán lỗi (TP/FP/FN, phân tầng kích thước, tỷ lệ `IoU ≥ 0,75`) sử dụng ngưỡng vận hành cố định `conf = 0,25`, `iou_match = 0,50`.
- **Macro 50/50:** Chỉ số bổ sung gán trọng số bằng nhau cho hai miền nhằm tránh lệch tỷ trọng 4 : 1 của Combined:
  $$\text{Macro}_{50/50} = \frac{1}{2}\left(\text{mAP50-95}_{\text{CHIRLA}} + \text{mAP50-95}_{\text{WiseNET}}\right)$$
- **Độ trễ, FPS và VRAM:** Đo tại `batch = 1`, `imgsz = 640` trên tập cố định **200 ảnh Test** (`150` CHIRLA + `50` WiseNET) nạp sẵn trong RAM (gồm `letterbox preprocess + CPU→GPU + suy luận + NMS`, không gồm giải mã JPEG từ đĩa), lặp `2` lần (`400` lượt đo sau `20` ảnh warmup) có đồng bộ `torch.cuda.synchronize()`.

---

## 4. ĐÁNH GIÁ BASELINE VÀ FINE-TUNING

### 4.1. Năng lực ban đầu của các mô hình COCO tiền huấn luyện

Đánh giá zero-shot ban đầu (xác minh chéo giữa Colab T4 ở Phase 02 và NVIDIA L4 ở Phase 04 với sai khác `≤ 0,0001` về `mAP50-95`) bộc lộ một đặc trưng cấu trúc nổi bật giữa hai nguồn dữ liệu. Trên **CHIRLA Test**, tăng quy mô mô hình từ `B-N` → `B-M` → `B-X` cải thiện mạnh `mAP50-95` từ `0,6524` → `0,8518` → **`0,9003`** (riêng `B-X` đạt `Precision = 0,9699`). Ngược lại, trên **WiseNET Test**, cả ba biến thể đều dừng quanh mức **`0,40`** (`0,3960` → `0,3988` → `0,4032`): tăng gấp `21,61×` số tham số từ `B-N` lên `B-X` chỉ cải thiện vỏn vẹn `+0,0071` điểm phần trăm trên WiseNET dù `mAP50` đạt `0,8458`–`0,8655`. Khoảng cách lên tới `0,4971` điểm giữa CHIRLA và WiseNET ở `B-X` chứng tỏ nút thắt cổ chai trên WiseNET không nằm ở dung lượng mạng, mà ở sự lệch miền định vị (góc máy trên cao, tỷ lệ người nhỏ cao và quy ước khung nhãn thủ công PD-MAN khác COCO).

### 4.2. Chiến lược tinh chỉnh hai giai đoạn

Để thích nghi đồng thời với CHIRLA và WiseNET mà không làm hư hại bộ lọc đặc trưng tổng quát của COCO khi tầng phân loại 1 lớp mới khởi tạo tạo gradient lớn, cả ba mô hình được tinh chỉnh theo chiến lược hai giai đoạn trên phân bố tự nhiên của tập Train (`80,59%` CHIRLA / `19,41%` WiseNET, `seed = 42`, `AMP = True`):
- **Stage A (Conservative adaptation, `3` epoch):** Đóng băng 10 tầng Backbone (`freeze = 10`, chiếm `40,31%`–`45,77%` tham số), chỉ cập nhật Neck và Head bằng `AdamW`, `lr0 = 2×10⁻⁴`, `cos_lr = True`, tắt Mosaic (`mosaic = 0.0`).
- **Stage B (Controlled full fine-tuning, tối đa `45` epoch):** Nạp trọng số tốt nhất của Stage A, mở khóa toàn bộ mạng (`freeze = 0`), khởi tạo mới optimizer `AdamW` và lịch giảm cosine với `lr0 = 5×10⁻⁵`, `lrf = 0,05`, `warmup_epochs = 3,0`, `weight_decay = 5×10⁻⁴`, `patience = 12`, `nbs = 32` (batch hiệu dụng đồng nhất `32` thông qua tích lũy gradient `1× / 2× / 4×`). Tăng cường dữ liệu được tiết chế phù hợp camera cố định: bật `fliplr = 0,5`, biến đổi màu HSV nhẹ, `translate = 0,08`, `scale = 0,35`, `mosaic = 0,2`; tắt hoàn toàn `flipud`, xoay, nghiêng, `mixup` và `copy_paste`.

Checkpoint tốt nhất của mỗi mô hình được chọn hoàn toàn trên tập **Validation** qua hai tầng: Ultralytics lưu `best.pt` theo hàm fitness `0,1·mAP50 + 0,9·mAP50-95`, sau đó kiểm định đa miền 5 ứng viên (`best.pt`, `last.pt`, 3 mốc `epoch*.pt`) bằng điểm `0,5·Val_Macro + 0,5·Val_Combined`. Trên cả ba mô hình, `best.pt` đều thắng điểm tuyệt đối và cả ba đều dừng sớm chính xác theo `patience = 12`.

**Bảng 3.** Cấu hình huấn luyện thực tế và tóm tắt hội tụ Stage A + Stage B trên NVIDIA L4 (nguồn: `args.yaml`, `results.csv`, `finetune_summary.csv`).

| Thông số thực tế | YOLOv8n | YOLOv8m | YOLOv8x |
|---|---|---|---|
| Physical Batch / Gradient Accum (`nbs=32`) | `32` / `1×` | `16` / `2×` | `8` / `4×` |
| Tham số đóng băng Stage A (`freeze=10`) | `1.272.656` (`40,31%`) | `11.855.856` (`45,77%`) | `30.943.120` (`45,35%`) |
| Số epoch thực tế (Stage A + Stage B) | `3 + 36` (`best ep 24`) | `3 + 15` (`best ep 3`) | `3 + 34` (`best ep 22`*) |
| Lý do dừng Stage B | Early Stopping (`patience=12`) | Early Stopping (`patience=12`) | Early Stopping (`patience=12`) |
| Best Val Selection Score (`0,5·Macro + 0,5·Comb`) | `0,6443` (`val_chirla` tăng) | `0,6932` (`drop = 0,0001`) | `0,7005` (`chirla_drop = 0,0306`) |
| Tổng thời gian huấn luyện (Wall time) | `73,79 phút` *(gồm 26,4m tạo `.cache`)* | `71,14 phút` | `343,19 phút` |

*\*Ghi chú:* `YOLOv8x` Stage B đã thực thi thành công cơ chế `resume=True` từ `last.pt` (khôi phục nguyên trạng thái optimizer và cosine LR); `close_mosaic=10` (mốc ep 36/45) thực tế không chạm tới ở `YOLOv8m` (ep 15) và `YOLOv8x` (ep 34). Chi tiết đường cong loss từng epoch được lưu trong báo cáo kỹ thuật Phase 03.

### 4.3. Kết quả trước và sau fine-tuning trên tập Test

**Bảng 4.** So sánh độ chính xác Test `mAP50-95` trước và sau fine-tuning trên cùng NVIDIA L4 (nguồn: `phase04_final/before_after_comparison.csv`).

| Mô hình | Combined Before | Combined After | $\Delta$ Comb (pp / %) | CHIRLA Before | CHIRLA After | $\Delta$ CHIRLA (pp / %) | WiseNET Before | WiseNET After | $\Delta$ WiseNET (pp / %) | Macro 50/50 (Before → After) |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---|
| **YOLOv8n** | 0,5659 | **0,6280** | +0,0621 (+10,97%) | 0,6524 | **0,6724** | +0,0200 (+3,06%) | 0,3960 | **0,5111** | +0,1151 (+29,05%) | `0,5242 → 0,5917` (+12,88%) |
| **YOLOv8m** | 0,7144 | **0,7236** | +0,0092 (+1,28%) | **0,8518** | 0,7825 | −0,0693 (−8,14%) | 0,3988 | **0,5189** | +0,1202 (+30,13%) | `0,6253 → 0,6507` (+4,07%) |
| **YOLOv8x** | **0,7585** | 0,7373 | −0,0212 (−2,79%) | **0,9003** | 0,8004 | −0,0998 (−11,09%) | 0,4032 | **0,5183** | +0,1151 (+28,55%) | `0,6517 → 0,6594` (+1,17%) |

Ba quy luật định lượng hiện lên rõ rệt: (1) **WiseNET tăng đồng loạt `+0,1151` đến `+0,1202` điểm phần trăm (`+28,55%` đến `+30,13%`)** ở cả ba quy mô, đến mức ngay cả `FT-N` (`0,5111`) cũng vượt xa `B-X` (`0,4032`) trên WiseNET; (2) **Macro 50/50 cải thiện ở cả ba họ** và thu hẹp khoảng cách lệch miền `CHIRLA − WiseNET` từ `+0,4971` (`B-X`) xuống `+0,2821` (`FT-X`); và (3) `YOLOv8n` tăng đồng thời cả hai nguồn, trong khi `YOLOv8m` và `YOLOv8x` giảm trên CHIRLA, kéo Combined của `FT-X` thấp hơn `B-X` do CHIRLA chiếm `78,35%` số box Test.

![Hình 3. Combined Test mAP50-95 trước và sau Fine-tuning trên NVIDIA L4](assets/complete_study/fig02_combined_before_after.svg)
*Hình 3. So sánh Combined Test mAP50-95 (`1.992` ảnh) của ba họ YOLOv8n/m/x trước và sau tinh chỉnh (nguồn: `phase04_final/before_after_comparison.csv`).*

![Hình 4. Đánh đổi miền CHIRLA vs WiseNET trước và sau Fine-tuning](assets/complete_study/fig03_chirla_vs_wisenet_tradeoff.svg)
*Hình 4. Hướng dịch chuyển hiệu năng trong không gian 2D (CHIRLA Test mAP50-95 vs WiseNET Test mAP50-95) kèm các đường đồng mức Macro 50/50.*

### 4.4. Phân tích hiện tượng suy giảm CHIRLA trên `FT-M` và `FT-X`

Phân tích lỗi định lượng trên toàn bộ `1.992` ảnh Test tại `@conf = 0,25, iou_match = 0,50` (`error_diagnostics.json`) cho phép tách bạch rạch ròi giữa **quan sát đã đo được**, **giả thuyết giải thích** và **những điều chưa được chứng minh**:

- **Quan sát định lượng thực tế:**
  1. Trên CHIRLA (`4.921` GT boxes), `FT-X` **không bị suy giảm khả năng phát hiện người**: Recall của `FT-X` tăng từ `0,9466 → 0,9569` (`FN` giảm từ `263 → 212`), đặc biệt **Recall đối tượng nhỏ (`Small`, 608 boxes) nhảy từ `71,88% → 92,93%`**.
  2. Tuy nhiên, độ khít khung ở ngưỡng IoU cao trên CHIRLA giảm rõ rệt: `mean_matched_iou` giảm từ `0,9505 → 0,9006`, tỷ lệ khung khớp đạt **`IoU ≥ 0,75` giảm từ `94,98% → 87,64%` (`−7,34 pp`)**, và số FP tăng từ `485 → 877` (Precision giảm `0,9057 → 0,8430`).
  3. Phân rã theo camera cho thấy sụt giảm độ khít tập trung cực mạnh ở **`chirla/camera_4`**: `mean_matched_iou` giảm từ `0,9819 → 0,7414` và `IoU ≥ 0,75` giảm **`99,48% → 58,95%` (`−40,53 pp`)**, mặc dù `F1@0,50` trên chính `camera_4` lại **tăng** (`0,8938 → 0,9168`). Ngược lại, `chirla/camera_2` ổn định (`99,88% → 99,88%`), `chirla/camera_5` cải thiện mạnh (`F1: 0,8783 → 0,9884`), và **cả 5/5 camera WiseNET đều tăng `IoU ≥ 0,75`** (tổng thể `53,04% → 65,16%`, `+12,12 pp`).
- **Giả thuyết giải thích có cơ sở:** Vì nhãn gốc CHIRLA được khởi tạo bởi chính `YOLOv8x` pretrained, `B-X` đạt mức tương thích siêu chặt (`0,9819` trên `camera_4`) do tự khớp với quy ước hộp của chính mình. Khi tinh chỉnh chung với nhãn thủ công WiseNET, đầu hồi quy DFL của `FT-M/FT-X` có thể dịch chuyển sang quy ước khung trung dung giữa hai miền, làm giảm điểm trên dải `IoU 0,75–0,95` của CHIRLA trong khi nâng mạnh dải này trên WiseNET. Một phần lượng FP tăng thêm ở `camera_1/3` cũng có thể liên quan tới các trường hợp người thật chưa được gán nhãn đầy đủ do Visual Review bị bỏ qua.
- **Những điều chưa thể kết luận:** Không thể khẳng định hoàn toàn nguyên nhân là do lệch quy ước nhãn hay đã loại trừ hoàn toàn catastrophic forgetting, bởi nghiên cứu chưa thực hiện thử nghiệm đối chứng tinh chỉnh riêng từng miền (CHIRLA-only vs WiseNET-only) và chưa đánh giá lại lớp `person` trên tập ngoài miền độc lập như COCO val2017.

![Hình 7. Minh họa định tính dự đoán trên WiseNET (GT và 6 mô hình FP32)](assets/complete_study/fig06_qualitative_wisenet_ft_vs_pretrained.png)
*Hình 7. Đối chiếu trực quan trên một khung hình Test WiseNET: Ground Truth và dự đoán của 6 mô hình (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`), minh họa khả năng giảm bỏ sót và căn khít khung sau fine-tuning.*

---

## 5. SO SÁNH HIỆU NĂNG SÁU MÔ HÌNH FP32

Toàn bộ sáu mô hình FP32 (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`) được đánh giá và đo tốc độ thống nhất trên cùng GPU **NVIDIA L4** (`batch = 1`, `imgsz = 640`, `400` lượt đo E2E/mô hình).

**Bảng 5.** So sánh tổng hợp độ chính xác, tốc độ suy luận, bộ nhớ GPU và kích thước tệp của sáu mô hình PyTorch FP32 trên NVIDIA L4 (nguồn: `phase04_final/six_model_comparison.csv`).

| Mô hình | Loại | Combined `mAP50-95` | Macro 50/50 `mAP50-95` | WiseNET `mAP50-95` | Combined P / R (max-F1) | E2E Mean ± Std (ms) | E2E P95 (ms) | **E2E FPS** | Peak VRAM Alloc / Resv (MB) | Weights (MB) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| **B-N** | Pretrained | 0,5659 | 0,5242 | 0,3960 | 0,9051 / 0,7550 | 11,48 ± 0,89 | 12,95 | 87,08 | 50,84 / 72,0 | 6,25 |
| **FT-N** | Fine-tuned | 0,6280 | 0,5917 | 0,5111 | 0,8534 / 0,8807 | **11,48 ± 1,26** | 14,08 | **87,12** | **50,82 / 72,0** | **6,19** |
| **B-M** | Pretrained | 0,7144 | 0,6253 | 0,3988 | 0,9048 / 0,8938 | 13,68 ± 0,70 | 14,88 | 73,11 | 275,23 / 360,0 | 49,72 |
| **FT-M** | Fine-tuned | 0,7236 | 0,6507 | **0,5189** | 0,8968 / 0,8917 | 14,23 ± 0,72 | 15,47 | 70,29 | 273,63 / 368,0 | 49,60 |
| **B-X** | Pretrained | **0,7585** | 0,6517 | 0,4032 | **0,9430** / 0,8877 | 18,29 ± 0,67 | 19,55 | 54,68 | 659,10 / 788,0 | 130,55 |
| **FT-X** | Fine-tuned | 0,7373 | **0,6594** | 0,5183 | 0,8982 / **0,9156** | 18,35 ± 0,70 | 19,61 | 54,49 | 660,58 / 802,0 | 130,37 |

Bốn nhận xét chính rút ra từ nhóm sáu mô hình FP32:
1. **Không tồn tại một mô hình đơn lẻ tối ưu trên mọi tiêu chí:** `B-X` dẫn đầu về Combined `mAP50-95` (`0,7585`) và Precision (`0,9430`); `FT-X` dẫn đầu về Macro 50/50 (`0,6594`) và Recall (`0,9156`); `FT-M` dẫn đầu về WiseNET (`0,5189`); còn `FT-N` nhanh nhất (`87,12 FPS`) và nhẹ nhất (`50,82 MB` VRAM).
2. **`B-N` bị trội hoàn toàn bởi `FT-N` trên mọi trục** (cao hơn `+0,0621` Combined, `+0,0675` Macro, nhanh hơn nhẹ và tiêu thụ VRAM thấp hơn).
3. **Tinh chỉnh không làm tăng chi phí suy luận hay bộ nhớ:** Độ trễ và VRAM giữa bản Pretrained và Fine-tuned cùng họ gần như đồng nhất.
4. **Cơ sở chọn ứng viên cho tối ưu hóa TensorRT:** `FT-M` (cân bằng nhất, WiseNET cao nhất) và `FT-X` (Macro 50/50 và Recall cao nhất, dư địa tăng tốc lớn nhất từ `18,35 ms` / `660,58 MB`) được lựa chọn làm hai mô hình nguồn cho bước lượng tử hóa.

![Hình 5. Tốc độ suy luận (Forward vs E2E FPS) của 6 mô hình PyTorch FP32 trên NVIDIA L4](assets/complete_study/fig04_six_model_fps_l4.png)
*Hình 5. So sánh thông lượng Forward thuần và End-to-End (FPS, `batch = 1`, FP32) của sáu mô hình trên NVIDIA L4 (nguồn: `phase04_final/speed_benchmark.csv`).*

---

## 6. TỐI ƯU HÓA BẰNG TENSORRT FP16 VÀ INT8

### 6.1. Phương pháp lượng tử hóa sau huấn luyện (PTQ)

Giai đoạn tối ưu hóa triển khai sử dụng **NVIDIA TensorRT `11.5.0.63`** để biên dịch mô hình từ PyTorch FP32 qua trung gian ONNX (`opset 18`, `onnxslim`, `nms = False`) sang tệp thực thi `.engine` chuyên biệt cho GPU **NVIDIA L4**:
- **TensorRT FP16 (`half = True`):** Giảm độ chính xác trọng số và kích hoạt từ 32-bit xuống 16-bit để khai thác nhân FP16 Tensor Cores trên kiến trúc Ada Lovelace; **không sử dụng tập hiệu chuẩn (calibration)**.
- **TensorRT INT8 PTQ (`int8 = True`):** Lượng tử hóa 8-bit sau huấn luyện thông qua **`nvidia-modelopt 0.48.0`** và TensorRT 11.5, ước lượng dải động activation trên một tập ảnh hiệu chuẩn cố định mà không huấn luyện lại mô hình. TensorRT tự động vận hành ở chế độ mixed precision (có thể giữ một số lớp nhạy cảm ở độ chính xác cao hơn).

### 6.2. Cấu hình thực nghiệm Phase 05

Phạm vi chính thức chỉ lượng tử hóa **hai mô hình `FT-M` và `FT-X`**, tạo đúng **4 TensorRT engines** (`FT-M FP16`, `FT-M INT8`, `FT-X FP16`, `FT-X INT8`); không lượng tử hóa `B-X`, `YOLOv8n` hay xuất `TensorRT FP32`. Tập hiệu chuẩn INT8 được lấy mẫu phân tầng xác định (`seed = 42`, `calibration_config_hash = c8ebdf4b394c`) gồm **800 ảnh thuần từ tập TRAIN** (`400` CHIRLA đủ 7 camera và 6 nhóm quay + `400` WiseNET đủ 5 camera và 7 nhóm quay), tuyệt đối không chứa ảnh Validation hay Test. Cả 4 engine đều vượt qua cổng kiểm định Validation (`Val Combined mAP50-95`: `FT-M FP16 = 0,7546`, `FT-M INT8 = 0,7392`, `FT-X FP16 = 0,7653`, `FT-X INT8 = 0,7676`) trước khi đo trên tập Test.

### 6.3. Kết quả lượng tử hóa trên NVIDIA L4

**Bảng 6.** So sánh hiệu năng PyTorch FP32, TensorRT FP16 và TensorRT INT8 cho `FT-M` và `FT-X` trên NVIDIA L4 (nguồn: `phase05_quantization/reports/quantization_comparison.csv`, `speedup_analysis.csv`, `diagnostics/`).

| Mô hình | Precision | Combined `mAP50-95` | CHIRLA `mAP50-95` | WiseNET `mAP50-95` | Macro 50/50 | Fwd ms | E2E ms | **E2E FPS** | Speedup E2E (vs FP32) | Engine/Weights (MB) | WiseNET Small Recall* | CHIRLA `IoU≥0,75`* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FT-M** | PyTorch FP32 | 0,7236 | 0,7825 | 0,5189 | 0,6507 | 14,18 | 14,23 | 70,29 | 1,00× | 49,60 | 77,43% | 87,82% |
| **FT-M** | TensorRT FP16 | 0,7140 | 0,7703 | 0,5196 | 0,6449 | 2,59 | 5,58 | **179,32** | **2,55×** | 155,37 | 78,06% | 87,72% |
| **FT-M** | TensorRT INT8 | 0,7023 | 0,7573 | 0,5166 | 0,6369 | 1,57 | 4,75 | **210,76** | **3,00×** | 51,91 | 77,64% | 86,00% |
| **FT-X** | PyTorch FP32 | 0,7373 | 0,8004 | 0,5183 | 0,6594 | 20,69 | 18,35 | 54,49 | 1,00× | 130,37 | 81,43% | 87,64% |
| **FT-X** | TensorRT FP16 | 0,7306 | 0,7923 | 0,5178 | 0,6551 | 7,64 | 10,73 | **93,18** | **1,71×** | 286,15 | 81,43% | 88,04% |
| **FT-X** | TensorRT INT8 | **0,7334** | **0,7944** | **0,5210** | **0,6577** | **3,86** | **6,56** | **152,46** | **2,80×** | **92,53** | 81,01% | **88,61%** |

*\*Chỉ số chẩn đoán đo tại `@conf = 0,25, iou_match = 0,50`.*

Các kết quả định lượng nổi bật từ Bảng 6:
1. **`FT-X::trt_int8` đạt hiệu quả cao trên cả độ chính xác, tốc độ và kích thước:** Tăng tốc **`2,80×`** E2E (`152,46 FPS`, `6,56 ms`, `P95 = 7,05 ms`) và **`5,35×`** Forward (`3,86 ms`) so với `FT-X` PyTorch FP32, giảm `29,02%` dung lượng tệp (`130,37 MB → 92,53 MB`), đồng thời chỉ giảm `−0,0040` Combined và `−0,0017` Macro 50/50. Đáng chú ý, `FT-X::trt_int8` đạt **WiseNET `mAP50-95 = 0,5210`** (cao hơn `+0,0027` so với bản FP32) và **Recall `0,9161`** — cao nhất trong cả 10 cấu hình, đồng thời **trội tuyệt đối `FT-X::trt_fp16`** về mọi mặt (`+0,0028` Combined, `+0,0026` Macro, nhanh hơn `1,64×`, dung lượng nhỏ hơn `67,66%`).
2. **`FT-M` thể hiện sự đánh đổi nhẹ giữa FP16 và INT8:** `FT-M::trt_fp16` tăng tốc `2,55×` (`179,32 FPS`) với mức suy giảm Macro rất nhỏ (`−0,0058`) và giữ WiseNET `0,5196`; `FT-M::trt_int8` đẩy thông lượng lên cao nhất toàn bộ nghiên cứu **`210,76 FPS`** (`4,75 ms`, Forward `635,68 FPS`, `51,91 MB`), đánh đổi mức giảm `−0,0213` Combined và `−0,0138` Macro so với `FT-M` FP32.
3. **Kích thước tệp `.engine` không phải lúc nào cũng nhỏ hơn `.pt`:** Ở chế độ FP16, tệp `.engine` (`155,37 MB` cho `FT-M`, `286,15 MB` cho `FT-X`) lớn hơn đáng kể so với checkpoint `.pt` gốc do chứa mã kernel biên dịch và metadata kế hoạch thực thi của TensorRT 11.5; chỉ khi chuyển sang **INT8**, dung lượng mới giảm mạnh `66,6%`–`67,7%` so với FP16.

![Hình 6. Đánh đổi Macro 50/50 mAP50-95 vs E2E Latency của 10 cấu hình trên NVIDIA L4](assets/complete_study/fig05_ten_config_macro_vs_latency.png)
*Hình 6. Phân bố 10 cấu hình (6 mô hình PyTorch FP32 từ Phase 04 và 4 TensorRT engines từ Phase 05) trong không gian Macro 50/50 mAP50-95 vs E2E Latency trên NVIDIA L4.*

### 6.4. Tính công bằng và giới hạn so sánh của benchmark

Để đảm bảo minh bạch khoa học khi đối chiếu 6 mô hình PyTorch FP32 (Phase 04) với 4 TensorRT engines (Phase 05), cần lưu ý ba điểm kỹ thuật:
1. **Thống nhất phần cứng và tập ảnh:** Cả hai giai đoạn cùng chạy trên GPU `NVIDIA L4`, `imgsz = 640`, `batch = 1`, cùng danh sách cố định 200 ảnh Test × 2 lần lặp (`400` runs) nạp sẵn trong RAM, cùng tiền xử lý và NMS Ultralytics (`nms = False` trong engine).
2. **Sự khác biệt trong phép đo Forward thuần ở Phase 04 vs Phase 05:** Ở Phase 04, phép đo Forward thuần gọi `model.model(x)` trước khi `model.predict()` thực hiện hợp nhất Conv+BN, khiến `forward_mean_ms` của `B-M/B-X/FT-X` lớn hơn nhẹ `e2e_mean_ms` (`20,69 ms` vs `18,35 ms` ở `FT-X`). Ở Phase 05, phép đo Forward sử dụng CUDA Events trực tiếp trên `AutoBackend` đã khởi tạo, bảo đảm nhất quán `E2E Mean > Fwd Mean` ở cả 4/4 engine (chi phí cố định preprocess + NMS khoảng `2,7`–`3,1 ms`). Do đó, **E2E Latency và E2E FPS** là thước đo công bằng và đáng tin cậy nhất để so sánh chéo giữa Phase 04 và Phase 05.
3. **Phân biệt PyTorch VRAM với TensorRT GPU Memory:** Hàm `torch.cuda.max_memory_allocated()` trên TensorRT engine chỉ ghi nhận bộ nhớ tensor I/O do PyTorch cấp phát (`10,71`–`20,32 MB`), **không bao gồm** bộ nhớ GPU do TensorRT `IExecutionContext` quản lý riêng. Nhật ký thực thi TensorRT ghi nhận tổng bộ nhớ GPU của context là **`341 MiB`** cho `FT-X::trt_fp16` (`58,09 MB` scratchpad) và **`126 MiB`** cho `FT-X::trt_int8` (`35,45 MB` scratchpad; tương ứng `29,30 MB` và `24,71 MB` scratchpad cho `FT-M FP16/INT8`). Như vậy, `FT-X::trt_int8` vẫn tiết kiệm xấp xỉ **5,2×** bộ nhớ GPU so với `FT-X` PyTorch FP32 (`660,58 MB`), nhưng không được diễn giải sai rằng TensorRT chỉ tiêu tốn `10,71 MB` VRAM tổng.

---

## 7. THẢO LUẬN VÀ ĐÁNH GIÁ TỔNG HỢP

Tổng hợp toàn bộ bằng chứng thực nghiệm từ 10 cấu hình cho phép trả lời trực tiếp các câu hỏi nghiên cứu cốt lõi:

1. **Tác động của quy mô mô hình và nghịch lý baseline trên WiseNET:** Ở chế độ tiền huấn luyện COCO, tăng số tham số cải thiện mạnh độ chính xác trên CHIRLA (`+0,2478` từ `B-N` lên `B-X`) nhưng gần như không tác động đến WiseNET (`+0,0071`). Điều này khẳng định khi tồn tại sự lệch miền về góc máy và quy ước định vị, việc đơn thuần tăng kích thước mô hình không thay thế được học chuyển giao trên dữ liệu miền đích.
2. **Hiệu quả thích nghi miền của tinh chỉnh và sự đánh đổi CHIRLA:** Tinh chỉnh hai giai đoạn nâng đồng loạt WiseNET thêm `+11,5` đến `+12,0` điểm phần trăm ở cả ba họ, chứng minh dữ liệu huấn luyện kết hợp (dù chỉ `19,41%` WiseNET) đã đủ để hiệu chỉnh nhánh định vị. Tuy nhiên, sự khác biệt quy mô tạo ra hành vi phân kỳ trên CHIRLA: `YOLOv8n` vốn yếu trên cả hai nguồn nên tăng đồng thời cả hai miền; còn `YOLOv8m/x` có điểm khởi đầu CHIRLA rất cao (`0,8518` / `0,9003`) nên khi dung hòa với WiseNET đã giảm độ khít ở dải `IoU ≥ 0,75` (tập trung ở `camera_4`), trong khi Recall phát hiện người và Recall đối tượng nhỏ đều được cải thiện.
3. **Vai trò quyết định của tiêu chí `Macro 50/50` so với `Combined mAP`:** Nếu chỉ dựa vào `Combined mAP50-95` (vốn chịu `78,35%` trọng số từ CHIRLA), `B-X` (`0,7585`) có vẻ vượt trội `FT-X` (`0,7373`) dù yếu nghiêm trọng trên WiseNET (`0,4032`). Khi áp dụng `Macro 50/50` cân bằng hai miền, cả ba mô hình tinh chỉnh đều vượt bản tiền huấn luyện cùng họ và `FT-X` dẫn đầu nhóm FP32 (`0,6594`), phản ánh trung thực hơn năng lực triển khai đa tòa nhà.
4. **Tác động của lượng tử hóa đến định vị và sự khác biệt giữa INT8 với FP16:** Dữ liệu chẩn đoán cho thấy với tập hiệu chuẩn phân tầng 800 ảnh Train (400/400), lượng tử hóa INT8 không làm sụp đổ khả năng phát hiện người nhỏ trên WiseNET (`FT-X`: `81,01%` vs `81,43%` FP32; `FT-M`: `77,64%` vs `77,43%` FP32). Đáng chú ý, mạng lớn `FT-X` chịu lượng tử hóa INT8 tốt hơn rõ rệt so với mạng trung bình `FT-M`: trên `FT-X`, INT8 vừa nhanh hơn `1,64×` và nhỏ hơn `67,7%` so với FP16, vừa giữ độ khít `IoU ≥ 0,75` trên CHIRLA tốt hơn (`88,61%` vs `88,04%`) và giảm lượng báo động giả (FP giảm `877 → 744`), tạo hiệu ứng điều chuẩn nhẹ giúp vượt cả `FT-X::trt_fp16`.
5. **Phân tích Pareto tổng hợp 10 cấu hình:** Khi gộp 6 mô hình FP32 (Phase 04) và 4 TensorRT engines (Phase 05), toàn bộ bốn mô hình PyTorch FP32 hạng nhẹ và trung bình (`B-N`, `FT-N`, `B-M`, `FT-M FP32`) cùng `FT-X::trt_fp16` đều trở thành **bị trội (dominated)** trên trục Macro 50/50 vs E2E Latency. Biên Pareto tối ưu thu gọn chỉ còn bốn đại diện rõ ràng theo mục tiêu ứng dụng (Bảng 7).

**Bảng 7.** Tổng hợp biên Pareto 10 cấu hình và khuyến nghị lựa chọn theo mục tiêu triển khai trên NVIDIA L4 (nguồn: `phase05_quantization/reports/pareto_analysis.csv`).

| Mục tiêu ứng dụng | Cấu hình khuyến nghị | Trạng thái Pareto (Macro / WiseNET / Comb) | Cơ sở định lượng chính (NVIDIA L4, `batch = 1`) |
|---|---|---|---|
| **Cân bằng tốt nhất cho triển khai đa camera (Production)** | **`FT-X::trt_int8`** | Có / Có / Có | `152,46 FPS` (`6,56 ms`), WiseNET cao nhất (`0,5210`), Recall cao nhất (`0,9161`), `Macro = 0,6577`, `92,53 MB`, `126 MiB` TRT GPU mem. |
| **Tốc độ suy luận cao nhất / mật độ luồng tối đa** | **`FT-M::trt_int8`** | Có / Có / Có | `210,76 FPS` (`4,75 ms`, Fwd `635,7 FPS`), dung lượng `51,91 MB`, `Macro = 0,6369` (nhanh gấp `2,42×` và chính xác hơn `+0,0452` Macro so với `FT-N` FP32). |
| **Tốc độ rất cao, không dùng INT8 calibration** | **`FT-M::trt_fp16`** | Có / Có / Có | `179,32 FPS` (`5,58 ms`), `WiseNET = 0,5196`, `Macro = 0,6449`; giữ độ khít `IoU ≥ 0,75` tốt hơn `FT-M::trt_int8`. |
| **Độ chính xác Combined thiên CHIRLA tối đa (không fine-tune)** | **`B-X::pytorch_fp32`** | Không / Không / Có | Combined cao nhất (`0,7585`), CHIRLA `0,9003`, Precision `0,9430`; nhưng chậm (`54,68 FPS`) và yếu trên WiseNET (`0,4032`). |
| **Độ chính xác Macro 50/50 tuyệt đối (không giới hạn tốc độ)** | **`FT-X::pytorch_fp32`** | Có / Không / Không | Macro cao nhất (`0,6594`), nhỉnh hơn `FT-X::trt_int8` chỉ `+0,0017` nhưng chậm hơn `2,80×` (`54,49 FPS`) và tốn `~5,2×` bộ nhớ GPU. |

---

## 8. HẠN CHẾ NGHIÊN CỨU

Kết quả nghiên cứu cần được diễn giải trong khuôn khổ các giới hạn phương pháp luận sau:
1. **Tập dữ liệu chỉ chứa ảnh dương (`negative = 0`):** Không đo trực tiếp tỷ lệ báo động giả trên cảnh nền hoàn toàn trống không có người.
2. **Kiểm duyệt trực quan thủ công ở trạng thái `SKIPPED_BY_USER`:** Dù QA tự động đạt `PASS`, chất lượng từng hộp giới hạn gốc chưa được rà soát thủ công trên mẫu đại diện.
3. **Thiên lệch nguồn và số nhóm quay độc lập còn hạn chế:** Tỷ lệ dữ liệu nghiêng `4 : 1` về CHIRLA, nhãn gốc CHIRLA có sự hỗ trợ từ `YOLOv8x`, và tập Test chỉ gồm `2` nhóm quay mỗi nguồn trong cùng hai tòa nhà — chưa đánh giá độ tổng quát ngoài tòa nhà (cross-building).
4. **Một random seed (`seed = 42`) và một cấu hình tinh chỉnh:** Không có khoảng tin cậy đa seed và chưa chạy thử nghiệm đối chứng cân bằng 60/40 hay tinh chỉnh từng miền riêng biệt.
5. **Chưa kiểm định ngoài miền cho catastrophic forgetting:** Chưa đánh giá lại độ chính xác lớp `person` của mô hình tinh chỉnh trên tập chuẩn ngoài miền độc lập như COCO val2017.
6. **Phạm vi lượng tử hóa và benchmark:** Chỉ xuất 4 engines (`FT-M`, `FT-X` × `FP16/INT8`), không xuất `TensorRT FP32` nên không tách riêng tỷ lệ tăng tốc thuần của trình biên dịch; các tệp `.engine` phụ thuộc cứng vào `NVIDIA L4` và `TensorRT 11.5.0.63`; thông số FPS đo ở `batch = 1` trên ảnh đã giải mã trong RAM, chưa tính chi phí giải mã RTSP/H.264 và điều phối đa luồng của hệ thống camera thực tế.
7. **Một số thông số phụ chưa được log đầy đủ:** Peak VRAM trong lúc huấn luyện `YOLOv8n/m` không được `results.csv` ghi lại (`YOLOv8x` chỉ có mốc quan sát console `7,45 GB` ở epoch 3), và tổng chi phí Modal USD chỉ là ước tính tham khảo theo thời gian GPU chứ chưa đối chiếu hóa đơn chính thức.

---

## 9. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Nghiên cứu đã hoàn thành trọn vẹn chuỗi thực nghiệm khép kín từ xây dựng dữ liệu đến tối ưu hóa suy luận cho bài toán phát hiện người đa camera trong nhà:
- **Về dữ liệu:** Đóng gói và khóa thành công Dataset CHIRLA + WiseNET V2 (`21.489` ảnh, `56.493` boxes) với tách nhóm quay chặt chẽ, làm nền tảng nhất quán cho toàn bộ thực nghiệm.
- **Về baseline và fine-tuning:** Xác nhận rào cản lệch miền trên WiseNET ở mô hình tiền huấn luyện (`~0,40` `mAP50-95`) và chứng minh tinh chỉnh hai giai đoạn cải thiện mạnh WiseNET (`+28,55%` đến `+30,13%`) cùng `Macro 50/50` ở cả ba quy mô, đồng thời làm rõ cơ chế đánh đổi độ khít `IoU ≥ 0,75` trên CHIRLA.
- **Về lượng tử hóa TensorRT (4 engines, đối chiếu 10 cấu hình):** Khẳng định `FT-X::trt_int8` (`152,46 FPS`, `6,56 ms`, `WiseNET = 0,5210`, `Macro = 0,6577`, `92,53 MB`, `126 MiB` TRT GPU mem) là cấu hình cân bằng đáng chú ý nhất, vượt trội cả `YOLOv8n` và `YOLOv8m` PyTorch FP32 về cả độ chính xác lẫn tốc độ; trong khi `FT-M::trt_int8` (`210,76 FPS`, `51,91 MB`) dẫn đầu về tốc độ tối đa và `B-X::pytorch_fp32` (`0,7585`) giữ đỉnh Combined thiên CHIRLA.

**Hướng phát triển tiếp theo:**
1. Thực hiện kiểm duyệt trực quan mẫu đại diện, chuẩn hóa tính nhất quán quy ước hộp giới hạn giữa CHIRLA và WiseNET, đặc biệt tại `chirla/camera_4`, đồng thời bổ sung tập ảnh nền trống (`negative`) để đo tỷ lệ báo động giả thực tế.
2. Chạy thử nghiệm đối chứng chế độ cân bằng nguồn `60/40`, đa seed (`3`–`5` seeds) và đánh giá trên tập ngoài miền (COCO val2017 `person` hoặc dữ liệu tòa nhà mới) để định lượng trực tiếp catastrophic forgetting.
3. Mở rộng benchmark TensorRT sang **dynamic batch (`batch = 4, 8, 16`)** kèm đường ống giải mã video RTSP/DeepStream trên phần cứng triển khai thực tế (GPU máy chủ hoặc Jetson Orin) để đo thông lượng đa luồng camera hoàn chỉnh.

---

## 10. TÀI LIỆU THAM KHẢO

1. Domínguez-Dáger, B., Escalona, F., Gomez-Donoso, F., & Cazorla, M. (2025). *CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis*. arXiv:2502.06681. Kho dữ liệu: https://huggingface.co/datasets/bdager/CHIRLA (CC BY 4.0).
2. Marroquin, R., Dubois, J., & Nicolle, C. (2019). *WiseNET: An indoor multi-camera multi-space dataset with contextual information and annotations for people detection and tracking*. Data in Brief, 27, 104654. DOI: 10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44.
3. Ultralytics. *YOLOv8 Documentation — Train Mode, Finetuning Guide, Export Mode & Configuration*. https://docs.ultralytics.com/modes/train/, https://docs.ultralytics.com/guides/finetuning-guide/, https://docs.ultralytics.com/modes/export/.
4. NVIDIA Corporation. *NVIDIA TensorRT Documentation & TensorRT Model Optimizer (ModelOpt)*. https://docs.nvidia.com/deeplearning/tensorrt/.
5. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization (AdamW)*. International Conference on Learning Representations (ICLR 2019).
6. Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). *Microsoft COCO: Common Objects in Context*. European Conference on Computer Vision (ECCV 2014).
7. Tài liệu kỹ thuật chi tiết nội bộ của dự án (dùng để truy xuất số liệu và nhật ký từng giai đoạn):
   - Phase 01: [CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md](CHIRLA_WISENET_DATASET_V2_TECHNICAL_REPORT.md)
   - Phase 02: [YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md](YOLOV8_COCO_BASELINE_V1_TECHNICAL_REPORT.md)
   - Phase 03: [PHASE03_YOLOV8_FINETUNING_TECHNICAL_REPORT.md](PHASE03_YOLOV8_FINETUNING_TECHNICAL_REPORT.md)
   - Phase 04: [PHASE04_SIX_MODEL_FINAL_EVALUATION.md](PHASE04_SIX_MODEL_FINAL_EVALUATION.md)
   - Phase 05: [PHASE05_TENSORRT_QUANTIZATION_TECHNICAL_REPORT.md](PHASE05_TENSORRT_QUANTIZATION_TECHNICAL_REPORT.md)
