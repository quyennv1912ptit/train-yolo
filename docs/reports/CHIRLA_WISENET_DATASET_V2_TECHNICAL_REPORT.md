# BÁO CÁO NGHIÊN CỨU KỸ THUẬT: XÂY DỰNG VÀ ĐÁNH GIÁ BỘ DỮ LIỆU PHÁT HIỆN NGƯỜI CHIRLA + WISENET (DATASET BUILDER V2)

<!-- ---

## THÔNG TIN TÀI LIỆU

| Trường thông tin | Giá trị xác minh thực tế |
|---|---|
| **Tên bộ dữ liệu** | `CHIRLA_WiseNET_Person_Detection` (Phiên bản V2 — PD-MAN 0-based cadence) |
| **Phạm vi nghiên cứu** | Phát hiện người một lớp (`0: person`) trong môi trường giám sát đa camera trong nhà; nghiên cứu học thuật riêng tư, phi thương mại; phục vụ huấn luyện và đánh giá YOLOv8n, YOLOv8m, YOLOv8x |
| **Giai đoạn dự án** | Phase 01 — `INITIALIZE_PROJECT_AND_NOTEBOOK_01` (chưa tạo Notebook 02–05; chưa có kết quả huấn luyện/benchmark mô hình) |
| **Workspace mã nguồn** | `F:\train_yolo` (`src/chirla_wisenet/`, `config/`, `scripts/generate_notebooks.py`, `notebooks/01_Build_Dataset.ipynb`) |
| **Mã định danh mã nguồn (`code_id`)** | `3dea46dcd2c9b73e78936bc30e289dae6e322cf68451a566fedea6f8eac54629` |
| **Mã định danh bằng chứng (`evidence_id`)** | `6a26ba5f5acef33ca6c02999fd12214ab6634ac4cbf27a6d7e07336c206099cb` |
| **Mã định danh lần chạy (`run_key`)** | `951fc13ade678589828ed5c06387b42b155430f20d9abdfec289ba901371f163` |
| **Mã định danh ứng viên (`candidate_id`)** | `446b02c732ab97b81f8dfe9180124b7c39aa3504c75e1a9faa24d211a28dabad` |
| **Hàm băm khóa bộ dữ liệu (`dataset_hash`)** | `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704` |
| **Môi trường thực thi Kaggle** | Python `3.13.18`, OpenCV `4.12.0` (`FFMPEG: YES`), NumPy `2.2.6`, PyYAML `6.0.2`, requests `2.32.5`, tqdm `4.67.1`, `Linux-6.18.55+-x86_64-with-glibc2.39` |
| **Chế độ nguồn dữ liệu** | CHIRLA: `pinned_hub_blob` (revision `feccdddae600cf897841a5e0b2475ee0668f9ec3`); WiseNET: `official_full_md5` (`57c3035ce10b5d2c9bc7e41572318659`) |
| **Trạng thái QA tự động** | **PASS** (toàn vẹn ảnh/nhãn/hash, độ phủ, không có exact duplicate xuyên split) |
| **Trạng thái Human Visual Review** | **SKIPPED_BY_USER (`NOT_VERIFIED`)** — tự động khóa theo tùy chọn người dùng; chưa có bản duyệt trực quan chính thức |
| **Tệp thống kê kèm theo** | [`DATASET_STATISTICS_SUMMARY.csv`](DATASET_STATISTICS_SUMMARY.csv), biểu đồ tại [`assets/`](assets/) |

---

## TÓM TẮT NGHIÊN CỨU

Báo cáo này trình bày phân tích kỹ thuật toàn diện về quy trình thiết kế, tiền xử lý, lấy mẫu, kiểm định chất lượng (QA) và đóng gói bộ dữ liệu phát hiện người một lớp (`0: person`) kết hợp từ hai tập dữ liệu video giám sát đa camera trong nhà là **CHIRLA** và **WiseNET**, sử dụng hệ thống **Dataset Builder V2** chạy trên môi trường Kaggle CPU. Toàn bộ số liệu thực nghiệm trong báo cáo được trích xuất và kiểm chứng chéo trực tiếp từ 20 tệp metadata thực tế của bản dựng Kaggle V2 (gồm `videos.json`, `inventory.json`, `dataset_manifest.csv`, `samples.jsonl`, `stats.json`, `coverage.json`, `source_audit.json`, `source_build_plan.json`, `wisenet_before_after.csv`, `near_duplicates.json`, `cross_split_timestamp_warnings.json`, `build.json`, `dataset_lock.json`) kết hợp với mã nguồn trong `src/chirla_wisenet/`.

Từ **132 video AVI gốc** (70 AVI CHIRLA với 596.345 frame / 19.878,17 giây và 62 AVI WiseNET với 121.771 frame / 4.359,89 giây), quy trình V2 sử dụng **106 AVI** (58 CHIRLA, 48 WiseNET) và loại **26 AVI** không có ánh xạ hoặc bounding box dương hợp lệ (không coi video/frame thiếu nhãn là ảnh âm). Bộ dữ liệu đầu ra V2 gồm **21.489 ảnh JPEG giữ nguyên độ phân giải gốc** (tổng dung lượng ảnh 3.862.136.272 byte ≈ 3,60 GiB) và **56.493 bounding box** (100% ảnh dương, 0 ảnh âm; mật độ trung bình 2,63 box/ảnh), chia theo **group split cố định** thành **16.768 ảnh train (78,03%)**, **2.729 ảnh validation (12,70%)** và **1.992 ảnh test (9,27%)**. CHIRLA đóng góp **17.206 ảnh (80,07%)** và **44.854 box (79,40%)**; WiseNET đóng góp **4.283 ảnh (19,93%)** và **11.639 box (20,60%)**.

So với phiên bản V1, việc chuẩn hóa WiseNET theo quy ước đánh số frame 0-based chính thức và chọn lọc theo nhịp gán nhãn thủ công trực tiếp 5 frame/lần (`0, 5, 10, …`) kết hợp khôi phục 23 video `BASE_AMBIGUOUS` có ảnh giữ lại đã nâng số ảnh WiseNET train từ **791 lên 3.254 ảnh (+311,38%)**, tổng số ảnh toàn bộ dữ liệu từ **18.801 lên 21.489 ảnh (+14,30%)**, tổng bounding box từ **48.676 lên 56.493 box (+16,06%)**, và số AVI được sử dụng từ **83 lên 106 (+27,71%)**. Khoảng cách thời gian lấy mẫu thực tế đo trên 21.383 cặp ảnh liên tiếp trong cùng AVI đạt trung vị **0,600 s** (CHIRLA train) và **0,200 s** (WiseNET train, tương ứng 1,41 FPS hiệu dụng gộp và 2,39 FPS trung vị theo video). Tuy đạt `PASS` ở mọi kiểm tra tự động và khóa toàn vẹn SHA-256 (`dataset_hash`), bộ dữ liệu vẫn còn các giới hạn nghiên cứu trọng yếu gồm: chỉ chứa ảnh dương (0 ảnh âm), thiếu hoàn toàn mẫu từ `SmartCamera_6` của WiseNET và `camera_6`/`camera_7` ở tập test CHIRLA, sự phụ thuộc một phần vào nhãn bán tự động YOLOv8x ở CHIRLA, và trạng thái duyệt trực quan thủ công `SKIPPED_BY_USER (NOT_VERIFIED)`.

--- -->

## MỤC LỤC

1. [Chương 1 — Tổng quan bộ dữ liệu](#chương-1--tổng-quan-bộ-dữ-liệu)
2. [Chương 2 — Phân tích dataset CHIRLA gốc](#chương-2--phân-tích-dataset-chirla-gốc)
3. [Chương 3 — Phân tích dataset WiseNET gốc](#chương-3--phân-tích-dataset-wisenet-gốc)
4. [Chương 4 — Chiến lược kết hợp hai dataset](#chương-4--chiến-lược-kết-hợp-hai-dataset)
5. [Chương 5 — Phương pháp chia Train, Validation và Test](#chương-5--phương-pháp-chia-train-validation-và-test)
6. [Chương 6 — Chi tiết quy trình lấy mẫu frame](#chương-6--chi-tiết-quy-trình-lấy-mẫu-frame)
7. [Chương 7 — Số liệu dataset cuối cùng V2](#chương-7--số-liệu-dataset-cuối-cùng-v2)
8. [Chương 8 — Phân bố theo camera, video và recording group](#chương-8--phân-bố-theo-camera-video-và-recording-group)
9. [Chương 9 — Quy trình lọc dữ liệu và QA](#chương-9--quy-trình-lọc-dữ-liệu-và-qa)
10. [Chương 10 — So sánh dataset V1 và V2](#chương-10--so-sánh-dataset-v1-và-v2)
11. [Chương 11 — Đánh giá chất lượng và tính đại diện](#chương-11--đánh-giá-chất-lượng-và-tính-đại-diện)
12. [Chương 12 — Khả năng sử dụng để huấn luyện YOLOv8](#chương-12--khả-năng-sử-dụng-để-huấn-luyện-yolov8)
13. [Chương 13 — Kết luận](#chương-13--kết-luận)
14. [Tài liệu tham khảo](#tài-liệu-tham-khảo)
15. [Phụ lục A — Thuật toán lấy mẫu và phân bổ ngân sách](#phụ-lục-a--thuật-toán-lấy-mẫu-và-phân-bổ-ngân-sách)
16. [Phụ lục B — Bảng đối chiếu nguồn số liệu và các mục chưa xác minh](#phụ-lục-b--bảng-đối-chiếu-nguồn-số-liệu-và-các-mục-chưa-xác-minh)

---

<!-- ## CHƯƠNG 1 — TỔNG QUAN BỘ DỮ LIỆU

### 1.1. Mục đích xây dựng bộ dữ liệu kết hợp và bài toán nghiên cứu

Bộ dữ liệu `CHIRLA_WiseNET_Person_Detection` (V2) được xây dựng nhằm phục vụ nghiên cứu học thuật riêng tư, phi thương mại về **phát hiện người một lớp (`0: person`)** trong môi trường giám sát đa camera trong nhà. Theo đặc tả dự án (`PROJECT_SPEC.md`), bộ dữ liệu là nền tảng thống nhất cho chuỗi 5 câu hỏi nghiên cứu thực nghiệm (RQ1–RQ5) xoay quanh ba biến thể kiến trúc **YOLOv8n**, **YOLOv8m** và **YOLOv8x**:

- **RQ1**: Độ chính xác nền (zero-shot baseline) của YOLOv8n/m/x tiền huấn luyện trên COCO đối với bài toán phát hiện người giám sát trong nhà.
- **RQ2**: Fine-tuning đồng thời trên dữ liệu kết hợp CHIRLA + WiseNET có cải thiện độ chính xác của từng mô hình hay không.
- **RQ3**: Mô hình fine-tuned nào đạt hiệu năng phát hiện tốt nhất khi đánh giá tách nguồn và gộp nguồn.
- **RQ4 & RQ5**: Ảnh hưởng của lượng tử hóa sau huấn luyện (FP32 → FP16/INT8 PTQ) đối với YOLOv8x về độ chính xác, độ trễ, FPS, VRAM, kích thước tệp, và tính cạnh tranh của YOLOv8x INT8 so với YOLOv8n/m.

Bài toán được giới hạn nghiêm ngặt ở **phát hiện toàn thân người một lớp (`0: person`)**. Toàn bộ siêu dữ liệu định danh (`id` trong CHIRLA, `BboxF` khuôn mặt trong CHIRLA, đồ thị tracking và `deviceID` như đặc trưng đầu vào) đều bị loại bỏ ở bước chuyển đổi nhãn (`src/chirla_wisenet/annotations.py`); hệ thống không thực hiện theo dõi (tracking), tái định danh (Re-ID) hay nhận diện khuôn mặt.

### 1.2. Lý do kết hợp CHIRLA và WiseNET

Việc kết hợp hai tập dữ liệu gốc thay vì chỉ dùng một nguồn xuất phát từ bốn đặc điểm bổ trợ về mặt thị giác và cấu trúc:

1. **Đa dạng không gian và góc máy trong nhà**: CHIRLA ghi hình tại 4 không gian văn phòng/hành lang/phòng thí nghiệm kết nối nhau (Đại học Alicante, Tây Ban Nha) bằng 7 camera cố định độ phân giải `1080×720` ở 30 FPS; trong khi WiseNET ghi hình tại tầng 3 tòa nhà I3M (Dijon, Pháp) bằng mạng 6 camera thông minh Raspberry Pi với hai chuẩn độ phân giải `1280×720` (29–30 FPS) và `640×480` (25 FPS).
2. **Đa dạng tỷ lệ kích thước đối tượng**: Như số liệu đo thực tế ở Chương 7 sẽ chứng minh, CHIRLA có tỷ trọng hộp cỡ trung bình (Medium, diện tích chuẩn hóa 1–<10%) rất cao (**80,09%**), trong khi WiseNET có tỷ trọng hộp cỡ nhỏ (Small, <1%) lên tới **42,53%** (so với **13,87%** ở CHIRLA). Sự kết hợp này giúp đánh giá mô hình trên dải kích thước người rộng hơn.
3. **Đa dạng phương thức tạo nhãn**: CHIRLA sử dụng quy trình bán tự động hỗ trợ bởi YOLOv8x + Deep SORT kèm hiệu chỉnh thủ công qua GUI; WiseNET PD-MAN sử dụng gán nhãn thủ công trực tiếp mỗi 5 frame (không phụ thuộc YOLOv8x). Do đó, WiseNET đóng vai trò đối trọng quan trọng giúp giảm thiểu thiên lệch vòng tròn (circular bias) khi đánh giá các mô hình họ YOLOv8.
4. **Tính đặc thù của giám sát đa camera**: Các camera cố định thường có nền tĩnh lặp lại mạnh giữa các frame liền kề, góc nhìn trên cao (góc nghiêng lớn), biến thiên chiếu sáng trong nhà và che khuất một phần bởi bàn ghế/cửa ra vào.

### 1.3. Yêu cầu về chia tập theo nhóm quay, chất lượng nhãn và khả năng tái lập

Trong dữ liệu video đa camera đồng bộ, **chia ngẫu nhiên theo từng frame (random frame-level split)** gây rò rỉ dữ liệu nghiêm trọng (data leakage): hai frame cách nhau vài phần mười giây từ cùng một video, hoặc hai góc nhìn đồng thời của cùng một sự kiện từ hai camera khác nhau, sẽ rơi vào cả train và test, làm thổi phồng giả tạo chỉ số mAP. Vì vậy, dự án bắt buộc áp dụng **chia tập theo nhóm quay (group-level split)**: toàn bộ các camera của một `sequence` (CHIRLA) hoặc một `recording set` (WiseNET) được khóa cứng vào đúng một tập (`train`, `val`, hoặc `test`) trong `config/splits.yaml` trước khi chạy bất kỳ mô hình nào.

Về chất lượng nhãn và tái lập, hệ thống áp dụng các nguyên tắc bất biến (`PROJECT_SPEC.md`, `docs/dataset_protocol.md`):
- **Chỉ giữ ảnh dương có nhãn hợp lệ (coverage-aware positive-only)**: Không bao giờ biến frame không có nhãn hoặc nhãn rỗng thành ảnh âm (background/true negative), vì cả hai nguồn đều không có cam kết nhãn âm sạch tuyệt đối.
- **Không tự suy diễn nguồn gốc nhãn hay chỉ số gốc frame**: Ánh xạ frame phải khớp đồng thời quy ước công bố của tác giả và giới hạn giải mã thực tế của AVI.
- **Tái lập bằng hàm băm và seed cố định**: Mọi bước lấy mẫu dùng seed `42` và hàm băm SHA-256 xác định (`rank(seed, value)`), mọi tệp đầu ra đều được khóa băm trong `metadata/dataset_lock.json` (`verify_lock`). -->

### 1.4. Sơ đồ pipeline tổng quát (Dataset Builder V2)

```mermaid
flowchart LR
    A["Nguồn gốc<br/>CHIRLA (HF/Mirror)<br/>WiseNET (data.zip MD5)"] --> B["Kiểm tra nguồn & Inventory<br/>inspect_sources()<br/>source_audit.py"]
    B --> C["Ánh xạ Annotation<br/>CHIRLA: base 1 (BboxP)<br/>WiseNET: base 0 (PD-MAN)"]
    C --> D["Chọn frame & Cadence<br/>CHIRLA: positive + spacing<br/>WiseNET: i % 5 == 0"]
    D --> E["Chia tập cố định<br/>Group Split<br/>config/splits.yaml"]
    E --> F["Lấy mẫu Temporal Bins<br/>& Khử trùng cục bộ<br/>sampling.py + process()"]
    F --> G["Chuyển đổi YOLO<br/>0 xc yc w h<br/>JPEG native size (q=94)"]
    G --> H["QA tự động & Chống rò rỉ<br/>assemble() + audit()<br/>SHA-256 + pHash + Coverage"]
    H --> I["Xuất & Khóa Dataset V2<br/>dataset_lock.json<br/>21.489 ảnh / 56.493 box"]
```

---

## CHƯƠNG 2 — PHÂN TÍCH DATASET CHIRLA GỐC

### 2.1. Thông tin chung và nguồn công bố

- **Tên đầy đủ**: *CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis*.
- **Nhóm tác giả & năm công bố**: Bessie Domínguez-Dáger, Félix Escalona, Francisco Gomez-Donoso và Miguel Cazorla (Đại học Alicante, Tây Ban Nha), công bố năm **2025** ([arXiv:2502.06681](https://arxiv.org/abs/2502.06681)).
- **Kho lưu trữ & giấy phép**: Mã nguồn tại [github.com/bdager/CHIRLA](https://github.com/bdager/CHIRLA); dữ liệu gốc tại [huggingface.co/datasets/bdager/CHIRLA](https://huggingface.co/datasets/bdager/CHIRLA) (cơ chế gated access, yêu cầu chấp nhận điều khoản cá nhân), giấy phép **CC BY 4.0**. Dự án ghim cứng commit revision `feccdddae600cf897841a5e0b2475ee0668f9ec3` trong `config/sources.yaml`.
- **Mục tiêu ban đầu**: Thu thập tập dữ liệu video độ phân giải cao cho bài toán tái định danh người dài hạn (long-term video-based person Re-ID) và theo dõi đa camera trong 4 không gian trong nhà liên thông (văn phòng, hành lang, phòng thí nghiệm) kéo dài trong 7 tháng với 22 cá nhân khác nhau.

### 2.2. Cấu trúc dữ liệu gốc và thông số đo thực tế trên toàn bộ 70 AVI

Trong kho Hugging Face gốc (đối chiếu qua `ChirlaSource` trong `src/chirla_wisenet/sources.py`), dữ liệu gồm hai cây thư mục song song khớp tên tệp:
- `videos/seq_XXX/camera_Y_YYYY-MM-DD-HH:MM:SS.avi`
- `annotations/seq_XXX/camera_Y_YYYY-MM-DD-HH:MM:SS.json`

Đối chiếu giữa **số liệu công bố của tác giả** và **số liệu đo thực tế trên toàn bộ 70 AVI** trong `source_audit.json` / `videos.json` của bản dựng V2:

| Thông số | Số liệu công bố (Bài báo / Repo) | Số liệu đo thực tế trên 70 AVI (V2 `source_audit.json`) | Ghi chú đối chiếu |
|---|---:|---:|---|
| Tổng số sequence | 10 sequences | **10 sequences** (`seq_000, 001, 002, 004, 006, 007, 020, 024, 025, 026`) | Khớp tuyệt đối |
| Tổng số camera | 7 camera (Reolink RLC-410W) | **7 camera** (`camera_1` – `camera_7`) | Khớp tuyệt đối |
| Tổng số video AVI | 70 video AVI | **70 video AVI** (7 camera × 10 sequence) | Khớp tuyệt đối |
| Tổng số frame gốc | ~596.345 frame | **596.345 frame** | Khớp chính xác đến từng frame |
| Tổng thời lượng video | > 5 giờ | **19.878,17 giây** (5 giờ 31 phút 18,17 giây) | Đo trực tiếp từ `source_frames / fps` |
| FPS gốc | 30 FPS | **30,0 FPS trên toàn bộ 70/70 AVI** | Đã xác minh 100% video |
| Độ phân giải gốc | 1080×720 pixel | **1080×720 pixel trên toàn bộ 70/70 AVI** | Đã xác minh 100% video |
| Codec (FourCC) | DivX MPEG-4 (AVI) | **`FMP4` trên toàn bộ 70/70 AVI** | Đọc qua OpenCV FFmpeg |
| Tổng frame có khóa JSON | Toàn bộ khung hình | **596.345 frame** (trong đó **169.348 frame** có danh sách rỗng `empty_unverified` ở các video được xử lý) | Khớp 100% số frame gốc |
| Tổng bbox gốc toàn bộ 70 AVI | ~1.000.000 bbox | **Chưa tổng hợp tổng bbox thô trước sampling trên toàn 70 AVI** | `inventory.json` lưu số frame dương, không lưu tổng box thô trước sampling; bản V2 xuất 44.854 box sau sampling |

### 2.3. Định dạng annotation, quy ước frame và quy trình gán nhãn

Mỗi tệp JSON của CHIRLA là một đối tượng từ điển ánh xạ chuỗi chỉ số frame sang danh sách phát hiện:
```json
{
  "1": [
    {"id": -40, "BboxP": [10, 20, 40, 80], "BboxF": [15, 22, 28, 35]}
  ],
  "2": []
}
```
- **Tọa độ hộp thân người**: Trường `BboxP = [x1, y1, x2, y2]` theo pixel góc trên-trái và dưới-phải. Trường `BboxF` (khuôn mặt) và `id` (định danh) bị bỏ qua hoàn toàn trong `annotations.py`.
- **Quy ước đánh số frame (1-based)**: Mã nguồn GUI chính thức của tác giả ([`preid-labeling-gui/utils/savings.py`](https://github.com/bdager/preid-labeling-gui/blob/1f4049a8309b8fbef94cb1d366da04b0ddee4888/utils/savings.py)) ghi chỉ số frame sau lệnh `cap.read()`, tức khóa `"1"` tương ứng frame giải mã `0` (`frame_index = annotation_frame - 1`). Kiểm chứng trực tiếp trong `dataset_manifest.csv` V2 xác nhận mọi dòng CHIRLA đều có `annotation_frame = frame_index + 1` (ví dụ `frame_index = 9` ứng với `annotation_frame = 10`).
- **Quy trình tạo nhãn**: Theo bài báo gốc (Domínguez-Dáger et al., 2025), nhóm tác giả chạy **YOLOv8x** để phát hiện người ban đầu trên toàn bộ khung hình, sau đó dùng **Deep SORT** tạo tracklet và ID tạm, rồi kiểm tra và chỉnh sửa thủ công bằng công cụ GUI chuyên dụng.

### 2.4. Bảng thống kê CHIRLA theo từng Sequence (đo thực tế trên 70 AVI)

| Sequence | Split | AVI gốc | AVI dùng | Camera giữ lại | FPS | Độ phân giải | Tổng frame gốc | Thời lượng (s) | Frame có JSON | Ảnh chọn (V2) | BBox (V2) |
|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| `seq_000` | train | 7 | 7 | cam 1–7 (7/7) | 30,0 | 1080×720 | 62.397 | 2.079,90 | 62.397 | 2.422 | 4.439 |
| `seq_004` | train | 7 | 7 | cam 1–7 (7/7) | 30,0 | 1080×720 | 59.959 | 1.998,63 | 59.959 | 2.437 | 4.831 |
| `seq_007` | train | 7 | 3 | cam 1–3 (3/7) | 30,0 | 1080×720 | 52.529 | 1.750,97 | 52.529 | 1.598 | 4.869 |
| `seq_020` | train | 7 | 7 | cam 1–7 (7/7) | 30,0 | 1080×720 | 97.327 | 3.244,23 | 97.327 | 2.578 | 7.315 |
| `seq_024` | train | 7 | 7 | cam 1–7 (7/7) | 30,0 | 1080×720 | 118.916 | 3.963,87 | 118.916 | 1.864 | 6.345 |
| `seq_026` | train | 7 | 7 | cam 1–7 (7/7) | 30,0 | 1080×720 | 54.244 | 1.808,13 | 54.244 | 2.615 | 6.566 |
| `seq_002` | val | 7 | 4 | cam 1–4 (4/7) | 30,0 | 1080×720 | 23.458 | 781,93 | 23.458 | 1.201 | 3.846 |
| `seq_025` | val | 7 | 7 | cam 1–7 (7/7) | 30,0 | 1080×720 | 56.593 | 1.886,43 | 56.593 | 988 | 1.722 |
| `seq_001` | test | 7 | 5 | cam 1–5 (5/7) | 30,0 | 1080×720 | 27.261 | 908,70 | 27.261 | 806 | 2.584 |
| `seq_006` | test | 7 | 4 | cam 1–3, 5 (4/7) | 30,0 | 1080×720 | 43.661 | 1.455,37 | 43.661 | 697 | 2.337 |
| **Tổng CHIRLA** | **All** | **70** | **58** | **7/7 (train/val), 5/7 (test)** | **30,0** | **1080×720** | **596.345** | **19.878,17** | **596.345** | **17.206** | **44.854** |

### 2.5. Các trường hợp khó và rủi ro chất lượng nhãn ở CHIRLA

- **Các trường hợp khó**: Cảnh hành lang/văn phòng có mật độ người biến thiên mạnh (tối đa **9 người/ảnh** trong tập V2, `camera_3` tập val đạt trung bình **5,20 box/ảnh**); xuất hiện nhiều đối tượng ở xa với diện tích chuẩn hóa < 1% (6.223 box Small, tập trung nhiều ở `camera_1` và `camera_5`); che khuất bởi nội thất văn phòng (nhưng tệp JSON gốc không cung cấp cờ `occluded` tường minh — `occluded_images = 0`).
- **Rủi ro thiên lệch vòng tròn (Circular Benchmark Bias)**: Vì nhãn ban đầu của CHIRLA được khởi tạo bằng **YOLOv8x**, ngay cả sau khi chỉnh sửa thủ công, biên giới bounding box và độ nhạy với người nhỏ/bị che khuất vẫn có nguy cơ thiên vị có lợi cho YOLOv8x (và các mô hình họ YOLOv8) khi đánh giá trên CHIRLA test. Rủi ro này phải được nêu rõ khi diễn giải RQ1–RQ3.
- **12 AVI không có bbox dương hợp lệ**: Các video ở `seq_001` (cam 6, 7), `seq_002` (cam 5, 6, 7), `seq_006` (cam 4, 6, 7) và `seq_007` (cam 4, 5, 6, 7) bị loại do không có bbox dương hợp lệ (hầu hết là các khung hình rỗng trong góc camera không có người đi qua).

---

## CHƯƠNG 3 — PHÂN TÍCH DATASET WISENET GỐC

### 3.1. Thông tin chung, nguồn công bố và cấu trúc `data.zip`

- **Tên đầy đủ**: *WiseNET: An indoor multi-camera multi-space dataset with contextual information and annotations for people detection and tracking*.
- **Nhóm tác giả & năm công bố**: Roberto Marroquin, Julien Dubois và Christophe Nicolle (*Data in Brief*, 2019, [PMC6838453](https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/); *Semantic Web*, 2018, [DOI:10.3233/SW-180298](https://doi.org/10.3233/SW-180298)).
- **Kho lưu trữ gốc**: 4TU.ResearchData v1 ([DOI:10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44](https://doi.org/10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44)), tệp nén `data.zip` dung lượng chính thức **10.713.417.760 byte** (~9,98 GiB), MD5 `57c3035ce10b5d2c9bc7e41572318659`.
- **Mục tiêu thu thập**: Xây dựng tập dữ liệu đa camera, đa không gian (tầng 3 tòa nhà I3M, Dijon, Pháp) tích hợp thông tin ngữ cảnh tòa nhà (BIM/IFC, ontology) cho phát hiện người, theo dõi và quản lý tòa nhà thông minh bằng 6 nút camera thông minh dùng Raspberry Pi 3.

Cấu trúc thực tế bên trong `wisenet_dataset/` trong `data.zip` (đối chiếu từ `WISE_README.md` và `WiseSource` trong `src/chirla_wisenet/sources.py`):
- `video_sets/set_1/` … `set_11/`: Chứa **62 video AVI** chia thành **11 recording set** (các set 1–4 có 5 video/set; các set 5–11 có 6 video/set).
- `manual_annotations/people_detection/set_X/videoX_Y.json`: Nhãn phát hiện người thủ công **PD-MAN** cho từng video đơn lẻ — **nguồn duy nhất được Dataset Builder V2 sử dụng**.
- `manual_annotations/people_tracking/`: Nhãn theo dõi và đồ thị không-thời gian theo từng set (không sử dụng).
- `automatic_annotations/`: Nhãn tự động sinh bởi HOG, SSD và YOLOv3 (tuyệt đối không sử dụng; bộ phân tích `annotations.py` dòng 34–35 kiểm tra bắt buộc `class == 'person'` và `imageAlgorithm == 'groundtruth'`).
- `network_environment/`: Tệp IFC (`I3M.ifc`), hiệu chuẩn camera, sơ đồ topology.
- `scripts/` & `resources/`: Công cụ trực quan hóa (`detections_visualizer.py` khởi tạo bộ đếm frame ở `0`), trọng số detector cũ.
- `LICENSE.txt` & `README.md`: Điều khoản và mô tả phát hành gốc.

### 3.2. Phân bố độ phân giải, FPS và số liệu đo thực tế theo 11 Recording Set

Đối chiếu công bố của bài báo (PMC6838453: ~122.000 frame, ~112.000 annotation, 1280×720 & 640×480, 25/30 FPS) với **số liệu đo thực tế trên toàn bộ 62 AVI** từ `source_audit.json` và `videos.json` của V2:

| Recording Set | Split | AVI gốc | AVI dùng | AVI khôi phục (`BASE_AMBIGUOUS`) | Độ phân giải (đo thực tế) | FPS (đo thực tế) | Tổng frame gốc | Thời lượng (s) | Annotated frames (PD-MAN) | Direct candidates (`i % 5 == 0`) | Ảnh chọn (V2) | BBox (V2) |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| `set_1` | train | 5 | 5 | 3 | **1280×720** | 29,0 / 30,0 | 8.749 | 293,64 | 4.980 | 996 | 419 | 1.139 |
| `set_2` | val | 5 | 5 | 2 | **1280×720** | 30,0 | 17.767 | 592,23 | 7.640 | 1.527 | 249 | 275 |
| `set_3` | test | 5 | 5 | 2 | **1280×720** | 29,0 / 30,0 | 17.758 | 596,02 | 6.487 | 1.292 | 231 | 349 |
| `set_4` | train | 5 | 5 | 3 | **1280×720** | 29,0 / 30,0 | 35.747 | 1.207,99 | 14.809 | 2.962 | 341 | 396 |
| `set_5` | train | 6 | 5 | 4 | **640×480** | 25,0 | 6.000 | 240,00 | 2.655 | 517 | 503 | 2.139 |
| `set_6` | train | 6 | 4 | 1 | **640×480** | 25,0 | 6.000 | 240,00 | 3.205 | 640 | 575 | 1.168 |
| `set_7` | train | 6 | 5 | 2 | **640×480** | 25,0 | 6.000 | 240,00 | 3.049 | 607 | 494 | 1.071 |
| `set_8` | train | 6 | 4 | 2 | **640×480** | 25,0 | 6.000 | 240,00 | 2.940 | 588 | 529 | 820 |
| `set_9` | train | 6 | 2 | 0 | **640×480** | 25,0 | 5.750 | 230,00 | 2.000 | 393 | 393 | 2.263 |
| `set_10` | val | 6 | 3 | 0 | **640×480** | 25,0 | 6.000 | 240,00 | 3.000 | 594 | 291 | 1.008 |
| `set_11` | test | 6 | 5 | 4 | **640×480** | 25,0 | 6.000 | 240,00 | 2.715 | 533 | 258 | 1.011 |
| **Tổng WiseNET** | **All** | **62** | **48** | **23** | **20 HD / 42 VGA** | **25 / 29 / 30** | **121.771** | **4.359,89** | **53.480** | **10.649** | **4.283** | **11.639** |

**Phát hiện quan trọng từ metadata thực tế**:
- **Nhóm độ phân giải cao (`1280×720`)**: Gồm chính xác 4 set đầu **`set_1`, `set_2`, `set_3`, `set_4`** (tổng 20 AVI, codec `FMP4`, 5 camera/set, không có `videoX_6.avi`). Trong đó 16 AVI có FPS chính xác **30,0** và 4 AVI có FPS **29,0** (rải ở `set_1`, `set_3`, `set_4`).
- **Nhóm độ phân giải VGA (`640×480`)**: Gồm chính xác 7 set sau **`set_5` đến `set_11`** (tổng 42 AVI, 6 camera/set, toàn bộ 42/42 AVI đạt chính xác **25,0 FPS**, hầu hết dài đúng 1.000 frame = 40,0 giây mỗi video; riêng `set_9` có tổng 5.750 frame = 230,0 giây).
- Tổng thời lượng toàn bộ 62 AVI WiseNET là **4.359,89 giây** (1 giờ 12 phút 39,89 giây) với **121.771 frame gốc**, phù hợp với mô tả "hơn 1 giờ video và khoảng 122.000 frame" trong bài báo gốc.

### 3.3. Quy ước 0-based, nhịp gán nhãn trực tiếp 5 frame và truyền nhãn (Propagation)

Theo bài báo chính thức WiseNET ([PMC6838453](https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/)):
1. **Đánh số frame bắt đầu từ 0 (`0-based`)**: `frameNumber = 0` tương ứng frame giải mã đầu tiên của video; khớp với `detections_visualizer.py` gốc khởi tạo bộ đếm frame tại `0`.
2. **Nhịp gán nhãn thủ công trực tiếp mỗi 5 frame**: Người gán nhãn thực hiện vẽ hộp bao thủ công tại các frame `0, 5, 10, 15, …` (tức `frameNumber % 5 == 0`).
3. **Truyền nhãn sang 4 frame trung gian**: Các nhãn tại frame `k` được sao chép/truyền sang 4 frame kế tiếp `k+1, k+2, k+3, k+4`. Trong tệp JSON phát hành, cả frame trực tiếp lẫn frame được truyền đều mang cùng thẻ `class="person"` và `imageAlgorithm="groundtruth"`, không có cờ phân biệt riêng.

**Khoảng cách thời gian giữa các frame ứng viên có nhãn trực tiếp (`i % 5 == 0`)**:
- Với video **25 FPS** (`set_5`–`set_11`): khoảng cách giữa hai mốc `0, 5, 10, 15, …` là $5 / 25 = \mathbf{0{,}200\text{ giây}}$ (tối đa 5 ứng viên/giây).
- Với video **30 FPS** (`set_1`–`set_4`): cùng khoảng cách 5 frame tương ứng $5 / 30 \approx \mathbf{0{,}167\text{ giây}}$ (tối đa 6 ứng viên/giây); ở 4 video 29 FPS là $5 / 29 \approx \mathbf{0{,}172\text{ giây}}$.

> **Lưu ý phương pháp luận quan trọng**: Các giá trị 0,200 s và 0,167 s trên chỉ là khoảng cách giữa các **frame ứng viên có nhãn trực tiếp**, **KHÔNG** phải khoảng cách thời gian giữa các ảnh thực sự được giữ sau bước sampling (sẽ được đo trực tiếp ở Mục 6.3).

**Lý do Dataset Builder V2 chỉ giữ nhịp trực tiếp và loại bỏ 42.571 frame trung gian (`propagated_not_selected`)**:
- Trong 4 frame trung gian, người đi bộ thực tế tiếp tục di chuyển trong khi hộp bao bị giữ nguyên (box lag / spatial drift), gây nhiễu hồi quy tọa độ (box regression loss) khi huấn luyện YOLO và làm sai lệch IoU khi đánh giá val/test.
- Nếu gộp frame trung gian vào tập đánh giá hoặc tập huấn luyện như nhãn độc lập sẽ vi phạm nguyên tắc không coi nhãn truyền là manual independent GT. Do đó, V2 tách và loại toàn bộ `i % 5 != 0` ngay tại `selected_rows()`, chỉ giữ `direct_by_published_cadence`.

### 3.4. Vấn đề giấy phép chưa thống nhất của WiseNET

Trên cổng 4TU.ResearchData v1, metadata ghi giấy phép **CC0**, nhưng tệp `LICENSE.txt` bên trong `data.zip` (đã trích xuất tại `metadata/WISE_LICENSE.txt`) ghi rõ **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** kèm yêu cầu trích dẫn bài báo *Semantic Web* (2018), giữ nguyên tên "WiseNET" và thông báo tác giả nếu công bố dữ liệu dẫn xuất. Dự án áp dụng điều khoản bảo thủ hơn là **CC BY-NC-SA 4.0** (phi thương mại, riêng tư, không công bố Output) và ghi nhận mâu thuẫn chưa được tác giả giải quyết chính thức.

---

## CHƯƠNG 4 — CHIẾN LƯỢC KẾT HỢP HAI DATASET

### 4.1. Chuẩn hóa lớp và đọc annotation hai nguồn

Toàn bộ nhãn từ cả hai nguồn được hợp nhất về đúng một lớp duy nhất `0: person` (khai báo trong `data.yaml`: `names: {0: person}`). Hàm `parse()` và `frame()` trong [`src/chirla_wisenet/annotations.py`](../../src/chirla_wisenet/annotations.py) thực hiện chuẩn hóa như sau:

| Bước xử lý | CHIRLA | WiseNET (PD-MAN) |
|---|---|---|
| Tệp đầu vào | JSON từ điển `{frame_str: [det, ...]}` | JSON đối tượng `{video, resolution, frames: [{frameNumber, deviceID, inXSDDateTime, detections}]}` |
| Kiểm tra schema | Khóa phải là số nguyên `>= 1`; lọc cờ rủi ro (`ignore`, `ignored`, `crowd`, `iscrowd`, `isCrowd`, `difficult`) | Tên `doc['video']` phải khớp AVI; `resolution` hợp lệ và khớp kích thước giải mã; bắt buộc `class == 'person'` và `imageAlgorithm == 'groundtruth'`; đúng 1 `deviceID`/video |
| Ánh xạ chỉ số frame | `frame_index = int(k) - 1` (base = 1) | `frame_index = frameNumber - 0` (base = 0) |
| Định dạng bbox thô | `BboxP = [x1, y1, x2, y2]` | `xywh = [x, y, w, h]` → đổi thành `(x, y, x + w, y + h)` |
| Nhãn nguồn gốc (`provenance`) | `reviewed_semi_automatic` | `direct_by_published_cadence` (chỉ tại `frame_index % 5 == 0`) |

### 4.2. Công thức chuyển đổi tọa độ sang chuẩn YOLO và ví dụ tính toán

Hàm `normalize(boxes, width, height)` trong [`src/chirla_wisenet/annotations.py`](../../src/chirla_wisenet/annotations.py) chuyển đổi hộp góc `(x_1, y_1, x_2, y_2)` sang chuẩn YOLO chuẩn hóa `(x_c, y_c, w_n, h_n) \in [0, 1]^4`:

$$x_c = \frac{x_1' + x_2'}{2W}, \quad y_c = \frac{y_1' + y_2'}{2H}, \quad w_n = \frac{x_2' - x_1'}{W}, \quad h_n = \frac{y_2' - y_1'}{H}$$

trong đó $x_1' = \max(0, x_1)$, $y_1' = \max(0, y_1)$, $x_2' = \min(W, x_2)$, $y_2' = \min(H, y_2)$ là tọa độ sau khi cắt biên theo kích thước ảnh gốc $(W, H)$.

**Ví dụ minh họa cụ thể**:
Giả sử một hộp người trong WiseNET (`1280×720`) có tọa độ thô `xywh = [320, 180, 96, 216]`:
1. Đổi sang góc trên-trái / dưới-phải: $(x_1, y_1, x_2, y_2) = (320,\ 180,\ 320+96,\ 180+216) = (320,\ 180,\ 416,\ 396)$.
2. Kiểm tra biên với $W = 1280, H = 720$: toàn bộ hộp nằm trong ảnh nên diện tích giữ lại bằng 100% ($\ge 80\%$, `clipped = False`).
3. Tính tọa độ YOLO chuẩn hóa:
   - $x_c = \frac{320 + 416}{2 \times 1280} = \frac{736}{2560} = 0{,}2875000000$
   - $y_c = \frac{180 + 396}{2 \times 720} = \frac{576}{1440} = 0{,}4000000000$
   - $w_n = \frac{96}{1280} = 0{,}0750000000$
   - $h_n = \frac{216}{720} = 0{,}3000000000$
4. Dòng nhãn ghi vào tệp `.txt` (định dạng 10 chữ số thập phân trong `builder.py` dòng 125):
   `0 0.2875000000 0.4000000000 0.0750000000 0.3000000000`
5. Diện tích chuẩn hóa $w_n \times h_n = 0{,}075 \times 0{,}300 = 0{,}0225$ (2,25%) → thuộc nhóm **Medium** (1% đến <10%).

### 4.3. Quy tắc loại bbox lỗi, cắt biên, giải mã ảnh và giữ nguyên độ phân giải

1. **Loại bỏ bbox không hợp lệ (`invalid_bbox`)**: Một frame bị loại hoàn toàn (không chỉ xóa 1 box lẻ để tránh tạo nhãn thiếu người) nếu bất kỳ bbox nào trong frame có tọa độ không hữu hạn (`NaN`/`Inf`), suy biến ($x_2 \le x_1$ hoặc $y_2 \le y_1$), trùng lặp hoàn toàn trong cùng frame (`norm in result`), hoặc bị cắt ngoài biên quá **20% diện tích gốc**:
   $$(x_2' - x_1')(y_2' - y_1') < 0{,}8 \cdot (x_2 - x_1)(y_2 - y_1)$$
2. **Xử lý đối tượng chạm biên nhẹ**: Nếu phần bị cắt $\le 20\%$ diện tích gốc, hộp được cắt gọn về biên ảnh $[0, W] \times [0, H]$ và đánh dấu `clipped = True` trong `samples.jsonl`. Thực tế V2 ghi nhận **290 ảnh có hộp bị cắt biên nhẹ** — toàn bộ thuộc WiseNET (train: 238, val: 29, test: 23) và 0 ảnh ở CHIRLA.
3. **Xử lý ảnh/video lỗi decode**: Giải mã dùng đường dẫn tuần tự chắc chắn (`sequential()` dùng `cap.grab()` + `cap.retrieve()` trong `video.py`), kiểm tra vị trí frame sau mỗi lần lấy và kích thước khung hình khớp với metadata AVI (`img.shape[:2] == (h, w)`). Nếu video không mở được hoặc dừng sớm, `process()` ném `Stop('VIDEO_DECODE')` và loại video đó khỏi tập xuất.
4. **Giữ nguyên độ phân giải gốc (không resize)**: Xác minh trực tiếp trong `builder.py` dòng 119 (`encode(img, cfg['jpeg_quality'])`) và `dataset_manifest.csv`: ảnh được mã hóa JPEG ở chất lượng `jpeg_quality = 94` tại **đúng độ phân giải gốc** (`1080×720` cho CHIRLA, `1280×720` cho WiseNET `set_1`–`set_4`, `640×480` cho WiseNET `set_5`–`set_11`). Việc letterbox về 640×640 được để dành cho bước huấn luyện/đánh giá Ultralytics YOLOv8.
5. **Phân biệt ảnh không có nhãn với ảnh âm (negative)**: Các frame có danh sách detection rỗng bị gán `empty_unverified` (169.348 frame) và các frame không xuất hiện trong JSON bị gán `no_annotation` (54.541 frame); cả hai đều bị loại tuyệt đối, **không** tạo tệp nhãn `.txt` rỗng làm ảnh âm, vì không có bằng chứng độc lập khẳng định cảnh thực sự không có người.

---

## CHƯƠNG 5 — PHƯƠNG PHÁP CHIA TRAIN, VALIDATION VÀ TEST

### 5.1. Danh sách nhóm cố định và đối chiếu cấu hình

Đối chiếu danh sách nhóm trong yêu cầu với [`config/splits.yaml`](../../config/splits.yaml) và `build.json` của bản dựng V2 cho thấy **khớp 100% không có bất kỳ sai khác nào**:

| Nguồn | Train (Recording Groups) | Validation (Recording Groups) | Test (Recording Groups) | Tổng nhóm |
|---|---|---|---|---:|
| **CHIRLA** | `seq_000`, `seq_004`, `seq_007`, `seq_020`, `seq_024`, `seq_026` (6 nhóm) | `seq_002`, `seq_025` (2 nhóm) | `seq_001`, `seq_006` (2 nhóm) | **10** |
| **WiseNET** | `set_1`, `set_4`, `set_5`, `set_6`, `set_7`, `set_8`, `set_9` (7 nhóm) | `set_2`, `set_10` (2 nhóm) | `set_3`, `set_11` (2 nhóm) | **11** |
| **Tổng cộng** | **13 nhóm (61,90%)** | **4 nhóm (19,05%)** | **4 nhóm (19,05%)** | **21** |

### 5.2. Cơ sở khoa học của Group Split và cơ chế chống rò rỉ dữ liệu

- **Vì sao không chia ngẫu nhiên theo frame**: Trong video 25–30 FPS, các frame kế cận gần như giống hệt nhau về nền, ánh sáng, trang phục và tư thế. Chia ngẫu nhiên khiến mô hình ghi nhớ cảnh/người cụ thể thay vì tổng quát hóa.
- **Giữ các camera đồng bộ trong cùng một split**: Trong cả CHIRLA (7 camera/sequence) và WiseNET (5–6 camera/set), các camera ghi hình đồng thời cùng một nhóm người di chuyển qua các phòng/hành lang. Gom toàn bộ camera của một phiên ghi hình vào cùng một split ngăn rò rỉ theo sự kiện (event-level leakage).
- **Ràng buộc thực thi trong mã nguồn**:
  - `group_map()` (`core.py` dòng 75–87) ném `LEAKAGE_STOP` nếu bất kỳ nhóm nào xuất hiện ở hai split.
  - `compare()` (`source_audit.py`) kiểm tra chéo toàn bộ cặp AVI khác split theo `video_sha256` (exact AVI) và 5 frame đại diện giải mã (`exact_decoded_frame`).
  - `assemble()` (`qa.py` dòng 30–43) kiểm tra **exact match** trên toàn bộ `video_sha256`, `sampled_pixel_hashes` (bao gồm cả ảnh train bị loại do gần trùng cục bộ), `pixels_sha256` và `jpeg_sha256`; bất kỳ trùng khớp xuyên split nào đều lập tức dừng build (`LEAKAGE_STOP`).
  - `NearIndex` (`sampling.py`) quét pHash 64-bit với khoảng cách Hamming $\le 5$ xuyên split và ghi cảnh báo vào `near_duplicates.json` (307.464 cặp, chỉ là cảnh báo nền tĩnh, không phải bằng chứng rò rỉ).
- **Giới hạn cố hữu còn lại**: Vì cả CHIRLA và WiseNET đều quay bằng hệ thống camera cố định lắp đặt tại cùng một tòa nhà xuyên suốt các phiên ghi hình, nên **cùng bối cảnh tĩnh (background) và cùng góc máy** vẫn xuất hiện giữa train, val và test; đồng thời một số cá nhân tham gia có thể xuất hiện ở nhiều phiên quay khác nhau. Do đó, đánh giá trên tập test đo khả năng tổng quát hóa sang **phiên ghi hình/thời điểm mới trong cùng tòa nhà**, không đo tổng quát hóa sang tòa nhà/môi trường hoàn toàn mới (cross-domain).

### 5.3. Tỷ lệ thực tế Train / Validation / Test (V2)

Bảng dưới đây tính chính xác tỷ lệ theo **số ảnh**, **số video được sử dụng**, **số video gốc**, và **số recording group** (mẫu số ghi rõ ở từng cột):

| Đơn vị đo | Train | Validation | Test | Tổng (Mẫu số) | Tỷ lệ thực tế (Tr / Val / Te) |
|---|---:|---:|---:|---:|---|
| **Tổng số ảnh (Combined)** | **16.768** | **2.729** | **1.992** | **21.489** | **78,03% / 12,70% / 9,27%** |
| Ảnh riêng CHIRLA | 13.514 | 2.189 | 1.503 | 17.206 | 78,54% / 12,72% / 8,74% |
| Ảnh riêng WiseNET | 3.254 | 540 | 489 | 4.283 | 75,97% / 12,61% / 11,42% |
| **Tổng số AVI sử dụng (Combined)** | **68** | **19** | **19** | **106** | **64,15% / 17,92% / 17,92%** |
| AVI sử dụng CHIRLA | 38 | 11 | 9 | 58 | 65,52% / 18,97% / 15,52% |
| AVI sử dụng WiseNET | 30 | 8 | 10 | 48 | 62,50% / 16,67% / 20,83% |
| **Tổng số AVI gốc (Combined)** | **82** | **25** | **25** | **132** | **62,12% / 18,94% / 18,94%** |
| AVI gốc CHIRLA | 42 | 14 | 14 | 70 | 60,00% / 20,00% / 20,00% |
| AVI gốc WiseNET | 40 | 11 | 11 | 62 | 64,52% / 17,74% / 17,74% |
| **Tổng Recording Groups (Combined)** | **13** | **4** | **4** | **21** | **61,90% / 19,05% / 19,05%** |
| Recording Groups CHIRLA | 6 | 2 | 2 | 10 | 60,00% / 20,00% / 20,00% |
| Recording Groups WiseNET | 7 | 2 | 2 | 11 | 63,64% / 18,18% / 18,18% |

Tỷ lệ ảnh thực tế (**78,03% / 12,70% / 9,27%**) sai khác so với tỷ lệ quota tối đa khai báo trong `config/dataset.yaml` (25.000 / 3.500 / 3.000 ≈ 79,37% / 11,11% / 9,52%) vì nhiều video không đạt đủ ứng viên cho ngân sách tối đa của nó.

---

## CHƯƠNG 6 — CHI TIẾT QUY TRÌNH LẤY MẪU FRAME

Quy trình lấy mẫu được thực thi bởi ba thành phần liên kết chặt chẽ: `allocate()` và `choose()` trong [`src/chirla_wisenet/sampling.py`](../../src/chirla_wisenet/sampling.py), cùng `selected_rows()` và `process()` trong [`src/chirla_wisenet/builder.py`](../../src/chirla_wisenet/builder.py).

### 6.1. Cơ chế phân bổ ngân sách phân cấp (`allocate`) và chọn theo Temporal Bins (`choose`)

1. **Phân bổ ngân sách phân cấp (3 tầng)**: Với mỗi cặp `(source, split)`, ngân sách trần `budget = quotas[src][split]` (CHIRLA: 20.000 / 2.500 / 2.000; WiseNET: 5.000 / 1.000 / 1.000) được chia đều qua **nhóm quay (group)** → **camera có AVI hợp lệ trong nhóm** → **video trong camera** (phần dư phân bổ xác định theo thứ tự băm SHA-256 với `seed = 42`). Ngân sách không dùng hết của một video/nhóm **không** được chuyển sang video/nhóm khác để tránh một video dài áp đảo phân bố.
2. **Chia bin thời gian (Temporal Bins)**: Với danh sách chỉ số frame hợp lệ `ordered` nằm trong đoạn `[start, end)`, mỗi frame `idx` được gán vào bin:
   $$b(\text{idx}) = \left\lfloor \frac{(\text{idx} - \text{start}) \cdot Q}{\text{end} - \text{start}} \right\rfloor, \quad Q = \text{quota của video}$$
   Trong mỗi bin có ứng viên, thuật toán chỉ giữ các frame thỏa khoảng cách tối thiểu so với frame vừa chọn trước đó: $\text{idx} - \text{last} \ge \lceil \text{spacing} \cdot \text{fps} \rceil$, và chọn tối đa 1 frame/bin.

### 6.2. Chính sách lấy mẫu riêng cho CHIRLA

- **FPS gốc**: 30,0 FPS trên toàn bộ 70 AVI.
- **Lọc frame hợp lệ**: Giữ mọi frame có ít nhất 1 `BboxP` hợp lệ sau `normalize()`, không có cờ rủi ro (`ignore`/`crowd`/`difficult`). Tổng cộng loại 169.348 frame rỗng (`empty_unverified`) và 0 `invalid_bbox` ở các AVI CHIRLA được xử lý.
- **Khoảng cách thời gian tối thiểu**: Áp dụng `minimum_spacing_seconds = 0,35 s` cho cả train, val và test. Tại 30 FPS, bước nhảy tối thiểu là $\lceil 0{,}35 \times 30 \rceil = \mathbf{11\text{ frame}}$ ($\approx 0{,}3667\text{ giây}$).
- **Khác biệt giữa Train và Val/Test**:
  - **Train (`train=True` trong `choose()`)**: Trong mỗi temporal bin, thuật toán ưu tiên **cân bằng nhóm độ khó** `categories[i] = (min(len(boxes), 4), min_area < 0.01, occluded)` — tức ưu tiên chọn frame thuộc tổ hợp (số người 1–4+, có người nhỏ < 1% diện tích hay không) có tần suất đã chọn thấp nhất (`counts[rows[i]]`), sau đó mới xét gần tâm bin `abs(i - center)` và thứ tự băm `rank(seed, i)`.
  - **Val/Test (`train=False`)**: Không cân bằng theo độ khó bbox (`0`), chỉ chọn frame gần tâm temporal bin nhất để đảm bảo phân bố đánh giá phản ánh tự nhiên theo thời gian, không thiên lệch chọn cảnh dễ/khó.
- **Lọc ảnh gần trùng cục bộ**: Chỉ áp dụng ở **train** (`process()` dòng 111–116): bỏ frame liên tiếp nếu đồng thời thỏa pHash Hamming distance $\le 2$ **và** danh sách bbox chuẩn hóa giống hệt nhau. Thực tế CHIRLA train loại **139 ảnh** (`train_local_near_duplicate`). Val/test không áp dụng bộ lọc này.

### 6.3. Chính sách lấy mẫu riêng cho WiseNET (V2 — PD-MAN)

- **Lọc nhịp trực tiếp (`published_pdman = True`)**: Trong `selected_rows()` dòng 55–59, toàn bộ frame `i % 5 != 0` bị loại (`propagated_not_selected = 42.571`). Chỉ giữ các frame `i % 5 == 0` có bbox hợp lệ (`direct_candidates = 10.649`), gán nhãn `direct_by_published_cadence`. Không còn loại vì lặp bbox liên tiếp như V1.
- **Khoảng cách thời gian tối thiểu**:
  - **Train**: Áp dụng `wisenet_train_max_fps = 5,0` → `spacing = 1 / 5,0 = 0,20 s`.
    - Trên các video **25 FPS** (`set_5`–`set_11`): $\lceil 0{,}20 \times 25 \rceil = \mathbf{5\text{ frame}}$ → cho phép lấy liên tiếp các mốc `0, 5, 10, 15, …` (đạt tối đa 5,0 FPS nếu quota và bin cho phép).
    - Trên các video **29–30 FPS** (`set_1`, `set_4`): $\lceil 0{,}20 \times 30 \rceil = \mathbf{6\text{ frame}}$ (và $\lceil 0{,}20 \times 29 \rceil = 6$ frame) → vì các ứng viên trực tiếp cách nhau 5 frame ($< 6$), bước nhảy khả dụng nhỏ nhất là **10 frame** ($\approx 0{,}333\text{ s}$ ở 30 FPS và $0{,}345\text{ s}$ ở 29 FPS, tức tối đa ~3,0 FPS).
  - **Val và Test**: Không áp dụng `wisenet_train_max_fps`; dùng chung `minimum_spacing_seconds = 0,35 s`. Tại 25 FPS, $\lceil 0{,}35 \times 25 \rceil = 9$ frame → bước nhảy khả dụng nhỏ nhất trên bội của 5 là **10 frame** ($0{,}400\text{ s}$); tại 30 FPS, $\lceil 0{,}35 \times 30 \rceil = 11$ frame → bước nhảy khả dụng nhỏ nhất trên bội của 5 là **15 frame** ($0{,}500\text{ s}$).
- **Chọn trong bin (`train = False` cho PD-MAN)**: Tại `builder.py` dòng 75 (`video['split'] == 'train' and not pdman`), WiseNET chọn theo tâm bin thời gian cho cả train, val và test nhằm giữ tính đều đặn theo thời gian.
- **Khử gần trùng cục bộ ở train (`process()` dòng 104–110)**: Chỉ loại frame liên tiếp khi thỏa đồng thời **ba điều kiện chặt**: (1) pHash Hamming distance $\le 2$, (2) tọa độ bbox chuẩn hóa giống hệt nhau, và (3) sai khác trung bình trên ảnh xám thu nhỏ `160×90` không vượt quá `1,0/255`. Do điều kiện chặt, toàn bộ WiseNET train chỉ loại đúng **1 ảnh** (`set_6/video6_2.avi`).

### 6.4. Phân tích khoảng cách thời gian lấy mẫu thực tế ($\Delta t_i$)

Từ toàn bộ **21.489 dòng** trong `dataset_manifest.csv` ghép với `fps` thực tế của từng AVI trong `videos.json`, khoảng cách thời gian giữa hai ảnh được chọn liên tiếp trong cùng một AVI được tính chính xác theo công thức:

$$t_i = \frac{\text{frame\_index}_i}{\text{fps}_v}, \qquad \Delta t_i = t_{i+1} - t_i$$

Tổng cộng có **21.383 khoảng cách liên tiếp** ($21.489 - 106\text{ AVI}$). Bảng dưới đây tổng hợp đầy đủ các đại lượng đo thực tế:

| Source / Split | Original FPS | Nhịp annotation | Thời lượng AVI dùng (s) | Số ảnh | Effective FPS (gộp) | Effective FPS (trung vị AVI) | Mean $\Delta t$ (s) | Median $\Delta t$ (s) | P10 $\Delta t$ (s) | P90 $\Delta t$ (s) | Min $\Delta t$ (s) | Max $\Delta t$ (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chirla/train` | 30,0 | Mọi frame (1-based) | 13.844,43 | 13.514 | 0,976 | 1,014 | 0,966 | **0,600** | 0,433 | 1,200 | 0,367 | 322,533 |
| `chirla/val` | 30,0 | Mọi frame (1-based) | 2.334,37 | 2.189 | 0,938 | 0,560 | 1,023 | **0,367** | 0,367 | 1,500 | 0,367 | 27,333 |
| `chirla/test` | 30,0 | Mọi frame (1-based) | 1.480,83 | 1.503 | 1,015 | 1,205 | 0,766 | **0,667** | 0,567 | 0,833 | 0,367 | 57,733 |
| `wisenet/train` | 25,0 / 29,0 / 30,0 | Mỗi 5 frame (0-based) | 2.301,63 | 3.254 | 1,414 | 2,388 | 0,555 | **0,200** | 0,200 | 1,035 | 0,200 | 88,833 |
| `wisenet/val` | 25,0 / 30,0 | Mỗi 5 frame (0-based) | 712,23 | 540 | 0,758 | 0,616 | 1,135 | **0,400** | 0,400 | 1,167 | 0,400 | 88,000 |
| `wisenet/test` | 25,0 / 29,0 / 30,0 | Mỗi 5 frame (0-based) | 796,02 | 489 | 0,614 | 0,812 | 1,280 | **0,500** | 0,400 | 1,201 | 0,400 | 72,333 |
| **Toàn CHIRLA** | **30,0** | **Mọi frame** | **17.659,63** | **17.206** | **0,974** | — | **0,956** | **0,600** | **0,400** | **1,200** | **0,367** | **322,533** |
| **Toàn WiseNET** | **25 / 29 / 30** | **Mỗi 5 frame** | **3.809,88** | **4.283** | **1,124** | — | **0,710** | **0,200** | **0,200** | **1,167** | **0,200** | **88,833** |

**Nhận xét định lượng then chốt**:
1. Giá trị `Min Δt` khớp tuyệt đối với toán học của mã nguồn: `0,3667 s` (= 11/30 s) ở CHIRLA; `0,2000 s` (= 5/25 s) ở WiseNET train; và `0,4000 s` (= 10/25 s) ở WiseNET val/test.
2. Giá trị `Max Δt` rất lớn (tới 322,5 s ở CHIRLA và 88,8 s ở WiseNET) phản ánh các khoảng thời gian dài **không có người xuất hiện trong khung hình** (bị loại bởi `empty_unverified` / `no_annotation`), khiến hai ảnh dương liên tiếp cách xa nhau.
3. Ở WiseNET train, dù trần lý thuyết là 5 FPS (`Median Δt = 0,200 s` trên các set 25 FPS như `set_5`–`set_9`), **Effective FPS gộp thực tế là 1,414 FPS** (trung vị theo video 2,388 FPS) do giới hạn quota trên các video dài (`set_4` có 2.962 ứng viên nhưng chỉ lấy 341 ảnh) và các khoảng trống không có người.

![Hình 7. Phân bố khoảng cách thời gian lấy mẫu thực tế Δt_i](assets/fig7_sampling_interval_histogram.svg)

*Giải thích Hình 7*: Biểu đồ tần suất thực tế trên 17.148 khoảng thời gian CHIRLA và 4.235 khoảng thời gian WiseNET cho thấy phân bố CHIRLA tập trung chủ yếu ở vùng 0,4–0,8 s (trung vị 0,600 s), trong khi WiseNET có đỉnh rất rõ ở vùng $\le 0{,}25\text{ s}$ (các set 25 FPS lấy sát nhịp 5 frame ở tập train) và một đỉnh phụ quanh 0,4–0,6 s (tập val/test và các video 29–30 FPS).

---

## CHƯƠNG 7 — SỐ LIỆU DATASET CUỐI CÙNG V2

### 7.1. Bảng tổng hợp Source × Split (đối chiếu hoàn toàn với `stats.json` & `DATASET_REPORT.md`)

| Source / Split | Số ảnh | % Toàn tập (÷21.489) | % Trong Split | Tổng BBox | % Tổng BBox (÷56.493) | Box/ảnh | Ảnh dương / âm | Small (<1%) | Medium (1–<10%) | Large (≥10%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chirla/train` | 13.514 | 62,89% | 80,59% | 34.365 | 60,83% | 2,54 | 13.514 / 0 | 5.232 (15,22%) | 27.063 (78,75%) | 2.070 (6,02%) |
| `wisenet/train` | 3.254 | 15,14% | 19,41% | 8.996 | 15,92% | 2,76 | 3.254 / 0 | 4.046 (44,98%) | 4.734 (52,62%) | 216 (2,40%) |
| **Tổng Train** | **16.768** | **78,03%** | **100,00%** | **43.361** | **76,75%** | **2,59** | **16.768 / 0** | **9.278 (21,40%)** | **31.797 (73,33%)** | **2.286 (5,27%)** |
| `chirla/val` | 2.189 | 10,19% | 80,21% | 5.568 | 9,86% | 2,54 | 2.189 / 0 | 383 (6,88%) | 4.795 (86,12%) | 390 (7,00%) |
| `wisenet/val` | 540 | 2,51% | 19,79% | 1.283 | 2,27% | 2,38 | 540 / 0 | 430 (33,52%) | 839 (65,39%) | 14 (1,09%) |
| **Tổng Validation** | **2.729** | **12,70%** | **100,00%** | **6.851** | **12,13%** | **2,51** | **2.729 / 0** | **813 (11,87%)** | **5.634 (82,24%)** | **404 (5,90%)** |
| `chirla/test` | 1.503 | 6,99% | 75,45% | 4.921 | 8,71% | 3,27 | 1.503 / 0 | 608 (12,36%) | 4.068 (82,67%) | 245 (4,98%) |
| `wisenet/test` | 489 | 2,28% | 24,55% | 1.360 | 2,41% | 2,78 | 489 / 0 | 474 (34,85%) | 792 (58,24%) | 94 (6,91%) |
| **Tổng Test** | **1.992** | **9,27%** | **100,00%** | **6.281** | **11,12%** | **3,15** | **1.992 / 0** | **1.082 (17,23%)** | **4.860 (77,38%)** | **339 (5,40%)** |
| **Tổng CHIRLA** | **17.206** | **80,07%** | — | **44.854** | **79,40%** | **2,61** | **17.206 / 0** | **6.223 (13,87%)** | **35.926 (80,09%)** | **2.705 (6,03%)** |
| **Tổng WiseNET** | **4.283** | **19,93%** | — | **11.639** | **20,60%** | **2,72** | **4.283 / 0** | **4.950 (42,53%)** | **6.365 (54,69%)** | **324 (2,78%)** |
| **TOÀN BỘ V2** | **21.489** | **100,00%** | — | **56.493** | **100,00%** | **2,63** | **21.489 / 0** | **11.173 (19,78%)** | **42.291 (74,86%)** | **3.029 (5,36%)** |

> **Lưu ý về phân loại kích thước**: Ngưỡng `Small (<1%)`, `Medium (1%–<10%)` và `Large (≥10%)` được định nghĩa theo **diện tích chuẩn hóa** $w_n \times h_n$ nội bộ của Dataset Builder (`qa.py` dòng 88), **không phải** ngưỡng diện tích pixel tuyệt đối ($32^2$, $96^2$) của tiêu chuẩn COCO AP.

### 7.2. Phân bố số lượng người trên mỗi ảnh (`bbox_count` từ `dataset_manifest.csv`)

| Tập dữ liệu | 1 người | 2 người | 3 người | 4 người | 5 người | ≥ 6 người | Tối đa (người/ảnh) | Tổng ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CHIRLA (toàn tập) | 5.771 (33,54%) | 3.975 (23,10%) | 3.412 (19,83%) | 1.574 (9,15%) | 1.365 (7,93%) | 1.109 (6,45%) | 9 | 17.206 |
| WiseNET (toàn tập) | 1.657 (38,69%) | 842 (19,66%) | 562 (13,12%) | 405 (9,46%) | 310 (7,24%) | 507 (11,84%) | 13 | 4.283 |
| **Toàn bộ V2** | **7.428 (34,57%)** | **4.817 (22,42%)** | **3.974 (18,49%)** | **1.979 (9,21%)** | **1.675 (7,79%)** | **1.616 (7,52%)** | **13** | **21.489** |

Gần hai phần ba bộ dữ liệu (**65,43%**, tương ứng 14.061/21.489 ảnh) chứa từ **2 người trở lên**, trong đó WiseNET có tỷ lệ cảnh đông người (≥ 6 người/ảnh) đạt **11,84%** (tối đa 13 người/ảnh), cao gần gấp đôi CHIRLA (**6,45%**, tối đa 9 người/ảnh).

### 7.3. Các biểu đồ phân tích định lượng

![Hình 1. Phân bố số lượng ảnh theo Split và Nguồn](assets/fig1_images_stacked_source_split.svg)

*Giải thích Hình 1*: Tập train chiếm ưu thế lớn (16.768 ảnh = 78,03%), kế đến là val (2.729 ảnh = 12,70%) và test (1.992 ảnh = 9,27%). Cả ba split đều có mặt đủ cả hai nguồn dữ liệu.

![Hình 2. Tỷ trọng đóng góp giữa CHIRLA và WiseNET](assets/fig2_source_contribution_share.svg)

*Giải thích Hình 2*: Tỷ trọng CHIRLA/WiseNET khá đồng nhất giữa train (80,59% / 19,41%) và val (80,21% / 19,79%); ở test, WiseNET tăng lên **24,55%** do CHIRLA test chỉ còn 9/14 AVI có nhãn dương. Vì CHIRLA chiếm ~80% số ảnh, khi đánh giá mô hình bắt buộc phải báo cáo **equal-weight source macro mAP** bên cạnh micro mAP gộp.

![Hình 3. Tổng số Bounding Box và mật độ theo Split và Nguồn](assets/fig3_bboxes_by_source_split.svg)

*Giải thích Hình 3*: Tập test có mật độ trung bình **3,15 box/ảnh**, cao hơn đáng kể so với train (**2,59**) và val (**2,51**), chủ yếu do CHIRLA test có mật độ **3,27 box/ảnh** (đặc biệt `camera_3` đạt 4,75 box/ảnh).

![Hình 4. Phân bố kích thước Bounding Box theo Nguồn × Split](assets/fig4_bbox_size_distribution.svg)

*Giải thích Hình 4*: Sự khác biệt phân bố kích thước giữa hai nguồn rất rõ rệt: WiseNET có **33,5%–45,0%** hộp thuộc nhóm Small (<1% diện tích), trong khi CHIRLA chủ yếu thuộc nhóm Medium (**78,8%–86,1%**). Điều này biến WiseNET thành bài kiểm tra khắt khe hơn cho khả năng phát hiện đối tượng nhỏ của YOLOv8n so với YOLOv8m/x.

---
<!-- 
## CHƯƠNG 8 — PHÂN BỐ THEO CAMERA, VIDEO VÀ RECORDING GROUP

### 8.1. Phân bố chi tiết theo Camera (CHIRLA `camera_1`–`7` và WiseNET `SmartCamera_1`–`6`)

| Nguồn | Camera | Train (ảnh) | Val (ảnh) | Test (ảnh) | Tổng ảnh | % Nguồn | Tổng BBox | Box/ảnh (gộp) | Nhận xét độ phủ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| CHIRLA | `camera_1` | 2.306 | 451 | 450 | **3.207** | 18,64% | 8.741 | 2,73 | Có mặt đủ 3 split |
| CHIRLA | `camera_2` | 2.633 | 450 | 350 | **3.433** | 19,95% | 8.544 | 2,49 | Có mặt đủ 3 split |
| CHIRLA | `camera_3` | 2.797 | 446 | 450 | **3.693** | 21,46% | 13.899 | 3,76 | Cao nhất CHIRLA (cả ảnh & box) |
| CHIRLA | `camera_4` | 1.427 | 412 | 200 | **2.039** | 11,85% | 3.568 | 1,75 | Có mặt đủ 3 split; nhiều box Large |
| CHIRLA | `camera_5` | 1.806 | 174 | 53 | **2.033** | 11,82% | 4.956 | 2,44 | Ít mẫu ở test (53 ảnh) |
| CHIRLA | `camera_6` | 1.090 | 118 | **0** | **1.208** | 7,02% | 1.848 | 1,53 | **Thiếu hoàn toàn ở Test** (2 AVI bị loại) |
| CHIRLA | `camera_7` | 1.455 | 138 | **0** | **1.593** | 9,26% | 3.298 | 2,07 | **Thiếu hoàn toàn ở Test** (2 AVI bị loại) |
| WiseNET | `SmartCamera_1` | 237 | 14 | 60 | **311** | 7,26% | 455 | 1,46 | Rất ít ở val (14 ảnh); nhiều box Large |
| WiseNET | `SmartCamera_2` | 766 | 141 | 125 | **1.032** | 24,10% | 1.690 | 1,64 | Có mặt đủ 3 split |
| WiseNET | `SmartCamera_3` | 204 | 45 | 112 | **361** | 8,43% | 1.204 | 3,34 | Ít ở train/val (một số set không có GT) |
| WiseNET | `SmartCamera_4` | 1.073 | 198 | 91 | **1.362** | 31,80% | 4.357 | 3,20 | Cao nhất WiseNET; nhiều box Small |
| WiseNET | `SmartCamera_5` | 974 | 142 | 101 | **1.217** | 28,41% | 3.933 | 3,23 | Cao thứ hai WiseNET |
| WiseNET | `SmartCamera_6` | **0** | **0** | **0** | **0** | **0,00%** | **0** | — | **Vắng mặt hoàn toàn ở cả 3 split** |

![Hình 5. Phân bố số lượng ảnh theo Camera](assets/fig5_camera_distribution.svg)

![Hình 6. Phân bố số lượng ảnh theo Recording Group](assets/fig6_group_distribution.svg)

### 8.2. Phân tích mức độ mất cân đối và nguyên nhân thiếu camera

1. **Vắng mặt hoàn toàn `SmartCamera_6` trong WiseNET**: Toàn bộ 7 video của camera 6 (`video5_6` đến `video11_6`) đều có **0 annotated frames** trong gói PD-MAN gốc (`annotated_frames = 0` trong `wisenet_before_after.csv`), nên bị loại toàn bộ. Ngoài ra, `set_1`–`set_4` vốn chỉ có 5 camera. Vì vậy, tập xuất WiseNET thực chất chỉ phủ **5/6 camera** (`SmartCamera_1`–`5`), được phản ánh chính xác trong `coverage.json` (`original_cameras: 5` vì các video không có bản ghi JSON cho camera 6 có `camera = 'unknown'`).
2. **Thiếu `camera_6` và `camera_7` trong CHIRLA test**: Cả hai sequence test (`seq_001` và `seq_006`) đều không có bbox dương hợp lệ ở `camera_6` và `camera_7` (4 AVI bị loại), làm độ phủ camera CHIRLA test còn **5/7 (71,43%)** (vẫn đạt ngưỡng tối thiểu `0,5` trong `dataset.yaml`).
3. **Mức độ mất cân đối giữa các camera**:
   - Trong CHIRLA, tỷ số camera lớn nhất / nhỏ nhất là `camera_3` (3.693) / `camera_6` (1.208) = **3,06 lần**.
   - Trong WiseNET (xét 5 camera có mẫu), tỷ số là `SmartCamera_4` (1.362) / `SmartCamera_1` (311) = **4,38 lần**; riêng `SmartCamera_4` và `SmartCamera_5` đã chiếm **60,21%** tổng số ảnh WiseNET (2.579/4.283 ảnh).
4. **Đóng góp theo Recording Group**:
   - Ở CHIRLA train, 6 sequence đóng góp tương đối đồng đều từ **1.598 ảnh** (`seq_007`, chỉ có 3 AVI) đến **2.615 ảnh** (`seq_026`).
   - Ở WiseNET train, 7 recording set đóng góp từ **341 ảnh** (`set_4`) đến **575 ảnh** (`set_6`). Đáng chú ý, `set_4` có số ứng viên trực tiếp lớn nhất (2.962) nhưng chỉ giữ 341 ảnh do bị chặn bởi ngân sách phân bổ đều theo group và cấu trúc bin thời gian; ngược lại `set_9` chỉ còn 2 AVI dùng được nhưng giữ 100% ứng viên trực tiếp (393/393 ảnh, 2.263 box — mật độ 5,76 box/ảnh).

---

## CHƯƠNG 9 — QUY TRÌNH LỌC DỮ LIỆU VÀ QA

### 9.1. Giải thích và phân tách toàn bộ các bộ đếm Rejection (V2)

Trong `build.json` và `DATASET_REPORT.md`, bộ đếm rejection gộp trên toàn bộ 106 AVI được đưa vào `build_shards()` và 26 AVI bị loại trước đó như sau:

| Loại Rejection | Số lượng (V2) | Nguồn phát sinh (ước tách từ `wisenet_before_after.csv`) | Ý nghĩa kỹ thuật |
|---|---:|---|---|
| `empty_unverified` | **169.348** | CHIRLA: 169.348 / WiseNET: 0 | Frame có khóa JSON nhưng danh sách detection rỗng (`[]`); bị loại, **không** coi là ảnh âm |
| `no_annotation` | **54.541** | WiseNET: 54.541 / CHIRLA: 0 | Frame giải mã tồn tại trong AVI (trong 48 AVI WiseNET được dùng) nhưng không xuất hiện trong mảng `frames` của JSON PD-MAN |
| `propagated_not_selected` | **42.571** | WiseNET: 42.571 / CHIRLA: 0 | Frame trung gian (`i % 5 != 0`) có bbox được truyền từ frame trực tiếp liền trước; bị tách và không xuất ra dataset |
| `not_sampled` | **349.461** | CHIRLA: 343.096 / WiseNET: 6.365 | Frame hợp lệ (dương, đúng cadence) nhưng không được chọn do ràng buộc temporal bins, spacing tối thiểu và quota từng video |
| `invalid_bbox` | **260** | WiseNET: 260 / CHIRLA: 0 | Frame có ít nhất 1 bbox suy biến, ngoài ảnh > 20% diện tích, NaN/Inf hoặc trùng bbox trong cùng frame |
| `train_local_near_duplicate` | **140** | CHIRLA: 139 / WiseNET: 1 | Ảnh train liên tiếp bị loại do quá giống ảnh liền trước (pHash ≤ 2 + bbox giống hệt; WiseNET thêm ngưỡng grayscale diff ≤ 1,0) |
| `video_not_materialized` | **26** | CHIRLA: 12 AVI / WiseNET: 14 AVI | **Đơn vị là số video AVI** (không phải số frame!) bị loại ở bước `auto_plan()` do không có mapping 0/1 hợp lệ hoặc 0 bbox dương hợp lệ |

> **Cảnh báo về mẫu số**: Không được cộng trực tiếp 7 bộ đếm trên lại với nhau vì `video_not_materialized` đếm theo **đơn vị AVI** (26 AVI), còn 6 bộ đếm kia đếm theo **đơn vị frame** trên 106 AVI được xử lý (và ở WiseNET, `invalid_bbox = 260` xảy ra trước kiểm tra `i % 5 != 0` trong `selected_rows()` dòng 49–57 nên đã bao gồm cả frame trung gian lẫn frame trực tiếp có bbox lỗi).

### 9.2. Kiểm định toàn vẹn, chống rò rỉ và trạng thái QA

| Hạng mục kiểm định | Trạng thái V2 | Bằng chứng đo thực tế |
|---|---|---|
| **Số AVI sàng lọc / sử dụng / loại** | 132 / 106 / 26 | CHIRLA: 58/70 dùng (12 loại); WiseNET: 48/62 dùng (14 loại, trong đó **23 AVI `BASE_AMBIGUOUS`** được khôi phục) |
| **Kiểm định ảnh & nhãn xuất (`audit()`)** | **PASS** | 21.489 JPEG giải mã đúng kích thước gốc, 21.489 tệp `.txt` khớp số box & tọa độ trong $[0, 1]$, không trùng dòng nhãn, khớp SHA-256 |
| **Kiểm định độ phủ (`coverage.json`)** | **PASS** | `issues = []`, `missing_groups = []` trên cả 6 tổ hợp `source/split`; đạt ngưỡng tối thiểu 100 ảnh/split, 20 ảnh/nhóm eval, ≥50% camera, ≥25% AVI |
| **Trùng chính xác xuyên split (`LEAKAGE_STOP`)** | **PASS (0 match)** | 0 exact AVI match, 0 exact decoded pixel match, 0 exact JPEG match giữa train/val/test |
| **Cảnh báo nguồn (`source_audit.json`)** | **52 nhóm cảnh báo** | Phân loại bằng `followup.classify()`: **0 `CONFIRMED_DUPLICATE`**, **0 `HIGH_RISK_REVIEW`**, **36 `INSUFFICIENT_EVIDENCE`**, **16 `TIMESTAMP_ONLY_WARNING`** (32 cảnh báo giao nhau đồng hồ `inXSDDateTime` ở WiseNET) |
| **Cảnh báo pHash xuyên split (`near_duplicates.json`)** | **307.464 cặp (WARNING)** | Cắt lưu 10.000 cặp đầu (trong 10.000 cặp: Hamming = 2 có 3.368 cặp, Hamming = 4 có 6.632 cặp); phản ánh nền tĩnh cùng camera, **không phải** bằng chứng rò rỉ |
| **Khóa toàn vẹn (`dataset_lock.json`)** | **PASS** | `schema = 2`, băm SHA-256 toàn bộ cây tệp, `dataset_hash = e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704` |
| **Human Visual Review** | **`SKIPPED_BY_USER` (`NOT_VERIFIED`)** | Chưa có bản xác nhận thủ công alignment/completeness trên 21 group sheets (`qa_status.json`: `visual = "SKIPPED_BY_USER"`) | -->
<!-- 
---

## CHƯƠNG 10 — SO SÁNH DATASET V1 VÀ V2

Do bản dựng V2 chạy với `wisenet_baseline = null` (`build.json`), cột `before_*` trong `wisenet_before_after.csv` để trống theo đúng quy tắc không tự điền số liệu chưa gắn kèm. Do đó, bảng so sánh dưới đây đối chiếu trực tiếp các **tổng số liệu đã ghi nhận giữa báo cáo Kaggle V1 và báo cáo Kaggle V2**:

| Chỉ số | Dataset V1 | Dataset V2 | Thay đổi tuyệt đối | Thay đổi tương đối (%) |
|---|---:|---:|---:|---:|
| **Tổng số ảnh (Train + Val + Test)** | 18.801 | **21.489** | +2.688 | **+14,30%** |
| Ảnh Train | 14.305 | **16.768** | +2.463 | **+17,22%** |
| Ảnh Validation | 2.744 | **2.729** | −15 | −0,55% |
| Ảnh Test | 1.752 | **1.992** | +240 | **+13,70%** |
| **Riêng WiseNET Train** | 791 | **3.254** | **+2.463** | **+311,38%** |
| **Tổng số Bounding Box** | 48.676 | **56.493** | +7.817 | **+16,06%** |
| **Tổng số AVI được sử dụng** | 83 / 132 | **106 / 132** | **+23 AVI** | **+27,71%** |

### Phân tích nguyên nhân gốc rễ của bước nhảy V1 → V2

1. **Khắc phục loại oan 23 video `BASE_AMBIGUOUS`**: Ở V1, mọi video WiseNET có `min(frameNumber) >= 1` và `max(frameNumber) < source_frames` đều thỏa cả base 0 và base 1 nên bị gắn `BASE_AMBIGUOUS` và loại bỏ (riêng train mất 15/40 AVI). V2 chuẩn hóa theo bài báo PMC6838453 (0-based) và chỉ loại khi base 0 thực sự mâu thuẫn với biên giải mã, khôi phục thành công **23 AVI có ảnh giữ lại** (15 ở train, 2 ở val, 6 ở test) — trùng khớp hoàn toàn với mức tăng `+23 AVI` từ 83 lên 106.
2. **Loại bỏ bộ lọc `unknown_repeated_consecutive_bbox` gây xóa nhầm**: Ở V1, 17.973 frame WiseNET train bị xóa vì hộp bao trùng frame liền trước do cơ chế truyền nhãn 4 frame của WiseNET. V2 bỏ cơ chế lọc lặp bbox cho WiseNET và chuyển sang chọn thẳng nhịp trực tiếp `i % 5 == 0` (`direct_by_published_cadence`), giữ nguyên độ sạch của nhãn trực tiếp mà không mất các trường hợp người đứng yên.
3. **Nới trần tốc độ lấy mẫu WiseNET train từ 1 FPS lên 5 FPS**: V1 ép `unknown_train_spacing_seconds = 1,0 s` (1 FPS). V2 đặt `wisenet_train_max_fps = 5,0` (0,20 s), giúp khai thác hiệu quả hơn các set 25 FPS (`set_5`–`set_9`) trong khi vẫn kiểm soát ảnh trùng cục bộ.
4. **Giới hạn còn lại sau V2**: Số ảnh WiseNET train đạt **3.254 ảnh** (chưa chạm quota trần 5.000 ảnh, vì chỉ còn 6.703 `direct_candidates` trên toàn bộ 30 AVI train và ngân sách phân bổ cố định theo từng set/camera không chuyển chéo); `SmartCamera_6` vẫn bằng 0 vì không có GT gốc; và visual review của 23 AVI được khôi phục vẫn ở trạng thái `NOT_VERIFIED`. -->
<!-- 
---

## CHƯƠNG 11 — ĐÁNH GIÁ CHẤT LƯỢNG VÀ TÍNH ĐẠI DIỆN

### 11.1. Ưu điểm đã được chứng minh bằng dữ liệu

- **Đa nguồn, đa camera, đa độ phân giải**: Kết hợp 2 hệ thống camera trong nhà (1080×720, 1280×720 và 640×480), phủ 12 góc máy thực tế (7 CHIRLA + 5 WiseNET) với dải kích thước người từ nhỏ (<1%: 19,78%) đến lớn (≥10%: 5,36%) và 65,43% ảnh có nhiều người.
- **Chống rò rỉ nghiêm ngặt theo nhóm quay**: Khóa cứng 21 recording group vào train/val/test, xác minh 0 exact duplicate xuyên split trên toàn bộ ảnh và AVI.
- **Chuẩn hóa nhất quán và tái lập cao**: Một lớp duy nhất `0: person`, giữ nguyên độ phân giải gốc, toàn bộ 21.489 ảnh/nhãn được kiểm định giải mã và khóa SHA-256 (`dataset_hash`).
- **Tăng trưởng mạnh dữ liệu WiseNET trong V2**: WiseNET train tăng gấp **4,11 lần** (791 → 3.254 ảnh), giảm nguy cơ mô hình bỏ qua đặc trưng người nhỏ của WiseNET khi fine-tuning.

### 11.2. Hạn chế đã chứng minh và rủi ro cần kiểm tra thêm

| Nhóm | Hạn chế / Rủi ro | Phân loại | Tác động đến nghiên cứu |
|---|---|---|---|
| **Chỉ có ảnh dương (Positive-only)** | 0 ảnh âm (`negative = 0`) trên cả 21.489 ảnh | **Đã chứng minh** | Không đo được trực tiếp tỷ lệ báo động giả (false positive rate) trên khung hình trống hoàn toàn |
| **Thiếu camera cục bộ** | WiseNET thiếu `SmartCamera_6` (0 ảnh); CHIRLA test thiếu `camera_6` & `camera_7` | **Đã chứng minh** | Điểm mAP test không phản ánh 2 góc nhìn của CHIRLA và 1 góc nhìn của WiseNET |
| **Ít nhóm độc lập ở Val/Test** | Mỗi nguồn chỉ có 2 recording group ở val và 2 ở test | **Đã chứng minh** | Phương sai ước lượng mAP theo phiên ghi hình có thể lớn; các frame trong cùng video tương quan thời gian cao |
| **Cùng bối cảnh/tòa nhà giữa train và test** | Cùng hệ thống camera cố định quay nhiều phiên tại cùng tòa nhà | **Đã chứng minh** | Tập test đánh giá tổng quát hóa theo phiên/thời gian, chưa chứng minh tổng quát hóa sang tòa nhà/môi trường mới |
| **Thiên lệch bán tự động ở CHIRLA** | CHIRLA khởi tạo bbox bằng YOLOv8x trước khi chỉnh tay | **Rủi ro đã nhận diện** | Có thể thiên vị nhẹ cho họ YOLOv8 (nhất là YOLOv8x) trên CHIRLA test |
| **Chưa có Human Visual Review** | `visual = SKIPPED_BY_USER (NOT_VERIFIED)` | **Chưa xác minh** | Chưa có xác nhận trực quan bằng mắt người về độ khớp base-0 trên 23 AVI WiseNET khôi phục và độ đầy đủ nhãn trên 21 group sheets |
| **307.464 cặp pHash & 32 cảnh báo đồng hồ** | Các cảnh báo nền tĩnh và chồng lấn `inXSDDateTime` ở WiseNET | **Rủi ro cần lưu ý** | Không có exact match, nhưng chưa chứng minh độc lập tuyệt đối mọi khung hình không được kiểm tra |

---

## CHƯƠNG 12 — KHẢ NĂNG SỬ DỤNG ĐỂ HUẤN LUYỆN YOLOV8

1. **Mức độ phù hợp cho fine-tuning YOLOv8n / YOLOv8m / YOLOv8x**: Với **16.768 ảnh train (43.361 bbox)**, **2.729 ảnh val (6.851 bbox)** và **1.992 ảnh test (6.281 bbox)**, quy mô V2 đủ lớn để thực hiện fine-tuning có kiểm soát và so sánh định lượng giữa ba kiến trúc YOLOv8n, YOLOv8m và YOLOv8x theo lộ trình 2 giai đoạn trong `docs/experiment_protocol.md` (không đưa ra bất kỳ dự đoán nào về mức mAP đạt được trước khi chạy thực nghiệm).
2. **Yêu cầu bắt buộc dùng chung dataset và split**: Cả 6 mô hình (3 baseline COCO `B-N/B-M/B-X` và 3 mô hình fine-tuned `FT-N/FT-M/FT-X`) phải tiêu thụ **chính xác cùng bản khóa `dataset_hash = e035c889...`**, cùng độ phân giải letterbox `640`, và tuyệt đối không dùng tập `test` để chọn siêu tham số hay dừng sớm (early stopping chỉ dựa trên `val`).
3. **Bắt buộc báo cáo tách nguồn và macro equal-weight**: Vì CHIRLA chiếm **75,45%** tập test (1.503/1.992 ảnh), chỉ báo cáo micro mAP gộp sẽ che khuất hiệu năng trên WiseNET (nơi có 34,85% box nhỏ và không có thiên lệch khởi tạo YOLOv8x). Báo cáo thực nghiệm phải công bố đồng thời: **CHIRLA test**, **WiseNET test**, **Equal-weight Source Macro**, và **Pooled Micro**.
4. **Hệ chỉ số đánh giá khuyến nghị**: Báo cáo đầy đủ `mAP@0.50`, `mAP@0.50:0.95`, `mAP@0.75`, đường cong Precision–Recall, `Precision`, `Recall`, `F1` tại ngưỡng đã đăng ký trước, `TP/FP/FN`, AP theo kích thước bbox (phân biệt rõ ngưỡng COCO và ngưỡng nội bộ), và phân rã theo camera/group.
5. **Khi nào cần bổ sung ảnh negative**: Nên giữ nguyên bộ V2 làm benchmark positive-only cố định cho so sánh mô hình nội bộ để bảo toàn tính tái lập; nếu triển khai thực tế vào hệ thống giám sát 24/7 (nơi phần lớn khung hình trống người), cần xây dựng thêm một tập kiểm định ảnh âm đã xác minh độc lập (verified true negatives) để đo tỷ lệ báo động giả (FP/giờ).
6. **Khuyến nghị trước khi khóa benchmark cuối cùng**: Nên dành 15–20 phút xem trực tiếp 21 ảnh contact sheet trong `previews/groups/` (nhất là 23 AVI WiseNET khôi phục) để chuyển trạng thái từ `SKIPPED_BY_USER (NOT_VERIFIED)` sang xác nhận trực quan có hồ sơ trước khi công bố kết quả cuối của luận văn/đồ án.

---

## CHƯƠNG 13 — KẾT LUẬN

Dựa trên phân tích mã nguồn Dataset Builder V2 và toàn bộ 20 tệp metadata thực tế của lần chạy Kaggle (`run_key = 951fc13a...`, `dataset_hash = e035c889...`), báo cáo rút ra 11 kết luận định lượng sau:

1. **Quy mô hai nguồn gốc**: CHIRLA gồm 10 sequence, 7 camera, 70 AVI (`1080×720`, 30,0 FPS, `FMP4`), tổng 596.345 frame (19.878,17 giây); WiseNET gồm 11 recording set, 6 camera, 62 AVI (20 AVI `1280×720` ở 29–30 FPS thuộc `set_1`–`set_4`; 42 AVI `640×480` ở 25 FPS thuộc `set_5`–`set_11`), tổng 121.771 frame (4.359,89 giây) và 53.480 frame có nhãn PD-MAN.
2. **Số video sử dụng**: Sử dụng **106/132 AVI** (**58/70 CHIRLA** và **48/62 WiseNET**, trong đó có 23 AVI WiseNET `BASE_AMBIGUOUS` được khôi phục); loại 26 AVI không có bbox dương hợp lệ.
3. **Phương pháp chia tập**: Chia cố định theo **group split** ở mức sequence (CHIRLA: 6/2/2) và recording set (WiseNET: 7/2/2), đạt tỷ lệ ảnh thực tế **78,03% train / 12,70% val / 9,27% test**.
4. **Quy tắc chọn frame**: CHIRLA chọn ảnh dương theo temporal bins với khoảng cách tối thiểu 0,35 s (≥ 11 frame), cân bằng độ khó ở train và giữ tự nhiên ở val/test; WiseNET chỉ chọn nhịp gán nhãn thủ công trực tiếp `0, 5, 10, …` (loại 42.571 frame truyền), trần 5 FPS ở train (0,20 s) và 0,35 s ở val/test.
5. **Khoảng thời gian lấy mẫu thực tế**: Đo trên 21.383 cặp ảnh liên tiếp, trung vị $\Delta t$ là **0,600 s** (CHIRLA train, 0,976 FPS hiệu dụng), **0,367 s** (CHIRLA val), **0,667 s** (CHIRLA test), **0,200 s** (WiseNET train, 1,414 FPS hiệu dụng gộp / 2,388 FPS trung vị AVI), **0,400 s** (WiseNET val) và **0,500 s** (WiseNET test).
6. **Quy mô đầu ra V2**: **21.489 ảnh JPEG độ phân giải gốc** (100% ảnh dương, 0 ảnh âm) và **56.493 bounding box** (trung bình 2,63 box/ảnh; 19,78% Small, 74,86% Medium, 5,36% Large).
7. **Tỷ trọng hai nguồn**: CHIRLA chiếm **80,07% số ảnh** (17.206) và **79,40% số box** (44.854); WiseNET chiếm **19,93% số ảnh** (4.283) và **20,60% số box** (11.639).
8. **Độ cân bằng camera & nhóm quay**: Chưa cân bằng tuyệt đối — WiseNET thiếu hoàn toàn `SmartCamera_6` (0 ảnh) và tập trung 60,21% ảnh ở `SmartCamera_4` & `5`; CHIRLA test thiếu `camera_6` và `camera_7` (0 ảnh); tỷ số camera lớn nhất/nhỏ nhất là 3,06× (CHIRLA) và 4,38× (WiseNET).
9. **Kiểm soát rủi ro dữ liệu**: Đã loại bỏ rò rỉ exact duplicate xuyên split (0 match), loại 260 frame lỗi bbox, loại 42.571 frame propagated, khóa toàn vẹn SHA-256 toàn cây tệp và lưu vết đầy đủ 52 nhóm cảnh báo nguồn.
10. **Khả năng dùng để so sánh YOLOv8n/m/x**: Đủ điều kiện kỹ thuật về quy mô, tính tái lập và cấu trúc chia tập để làm nền tảng huấn luyện/so sánh YOLOv8n/m/x, với điều kiện báo cáo tách nguồn + macro equal-weight và không tự suy diễn hiệu năng trên ảnh âm.
11. **Hạn chế nghiên cứu còn tồn tại**: Dataset chỉ chứa ảnh dương, ít nhóm độc lập ở val/test (2 nhóm/nguồn), trùng bối cảnh tòa nhà giữa train/test, nguy cơ thiên lệch YOLOv8x ở CHIRLA, và bước duyệt trực quan thủ công V2 đang ở trạng thái `SKIPPED_BY_USER (NOT_VERIFIED)`.

---

## TÀI LIỆU THAM KHẢO

1. Domínguez-Dáger, B., Escalona, F., Gomez-Donoso, F., & Cazorla, M. (2025). *CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis*. arXiv:2502.06681. https://arxiv.org/abs/2502.06681
2. CHIRLA Official Code & Dataset Repositories: https://github.com/bdager/CHIRLA ; https://huggingface.co/datasets/bdager/CHIRLA (commit `feccdddae600cf897841a5e0b2475ee0668f9ec3`); GUI serialization: https://github.com/bdager/preid-labeling-gui/blob/1f4049a8309b8fbef94cb1d366da04b0ddee4888/utils/savings.py
3. Marroquin, R., Dubois, J., & Nicolle, C. (2019). *WiseNET: An indoor multi-camera multi-space dataset with contextual information and annotations for people detection and tracking*. Data in Brief, 27, 104654. https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/
4. Marroquin, R., Dubois, J., & Nicolle, C. (2019). *WiseNET Dataset (Version 1)*. 4TU.ResearchData. https://doi.org/10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44 ; https://data.4tu.nl/v2/articles/12714416/versions/1
5. Marroquin, R., Dubois, J., & Nicolle, C. (2018). *Ontology for a Panoptes building: Exploiting contextual information and a smart camera network*. Semantic Web, 9(6), 803–828. https://doi.org/10.3233/SW-180298

---

## PHỤ LỤC A — THUẬT TOÁN LẤY MẪU VÀ PHÂN BỔ NGÂN SÁCH

Mã nguồn thực thi tại [`src/chirla_wisenet/sampling.py`](../../src/chirla_wisenet/sampling.py) và [`src/chirla_wisenet/builder.py`](../../src/chirla_wisenet/builder.py):

1. **Hàm xếp hạng xác định (`rank`)**: `SHA256(f"{seed}:{value}")` với `seed = 42` đảm bảo thứ tự phá vỡ hòa (tie-breaking) độc lập với thứ tự duyệt hệ thống tệp.
2. **Phân bổ ngân sách (`allocate`)**:
   - Tầng 1 (Group): $Q_g = \lfloor B / G \rfloor + \mathbb{I}(\text{rank}_g < B \bmod G)$.
   - Tầng 2 (Camera trong group): $Q_{g,c} = \lfloor Q_g / C_g \rfloor + \mathbb{I}(\text{rank}_c < Q_g \bmod C_g)$.
   - Tầng 3 (Video trong camera): $Q_{g,c,v} = \lfloor Q_{g,c} / V_{g,c} \rfloor + \mathbb{I}(\text{rank}_v < Q_{g,c} \bmod V_{g,c})$.
3. **Chọn frame theo Temporal Bins (`choose`)**:
   - Chia đoạn `[min_idx, max_idx + 1)` thành $Q$ bin đều nhau.
   - Với mỗi bin `b` tăng dần, lọc `candidates = [i for i in indexes if not result or i - result[-1] >= ceil(spacing * fps)]`.
   - Chọn phần tử tối tiểu hóa khóa `(counts[category] if (split == 'train' and not pdman) else 0, abs(i - center_b), rank(seed, i))`.

---

## PHỤ LỤC B — BẢNG ĐỐI CHIẾU NGUỒN SỐ LIỆU VÀ CÁC MỤC CHƯA XÁC MINH

| Nhóm số liệu | Tệp nguồn xác minh trực tiếp | Trạng thái |
|---|---|---|
| Số ảnh, bbox, kích thước Small/Medium/Large theo source/split/camera | `metadata/stats.json`, `DATASET_REPORT.md` | **Đã xác minh 100%** |
| Độ phủ camera, video, recording group | `metadata/coverage.json`, `metadata/videos.json` | **Đã xác minh 100%** |
| FPS, độ phân giải, FourCC, tổng frame, thời lượng của toàn bộ 132 AVI | `metadata/source_audit.json`, `metadata/videos.json` | **Đã xác minh 100%** |
| Khoảng cách thời gian lấy mẫu thực tế $\Delta t_i$, Effective FPS, phân bố `bbox_count` | `metadata/dataset_manifest.csv` (21.489 dòng) + `metadata/videos.json` | **Đã xác minh 100%** |
| Thống kê WiseNET theo video/camera/set/split (`direct_candidates`, `propagated_not_selected`, ...) | `metadata/wisenet_before_after.csv` | **Đã xác minh 100%** |
| Thông tin bản dựng, hàm băm khóa, trạng thái visual review | `metadata/build.json`, `metadata/dataset_lock.json`, `metadata/qa_status.json`, `metadata/visual_review.json` | **Đã xác minh 100%** |
| Phân loại 52 cảnh báo nguồn, 32 cảnh báo timestamp, 307.464 cặp pHash | `metadata/source_audit.json`, `metadata/cross_split_timestamp_warnings.json`, `metadata/near_duplicates.json` | **Đã xác minh 100%** |
| So sánh V1 vs V2 ở mức tổng hợp | Báo cáo Kaggle V1 (do người dùng cung cấp) vs báo cáo Kaggle V2 | **Đã xác minh ở mức tổng** |
| So sánh V1 vs V2 chi tiết từng AVI trong `wisenet_before_after.csv` | Thiếu thư mục `WISE_BASELINE_METADATA` của V1 (`wisenet_baseline: null`) | **Chưa có đủ dữ liệu để xác minh** (cần bổ sung `videos.json`, `inventory.json`, `samples.jsonl` của V1) |
| Tổng số bbox thô trước khi lấy mẫu của toàn bộ 70 AVI CHIRLA | `inventory.json` lưu số frame dương (`positives`), không lưu tổng box thô trước sampling | **Chưa có đủ dữ liệu để xác minh** (chỉ trích dẫn ~1 triệu bbox theo công bố bài báo) |
| Đánh giá trực quan alignment & completeness trên ảnh thật (21 group sheets) | `qa_status.json`: `SKIPPED_BY_USER (NOT_VERIFIED)`; không có ảnh `previews/` trên máy cục bộ | **Chưa xác minh (`NOT_VERIFIED`)** — cần xem `previews/groups/*.jpg` trên Kaggle |
| Hiệu năng thực nghiệm YOLOv8n/m/x (mAP, FPS, VRAM, INT8) | Chưa thuộc Phase 01; chưa có Notebook 02–05 | **Chưa thực hiện (`NOT_VERIFIED`)** | -->
