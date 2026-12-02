"""Generate Notebook A (01A_Package_Dataset_For_Colab.ipynb) and Notebook B (02_COCO_Baseline_Colab.ipynb)."""
import base64
import hashlib
import io
import zipfile
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def build_helper_bundle():
    paths = sorted([
        ROOT / 'src/chirla_wisenet/__init__.py',
        ROOT / 'src/chirla_wisenet/core.py',
        ROOT / 'src/chirla_wisenet/baseline.py',
    ])
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            member = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o644 << 16
            z.writestr(member, p.read_text(encoding='utf-8').encode(), compress_type=zipfile.ZIP_DEFLATED)
    payload = out.getvalue()
    code_id = hashlib.sha256(payload).hexdigest()
    chunks = base64.b64encode(payload).decode('ascii')
    literal = '\n'.join(repr(chunks[i:i+100]) for i in range(0, len(chunks), 100))
    return code_id, literal


def write_notebook(content, prefix, out_path):
    cells = []
    for index, (kind, text) in enumerate(content):
        cell = nb.v4.new_code_cell(text) if kind == 'code' else nb.v4.new_markdown_cell(text)
        cell.id = f'{prefix}-{index:02d}'
        if kind == 'code':
            compile(text, cell.id, 'exec')
        cells.append(cell)
    notebook = nb.v4.new_notebook(
        cells=cells,
        metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    )
    nb.validate(notebook)
    nb.write(notebook, out_path)


def generate_notebook_a(code_id, literal):
    content = [
        ('markdown', '''# 01A — Package Dataset V2 For Google Colab (Kaggle CPU)

**Mục đích:** Đọc Dataset CHIRLA + WiseNET V2 đã khóa từ Output của Notebook `01_Build_Dataset` trên Kaggle và đóng gói thành **một tệp ZIP duy nhất** (`/kaggle/working/CHIRLA_WiseNET_V2_Colab.zip`) kèm `package_manifest.json` để tải nhanh sang Google Colab mà không phải tải 21.489 tệp rời.

### Yêu cầu cấu hình trên Kaggle
- **Accelerator:** `None` (chỉ dùng CPU, **không tốn quota GPU**).
- **Add Input:** Chọn **Notebook Outputs** → gắn Output đã lưu của **Notebook 01 V2**.
- **Lưu Output:** Sau khi kiểm tra chạy ổn, bấm **Save Version** → chọn **Save & Run All (Commit)** để tệp ZIP và `package_manifest.json` được lưu vào Output của version đó. Không cần tải ZIP về Windows.'''),

        ('code', '''from pathlib import Path

# === CẤU HÌNH ĐÓNG GÓI ===
DATASET_ROOT = None            # Để None để tự tìm Dataset V2 đã khóa dưới /kaggle/input/
EXPECTED_DATASET_HASH = None   # Tùy chọn: điền dataset_hash V2 để kiểm tra khớp tuyệt đối
INPUT_ROOT = Path("/kaggle/input")
OUT_ZIP = Path("/kaggle/working/CHIRLA_WiseNET_V2_Colab.zip")
OUT_MANIFEST = Path("/kaggle/working/package_manifest.json")
RESERVE_BYTES = 1_000_000_000  # Giữ trống tối thiểu ~1 GB trên /kaggle/working

if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Notebook 01A phải chạy trên Kaggle CPU (không tải/đóng gói dataset trên Windows).")
print("Input root:", INPUT_ROOT)
print("Output ZIP:", OUT_ZIP)'''),

        ('code', f'''import base64
import hashlib
import io
import sys
import zipfile

CODE_ID = {code_id!r}
BUNDLE = (
{literal}
)
payload = base64.b64decode(BUNDLE, validate=True)
if hashlib.sha256(payload).hexdigest() != CODE_ID:
    raise RuntimeError("Embedded helper bundle integrity failure")
pkg_root = Path("/kaggle/working/.cw-package-helper") / CODE_ID
pkg_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(pkg_root)
src_dir = str(pkg_root / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from chirla_wisenet.baseline import (
    discover_locked_dataset,
    package_locked_dataset_zip,
    validate_dataset_samples,
)
print("Helper bundle ready. CODE_ID:", CODE_ID[:16])'''),

        ('code', '''# === TỰ ĐỘNG TÌM VÀ XÁC MINH DATASET V2 ĐÃ KHÓA ===
import json

dataset_info = discover_locked_dataset(
    INPUT_ROOT,
    explicit_root=DATASET_ROOT,
    expected_hash=EXPECTED_DATASET_HASH,
)
sample_audit = validate_dataset_samples(dataset_info["root"], sample_check_limit=24)

print("Đã tìm thấy Dataset V2 hợp lệ:")
print("  Root         :", dataset_info["root"])
print("  Schema       :", dataset_info["schema"])
print("  Dataset hash :", dataset_info["dataset_hash"])
print("  Visual review:", dataset_info["visual_review_status"])
print("  Số lượng đo thực tế:", json.dumps(sample_audit, indent=2, ensure_ascii=False))'''),

        ('code', '''# === ĐÓNG GÓI STREAMING ZIP64 (KHÔNG COPY TRUNG GIAN, KHÔNG NÉN LẠI JPEG) ===
import time

t0 = time.perf_counter()
pkg = package_locked_dataset_zip(
    dataset_root=dataset_info["root"],
    zip_path=OUT_ZIP,
    manifest_path=OUT_MANIFEST,
    reserve_bytes=RESERVE_BYTES,
)
elapsed = time.perf_counter() - t0

print("=" * 68)
print("ĐÓNG GÓI HOÀN TẤT (PASS)")
print(f"File ZIP       : {OUT_ZIP}")
print(f"Dung lượng ZIP : {pkg['zip_size_gb']:.3f} GB ({pkg['zip_size_bytes']:,} bytes)")
print(f"SHA-256 ZIP    : {pkg['zip_sha256']}")
print(f"Dataset hash   : {pkg['dataset_hash']}")
print(f"Tổng số file   : {pkg['total_files']:,}")
print(f"Ảnh theo split : {pkg['image_counts']}")
print(f"Nhãn theo split: {pkg['label_counts']}")
print(f"Manifest JSON  : {OUT_MANIFEST}")
print(f"Thời gian      : {elapsed:.1f}s")
print("=" * 68)
print(
    "BƯỚC TIẾP THEO:\\n"
    "1. Bấm 'Save Version' -> chọn 'Save & Run All (Commit)' (Accelerator = None).\\n"
    "2. Sau khi Commit xong, lấy slug từ URL Kaggle của notebook này: https://www.kaggle.com/code/<username>/<slug>\\n"
    "3. Điền '<username>/<slug>' vào biến KAGGLE_PACKAGE_NOTEBOOK trong Notebook 02_COCO_Baseline_Colab.ipynb trên Colab."
)'''),
    ]
    write_notebook(content, 'cw-pkg', ROOT / 'notebooks/01A_Package_Dataset_For_Colab.ipynb')


def generate_notebook_b(code_id, literal):
    content = [
        ('markdown', '''# 02 — YOLOv8n / YOLOv8m / YOLOv8x COCO Pretrained Baseline (Google Colab GPU)

**Phạm vi:** Tải tệp ZIP Dataset CHIRLA + WiseNET V2 từ Output của Notebook `01A_Package_Dataset_For_Colab` (hoặc từ Google Drive), giải nén an toàn, xác minh SHA-256 và đánh giá baseline ba mô hình **COCO pretrained chính thức** (`yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt`) cho lớp `0: person`.
- **KHÔNG** train, **KHÔNG** fine-tune, **KHÔNG** quantization, **KHÔNG** chỉnh sửa dữ liệu gốc.
- Tương thích Google Colab GPU **T4** (cũng chạy tốt trên L4/A100).

### Hướng dẫn nhanh
1. Chọn **Runtime → Change runtime type → T4 GPU**.
2. Điền slug thực của Notebook 01A vào `KAGGLE_PACKAGE_NOTEBOOK` (hoặc điền `DRIVE_ZIP_PATH` nếu bạn đã đặt ZIP trong Google Drive).
3. Nếu tải từ Kaggle: mở **Secrets (chìa khóa)** bên trái Colab → thêm `KAGGLE_API_TOKEN` (hoặc cặp `KAGGLE_USERNAME` + `KAGGLE_KEY`) và bật quyền truy cập cho notebook.
4. Bấm **Run All** một lần duy nhất. Kết quả lưu tại `/content/baseline_yolov8/` (và tự đồng bộ sang Google Drive nếu đặt `SAVE_TO_DRIVE_DIR`).'''),

        ('code', '''from pathlib import Path

# === CẤU HÌNH NGUỒN ZIP (CHỌN PHƯƠNG ÁN A HOẶC B) ===
# Phương án A (Ưu tiên): Tải trực tiếp Output ZIP từ Notebook 01A trên Kaggle
KAGGLE_PACKAGE_NOTEBOOK = "quyennv1912/<slug-notebook-package>"  # Thay bằng slug thực sau khi Commit Notebook 01A
KAGGLE_PACKAGE_VERSION = None  # Tùy chọn: số nguyên version (ví dụ 1) để ghim bản cụ thể

# Phương án B: Dùng tệp ZIP đã có sẵn trong Google Drive (để None nếu dùng Phương án A)
DRIVE_ZIP_PATH = None          # Ví dụ: "/content/drive/MyDrive/CHIRLA_WiseNET_V2_Colab.zip"
DRIVE_MANIFEST_PATH = None     # Tùy chọn: "/content/drive/MyDrive/package_manifest.json"

# Tùy chọn lưu kết quả bền vững sang Google Drive sau mỗi model (để None nếu chỉ lưu /content)
SAVE_TO_DRIVE_DIR = None       # Ví dụ: "/content/drive/MyDrive/chirla_wisenet_baseline_v2"
EXPECTED_DATASET_HASH = None   # Tùy chọn: khóa cứng hash V2 để kiểm tra khớp

# === CẤU HÌNH ĐÁNH GIÁ ĐỒNG NHẤT (CỐ ĐỊNH TRƯỚC KHI CHẠY TEST) ===
MODELS = [
    "yolov8n.pt",
    "yolov8m.pt",
    "yolov8x.pt",
]

IMGSZ = 640
DEVICE = 0
SEED = 42
USE_FP16 = False
VAL_CONF = 0.001
VAL_IOU = 0.7
PERSON_CLASS_ID = 0
USE_TTA = False

# Ngưỡng hiển thị trực quan (KHÁC VAL_CONF=0.001 dùng để tính AP)
VIS_CONF = 0.25
SPEED_BENCHMARK_IMAGES = 200
SPEED_WARMUP = 20

# Thư mục làm việc trên Google Colab
DOWNLOAD_DIR = Path("/content/kaggle_package")
EXTRACT_DIR = Path("/content/datasets/chirla_wisenet_v2")
OUT_DIR = Path("/content/baseline_yolov8")
WEIGHTS_CACHE = Path("/content/.yolo_weights")
RESERVE_BYTES = 1_000_000_000

for sub in ("results", "logs", "figures", "predictions", "subsets"):
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
WEIGHTS_CACHE.mkdir(parents=True, exist_ok=True)
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
print("Output dir:", OUT_DIR)'''),

        ('code', f'''import base64
import hashlib
import io
import sys
import zipfile

CODE_ID = {code_id!r}
BUNDLE = (
{literal}
)
payload = base64.b64decode(BUNDLE, validate=True)
if hashlib.sha256(payload).hexdigest() != CODE_ID:
    raise RuntimeError("Embedded baseline helper bundle integrity failure")
pkg_root = Path("/content/.cw-baseline-pkg") / CODE_ID
pkg_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(pkg_root)
src_dir = str(pkg_root / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from chirla_wisenet.baseline import (
    SUBSETS,
    build_subset_manifests,
    compute_f1,
    compute_macro_50_50,
    determine_overall_status,
    discover_locked_dataset,
    eval_cache_key,
    format_report_markdown,
    load_cached_result,
    safe_extract_dataset_zip,
    select_speed_benchmark_images,
    validate_dataset_samples,
    write_colab_data_yaml,
)
from chirla_wisenet.core import Stop, digest, save

print("Helper bundle verified. CODE_ID:", CODE_ID[:16])'''),

        ('code', '''# === TẢI ZIP TỪ KAGGLE NOTEBOOK 01A HOẶC DÙNG ZIP TRONG GOOGLE DRIVE ===
import os
import shutil
import subprocess

def maybe_mount_drive():
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.is_dir():
        from google.colab import drive
        drive.mount("/content/drive")

if SAVE_TO_DRIVE_DIR or DRIVE_ZIP_PATH:
    maybe_mount_drive()
    if SAVE_TO_DRIVE_DIR:
        Path(SAVE_TO_DRIVE_DIR).mkdir(parents=True, exist_ok=True)
        # Khôi phục cache kết quả trước đó từ Drive nếu có (hỗ trợ resume khi Colab ngắt phiên)
        prior_results = Path(SAVE_TO_DRIVE_DIR) / "results"
        if prior_results.is_dir():
            for f in prior_results.glob("*.json"):
                dst = OUT_DIR / "results" / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)

# Kiểm tra xem Dataset V2 đã được giải nén sẵn ở EXTRACT_DIR chưa để tránh tải/giải nén lặp
dataset_already_extracted = False
if EXTRACT_DIR.is_dir():
    try:
        _existing = discover_locked_dataset(EXTRACT_DIR, expected_hash=EXPECTED_DATASET_HASH)
        dataset_already_extracted = True
        print("Đã có Dataset V2 giải nén sẵn tại:", _existing["root"], "(bỏ qua bước tải/giải nén).")
    except Stop:
        dataset_already_extracted = False

ZIP_PATH = None
PACKAGE_MANIFEST_PATH = None

if not dataset_already_extracted:
    if DRIVE_ZIP_PATH:
        ZIP_PATH = Path(DRIVE_ZIP_PATH)
        if not ZIP_PATH.is_file():
            raise RuntimeError(f"BLOCKED: Không tìm thấy file ZIP trên Google Drive: {ZIP_PATH}")
        if DRIVE_MANIFEST_PATH and Path(DRIVE_MANIFEST_PATH).is_file():
            PACKAGE_MANIFEST_PATH = Path(DRIVE_MANIFEST_PATH)
        elif (ZIP_PATH.parent / "package_manifest.json").is_file():
            PACKAGE_MANIFEST_PATH = ZIP_PATH.parent / "package_manifest.json"
        print("Sử dụng ZIP từ Google Drive:", ZIP_PATH)
    else:
        existing_zips = sorted(DOWNLOAD_DIR.rglob("CHIRLA_WiseNET_V2_Colab.zip"))
        if existing_zips:
            ZIP_PATH = existing_zips[0]
            cand_m = ZIP_PATH.parent / "package_manifest.json"
            PACKAGE_MANIFEST_PATH = cand_m if cand_m.is_file() else None
            print("Đã có sẵn ZIP trong /content/kaggle_package:", ZIP_PATH)
        else:
            if "<slug" in KAGGLE_PACKAGE_NOTEBOOK or not KAGGLE_PACKAGE_NOTEBOOK.strip():
                raise RuntimeError(
                    "BLOCKED: Hãy điền slug thực của Notebook 01A sau khi Commit trên Kaggle vào biến "
                    "KAGGLE_PACKAGE_NOTEBOOK (ví dụ 'quyennv1912/01a-package-dataset-for-colab'), "
                    "hoặc chỉ định DRIVE_ZIP_PATH."
                )
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "kagglehub"], check=True)
            import kagglehub
            from google.colab import userdata

            def get_secret_safe(name):
                try:
                    return userdata.get(name)
                except Exception:
                    return None

            token = get_secret_safe("KAGGLE_API_TOKEN")
            k_user = get_secret_safe("KAGGLE_USERNAME")
            k_key = get_secret_safe("KAGGLE_KEY")
            if token:
                os.environ["KAGGLE_API_TOKEN"] = token
            elif k_user and k_key:
                os.environ["KAGGLE_USERNAME"] = k_user
                os.environ["KAGGLE_KEY"] = k_key
            else:
                raise RuntimeError(
                    "BLOCKED: Thiếu xác thực Kaggle trong Colab Secrets. "
                    "Hãy thêm KAGGLE_API_TOKEN (hoặc cặp KAGGLE_USERNAME + KAGGLE_KEY) vào mục Secrets của Colab."
                )

            handle = KAGGLE_PACKAGE_NOTEBOOK.strip().rstrip("/")
            if KAGGLE_PACKAGE_VERSION is not None:
                handle = f"{handle}/versions/{int(KAGGLE_PACKAGE_VERSION)}"
            print("Đang tải Output ZIP từ Kaggle:", handle)
            dl_root = Path(kagglehub.notebook_output_download(handle, output_dir=str(DOWNLOAD_DIR)))
            found_zips = sorted(dl_root.rglob("CHIRLA_WiseNET_V2_Colab.zip")) or sorted(dl_root.rglob("*.zip"))
            if not found_zips:
                raise RuntimeError(f"BLOCKED: Không tìm thấy file ZIP trong Output tải về tại {dl_root}")
            ZIP_PATH = found_zips[0]
            found_m = sorted(dl_root.rglob("package_manifest.json"))
            PACKAGE_MANIFEST_PATH = found_m[0] if found_m else None
            print("Đã tải ZIP:", ZIP_PATH)'''),

        ('code', '''# === GIẢI NÉN AN TOÀN, XÁC MINH SHA-256 & TẠO /content/baseline_yolov8/data_colab.yaml ===
import json

if dataset_already_extracted:
    dataset_info = discover_locked_dataset(EXTRACT_DIR, expected_hash=EXPECTED_DATASET_HASH)
    dataset_info["verified_counts"] = validate_dataset_samples(dataset_info["root"], sample_check_limit=24)
else:
    dataset_info = safe_extract_dataset_zip(
        zip_path=ZIP_PATH,
        extract_dir=EXTRACT_DIR,
        package_manifest_path=PACKAGE_MANIFEST_PATH,
        expected_dataset_hash=EXPECTED_DATASET_HASH,
        reserve_bytes=RESERVE_BYTES,
    )

data_colab_yaml = write_colab_data_yaml(dataset_info["root"], OUT_DIR / "data_colab.yaml")
dataset_info["data_colab_yaml"] = data_colab_yaml
save(OUT_DIR / "dataset_info.json", dataset_info)

print("Dataset root    :", dataset_info["root"])
print("Dataset hash    :", dataset_info["dataset_hash"])
print("Visual review   :", dataset_info["visual_review_status"])
print("data_colab.yaml :", data_colab_yaml)
print("Verified counts :", json.dumps(dataset_info["verified_counts"], indent=2, ensure_ascii=False))'''),

        ('code', '''# === CÀI ĐẶT ULTRALYTICS & KIỂM TRA GPU COLAB (T4 / L4 / A100) ===
import gc
import importlib.util
import platform
import random
import time

if importlib.util.find_spec("ultralytics") is None:
    print("Đang cài đặt ultralytics...")
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics"], check=True)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

cuda_ok = torch.cuda.is_available()
if not cuda_ok:
    raise RuntimeError(
        "BLOCKED: Không phát hiện GPU CUDA trên Colab. "
        "Hãy vào Runtime -> Change runtime type -> chọn T4 GPU rồi chạy lại."
    )

gpu_count = torch.cuda.device_count()
gpu_name = torch.cuda.get_device_name(DEVICE)
total_vram_gb = round(torch.cuda.get_device_properties(DEVICE).total_memory / (1024 ** 3), 2)
free_mem_b, _ = torch.cuda.mem_get_info(DEVICE)
free_vram_gb = round(free_mem_b / (1024 ** 3), 2)

env_info = dict(
    runtime="Google Colab",
    python=platform.python_version(),
    platform=platform.platform(),
    torch=torch.__version__,
    cuda_available=cuda_ok,
    cuda_version=torch.version.cuda,
    gpu_count=gpu_count,
    active_device=DEVICE,
    gpu_name=gpu_name,
    gpu_vram_gb=total_vram_gb,
    gpu_free_vram_gb=free_vram_gb,
    ultralytics=ultralytics.__version__,
    cv2=cv2.__version__,
    numpy=np.__version__,
    matplotlib=matplotlib.__version__,
    code_id=CODE_ID,
)
save(OUT_DIR / "environment.json", env_info)
print(json.dumps(env_info, indent=2, ensure_ascii=False))'''),

        ('code', '''# === TẠO 6 TẬP ĐÁNH GIÁ THEO NGUỒN & TẬP 200 ẢNH BENCHMARK TỐC ĐỘ ===
subset_specs = build_subset_manifests(dataset_info["root"], OUT_DIR)
speed_images, speed_txt_path, speed_txt_sha = select_speed_benchmark_images(
    dataset_info["root"], OUT_DIR, target_count=SPEED_BENCHMARK_IMAGES, seed=SEED
)

for key, spec in subset_specs.items():
    print(f"  - {key:15s}: {spec['images']:5d} ảnh | {spec['gt_boxes']:6d} GT boxes")
print(f"Tập benchmark tốc độ cố định: {len(speed_images)} ảnh ({speed_txt_path})")'''),

        ('code', '''# === TẢI TRỌNG SỐ COCO CHÍNH THỨC, THỐNG KÊ MODEL & SANITY CHECK CLASS 0 (PERSON) ===
eval_cfg = dict(
    imgsz=IMGSZ,
    device=DEVICE,
    seed=SEED,
    val_conf=VAL_CONF,
    val_iou=VAL_IOU,
    person_class_id=PERSON_CLASS_ID,
    classes=[PERSON_CLASS_ID],
    single_cls=False,
    use_tta=USE_TTA,
    use_fp16=USE_FP16,
)
env_versions = dict(
    torch=env_info["torch"],
    ultralytics=env_info["ultralytics"],
    cuda=env_info["cuda_version"],
)

model_specs = []
model_paths = {}
model_hashes = {}
sanity_summary = {}

sanity_imgs = (
    Path(subset_specs["test_chirla"]["txt"]).read_text(encoding="utf-8").splitlines()[:4]
    + Path(subset_specs["test_wisenet"]["txt"]).read_text(encoding="utf-8").splitlines()[:4]
)

for m_name in MODELS:
    cached_pt = WEIGHTS_CACHE / m_name
    if not cached_pt.is_file():
        tmp_model = YOLO(m_name)
        src_pt = Path(tmp_model.ckpt_path) if getattr(tmp_model, "ckpt_path", None) else Path(m_name)
        if src_pt.is_file() and src_pt.resolve() != cached_pt.resolve():
            shutil.copy2(src_pt, cached_pt)
        del tmp_model
        gc.collect()
    model_paths[m_name] = str(cached_pt)
    model_hashes[m_name] = digest(cached_pt)

    model = YOLO(str(cached_pt))
    names_map = model.names
    assert (names_map.get(0) == "person" if isinstance(names_map, dict) else names_map[0] == "person"), (
        f"Class 0 của {m_name} không phải person: {names_map}"
    )

    params = sum(p.numel() for p in model.model.parameters())
    weights_mb = round(cached_pt.stat().st_size / (1024 ** 2), 2)
    try:
        info_tuple = model.info(detailed=False, verbose=False)
        gflops = round(float(info_tuple[3]), 2) if isinstance(info_tuple, (tuple, list)) and len(info_tuple) >= 4 else None
    except Exception:
        gflops = None

    raw_preds = model.predict(
        sanity_imgs, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU,
        device=DEVICE, half=USE_FP16, verbose=False
    )
    filt_preds = model.predict(
        sanity_imgs, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
        device=DEVICE, half=USE_FP16, verbose=False
    )
    raw_non_person = sum(int((r.boxes.cls != PERSON_CLASS_ID).sum().item()) for r in raw_preds if r.boxes is not None)
    filt_non_person = sum(int((r.boxes.cls != PERSON_CLASS_ID).sum().item()) for r in filt_preds if r.boxes is not None)
    filt_person = sum(int((r.boxes.cls == PERSON_CLASS_ID).sum().item()) for r in filt_preds if r.boxes is not None)
    assert filt_non_person == 0, f"Lỗi lọc class 0 trên {m_name}: còn {filt_non_person} dự đoán khác person!"

    sanity_summary[m_name] = dict(
        sample_images=len(sanity_imgs),
        raw_non_person_boxes=raw_non_person,
        filtered_non_person_boxes=filt_non_person,
        filtered_person_boxes=filt_person,
        class_0_name="person",
    )
    model_specs.append(dict(
        model=m_name, checkpoint=str(cached_pt), sha256=model_hashes[m_name],
        parameters=params, weights_mb=weights_mb, gflops=gflops,
        imgsz=IMGSZ, precision="FP32", gpu=gpu_name,
    ))
    del model
    gc.collect()
    torch.cuda.empty_cache()

pd.DataFrame(model_specs).to_csv(OUT_DIR / "model_specs.csv", index=False)
display(pd.DataFrame(model_specs)[["model", "parameters", "weights_mb", "gflops", "imgsz", "precision", "gpu"]])
print("Sanity check class 0:", json.dumps(sanity_summary, indent=2, ensure_ascii=False))'''),

        ('code', '''# === ĐÁNH GIÁ TUẦN TỰ YOLOv8n -> YOLOv8m -> YOLOv8x (CHECKPOINT + OOM RETRY + DRIVE SYNC) ===
def default_val_batch(model_name, vram_gb):
    if vram_gb >= 22:
        return {"yolov8n.pt": 32, "yolov8m.pt": 32, "yolov8x.pt": 16}.get(model_name, 16)
    if vram_gb >= 14:
        return {"yolov8n.pt": 32, "yolov8m.pt": 16, "yolov8x.pt": 8}.get(model_name, 8)
    return {"yolov8n.pt": 16, "yolov8m.pt": 8, "yolov8x.pt": 4}.get(model_name, 4)

def safe_float(val):
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=float).ravel()
        return None if arr.size == 0 or not np.isfinite(arr[0]) else float(arr[0])
    except Exception:
        return None

def sync_results_to_drive():
    if not SAVE_TO_DRIVE_DIR:
        return
    dst_root = Path(SAVE_TO_DRIVE_DIR)
    shutil.copytree(OUT_DIR / "results", dst_root / "results", dirs_exist_ok=True)
    for fname in ("environment.json", "dataset_info.json", "model_specs.csv",
                  "baseline_results.csv", "baseline_results.json", "speed_benchmark.csv",
                  "BASELINE_REPORT.md", "manifest.json"):
        src_f = OUT_DIR / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst_root / fname)
    for dname in ("figures", "predictions"):
        src_d = OUT_DIR / dname
        if src_d.is_dir() and any(src_d.iterdir()):
            shutil.copytree(src_d, dst_root / dname, dirs_exist_ok=True)

eval_rows = []
completed_pairs = set()

for m_name in MODELS:
    print(f"\\n========== ĐÁNH GIÁ {m_name} ==========")
    model = YOLO(model_paths[m_name])
    for sp, src in SUBSETS:
        sub_key = f"{sp}_{src}"
        spec = subset_specs[sub_key]
        res_file = OUT_DIR / "results" / f"{m_name.replace('.pt', '')}__{sub_key}.json"
        ckey = eval_cache_key(
            dataset_info["dataset_hash"], m_name, model_hashes[m_name],
            sub_key, spec["txt_sha256"], eval_cfg, env_versions
        )
        cached = load_cached_result(res_file, ckey)
        if cached is not None:
            print(f"  [CACHE HIT] {m_name} | {sub_key}: mAP50-95={cached.get('map50_95')}")
            eval_rows.append(cached)
            completed_pairs.add((m_name, sub_key))
            continue

        batch = default_val_batch(m_name, total_vram_gb)
        t0 = time.perf_counter()
        while True:
            try:
                torch.cuda.reset_peak_memory_stats(DEVICE)
                metrics = model.val(
                    data=spec["yaml"], split="val", imgsz=IMGSZ, batch=batch,
                    conf=VAL_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID], single_cls=False,
                    half=USE_FP16, augment=USE_TTA, device=DEVICE, workers=2,
                    plots=False, save_json=False, verbose=False,
                    project=str(OUT_DIR / "logs"),
                    name=f"{m_name.replace('.pt', '')}_{sub_key}", exist_ok=True,
                )
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and batch > 1:
                    torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    print(f"  [OOM RETRY] Giảm batch xuống {batch} (giữ nguyên imgsz={IMGSZ}, FP32)...")
                else:
                    raise

        elapsed_s = round(time.perf_counter() - t0, 2)
        val_peak_vram_mb = round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2), 2)
        box = getattr(metrics, "box", None)
        speed = getattr(metrics, "speed", {}) or {}
        prec = safe_float(getattr(box, "mp", None) if box is not None else None)
        rec = safe_float(getattr(box, "mr", None) if box is not None else None)
        map50 = safe_float(getattr(box, "map50", None) if box is not None else None)
        map50_95 = safe_float(getattr(box, "map", None) if box is not None else None)
        f1_attr = safe_float(getattr(box, "f1", None) if box is not None else None)
        f1_val = f1_attr if f1_attr is not None else compute_f1(prec, rec)
        pre_ms, inf_ms, post_ms = (safe_float(speed.get(k)) for k in ("preprocess", "inference", "postprocess"))
        tot_ms = (pre_ms + inf_ms + post_ms) if all(x is not None for x in (pre_ms, inf_ms, post_ms)) else None

        row = dict(
            status="PASS", cache_key=ckey, model=m_name, split=sp, source=src, subset_key=sub_key,
            batch_used=batch, images=spec["images"], gt_boxes=spec["gt_boxes"],
            precision=prec, recall=rec, f1=f1_val, map50=map50, map50_95=map50_95,
            preprocess_ms=pre_ms, inference_ms=inf_ms, postprocess_ms=post_ms,
            total_ms_per_img=tot_ms, val_peak_vram_mb=val_peak_vram_mb, wall_seconds=elapsed_s,
        )
        save(res_file, row)
        eval_rows.append(row)
        completed_pairs.add((m_name, sub_key))
        print(
            f"  [DONE] {m_name} | {sub_key:13s} | batch={batch:2d} | "
            f"P={prec:.4f} R={rec:.4f} mAP50={map50:.4f} mAP50-95={map50_95:.4f} | {elapsed_s:.1f}s"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    sync_results_to_drive()'''),

        ('code', '''# === BENCHMARK TỐC ĐỘ INFERENCE CÔNG BẰNG (BATCH=1, FP32, IMGSZ=640) ===
print(f"Đang nạp {len(speed_images)} ảnh benchmark vào RAM...")
bench_imgs_bgr = [cv2.imread(p) for p in speed_images]
assert all(im is not None for im in bench_imgs_bgr), "Có ảnh benchmark không đọc được!"

speed_rows = []
speed_completed = set()
speed_cfg = dict(
    imgsz=IMGSZ, batch=1, precision="FP32", half=False,
    warmup=SPEED_WARMUP, n_images=len(bench_imgs_bgr),
    vis_conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
    device=DEVICE, gpu=gpu_name,
)

for m_name in MODELS:
    sp_file = OUT_DIR / "results" / f"{m_name.replace('.pt', '')}__speed_benchmark.json"
    sp_key = eval_cache_key(
        dataset_info["dataset_hash"], m_name, model_hashes[m_name],
        "speed_benchmark", speed_txt_sha, speed_cfg, env_versions
    )
    cached_sp = load_cached_result(sp_file, sp_key)
    if cached_sp is not None:
        print(f"[CACHE HIT] Speed {m_name}: E2E={cached_sp['e2e_mean_ms']:.2f} ms ({cached_sp['e2e_fps']:.2f} FPS)")
        speed_rows.append(cached_sp)
        speed_completed.add(m_name)
        continue

    model = YOLO(model_paths[m_name])
    dev_obj = torch.device(f"cuda:{DEVICE}")
    model.model.to(dev_obj).float().eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    dummy = torch.zeros((1, 3, IMGSZ, IMGSZ), dtype=torch.float32, device=dev_obj)
    with torch.no_grad():
        for _ in range(SPEED_WARMUP):
            _ = model.model(dummy)
        torch.cuda.synchronize(DEVICE)
        fwd_ms = []
        for _ in range(len(bench_imgs_bgr)):
            torch.cuda.synchronize(DEVICE)
            t0 = time.perf_counter()
            _ = model.model(dummy)
            torch.cuda.synchronize(DEVICE)
            fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    for im in bench_imgs_bgr[:min(SPEED_WARMUP, len(bench_imgs_bgr))]:
        _ = model.predict(
            im, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
            half=False, device=DEVICE, verbose=False
        )
    torch.cuda.synchronize(DEVICE)

    e2e_ms = []
    for im in bench_imgs_bgr:
        torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        _ = model.predict(
            im, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
            half=False, device=DEVICE, verbose=False
        )
        torch.cuda.synchronize(DEVICE)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2), 2)
    fwd_arr, e2e_arr = np.array(fwd_ms, dtype=float), np.array(e2e_ms, dtype=float)
    sp_row = dict(
        status="PASS", cache_key=sp_key, model=m_name, gpu=gpu_name,
        imgsz=IMGSZ, batch=1, precision="FP32", n_images=len(bench_imgs_bgr),
        forward_mean_ms=round(float(np.mean(fwd_arr)), 3),
        forward_median_ms=round(float(np.median(fwd_arr)), 3),
        forward_p95_ms=round(float(np.percentile(fwd_arr, 95)), 3),
        forward_fps=round(1000.0 / float(np.mean(fwd_arr)), 2),
        e2e_mean_ms=round(float(np.mean(e2e_arr)), 3),
        e2e_median_ms=round(float(np.median(e2e_arr)), 3),
        e2e_p90_ms=round(float(np.percentile(e2e_arr, 90)), 3),
        e2e_p95_ms=round(float(np.percentile(e2e_arr, 95)), 3),
        e2e_fps=round(1000.0 / float(np.mean(e2e_arr)), 2),
        peak_vram_mb=peak_vram_mb,
    )
    save(sp_file, sp_row)
    speed_rows.append(sp_row)
    speed_completed.add(m_name)
    print(
        f"[SPEED] {m_name:10s} | Forward={sp_row['forward_mean_ms']:6.2f}ms ({sp_row['forward_fps']:6.1f} FPS) | "
        f"E2E={sp_row['e2e_mean_ms']:6.2f}ms (P95={sp_row['e2e_p95_ms']:6.2f}, {sp_row['e2e_fps']:5.1f} FPS) | "
        f"Peak VRAM={peak_vram_mb} MB"
    )
    del model, dummy
    gc.collect()
    torch.cuda.empty_cache()

pd.DataFrame(speed_rows).to_csv(OUT_DIR / "speed_benchmark.csv", index=False)
sync_results_to_drive()'''),

        ('code', '''# === TỔNG HỢP BẢNG SO SÁNH & SINH 7 BIỂU ĐỒ KẾT QUẢ ===
macro_rows = compute_macro_50_50(eval_rows)
pd.DataFrame(eval_rows + macro_rows).to_csv(OUT_DIR / "baseline_results.csv", index=False)
save(OUT_DIR / "baseline_results.json", dict(eval_rows=eval_rows, macro_50_50_supplemental=macro_rows))

by_key = {(r["model"], r["split"], r["source"]): r for r in eval_rows}
speed_by_model = {r["model"]: r for r in speed_rows}
spec_by_model = {r["model"]: r for r in model_specs}

test_summary, source_summary = [], []
for m in MODELS:
    rt, rc, rw = by_key.get((m, "test", "combined"), {}), by_key.get((m, "test", "chirla"), {}), by_key.get((m, "test", "wisenet"), {})
    sp, ms = speed_by_model.get(m, {}), spec_by_model.get(m, {})
    lbl = m.replace(".pt", "").upper()
    test_summary.append(dict(
        Model=lbl, mAP50=rt.get("map50"), **{"mAP50-95": rt.get("map50_95")},
        Precision=rt.get("precision"), Recall=rt.get("recall"),
        **{"Latency (ms)": sp.get("e2e_mean_ms"), "FPS": sp.get("e2e_fps"), "Peak VRAM (MB)": sp.get("peak_vram_mb")},
    ))
    source_summary.append(dict(
        Model=lbl, **{"CHIRLA mAP50-95": rc.get("map50_95"), "WiseNET mAP50-95": rw.get("map50_95"), "Combined mAP50-95": rt.get("map50_95")},
    ))

print("\\n=== BẢNG TỔNG HỢP TEST (COMBINED) ===")
display(pd.DataFrame(test_summary))
print("\\n=== BẢNG ĐÁNH GIÁ RIÊNG NGUỒN (TEST) ===")
display(pd.DataFrame(source_summary))

labels = [m.replace(".pt", "").upper() for m in MODELS]
x = np.arange(len(labels))
fig_dir = OUT_DIR / "figures"

val_m = [by_key.get((m, "val", "combined"), {}).get("map50_95") or 0 for m in MODELS]
tst_m = [by_key.get((m, "test", "combined"), {}).get("map50_95") or 0 for m in MODELS]
plt.figure(figsize=(7, 4.5))
plt.bar(x - 0.18, val_m, 0.35, label="Val Combined", color="#0D9488")
plt.bar(x + 0.18, tst_m, 0.35, label="Test Combined", color="#2563EB")
plt.xticks(x, labels); plt.ylabel("mAP@0.50:0.95"); plt.title("1. mAP50-95 theo Model")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "01_map50_95_by_model.png", dpi=150); plt.close()

val_50 = [by_key.get((m, "val", "combined"), {}).get("map50") or 0 for m in MODELS]
tst_50 = [by_key.get((m, "test", "combined"), {}).get("map50") or 0 for m in MODELS]
plt.figure(figsize=(7, 4.5))
plt.bar(x - 0.18, val_50, 0.35, label="Val Combined", color="#0D9488")
plt.bar(x + 0.18, tst_50, 0.35, label="Test Combined", color="#1D4ED8")
plt.xticks(x, labels); plt.ylabel("mAP@0.50"); plt.title("2. mAP50 theo Model")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "02_map50_by_model.png", dpi=150); plt.close()

p_vals = [by_key.get((m, "test", "combined"), {}).get("precision") or 0 for m in MODELS]
r_vals = [by_key.get((m, "test", "combined"), {}).get("recall") or 0 for m in MODELS]
plt.figure(figsize=(7, 4.5))
plt.bar(x - 0.18, p_vals, 0.35, label="Precision", color="#2563EB")
plt.bar(x + 0.18, r_vals, 0.35, label="Recall", color="#F59E0B")
plt.xticks(x, labels); plt.ylabel("Score"); plt.title("3. Precision & Recall (Test Combined)")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "03_precision_recall.png", dpi=150); plt.close()

c_vals = [by_key.get((m, "test", "chirla"), {}).get("map50_95") or 0 for m in MODELS]
w_vals = [by_key.get((m, "test", "wisenet"), {}).get("map50_95") or 0 for m in MODELS]
plt.figure(figsize=(7.5, 4.5))
plt.bar(x - 0.25, c_vals, 0.24, label="CHIRLA Test", color="#2563EB")
plt.bar(x, w_vals, 0.24, label="WiseNET Test", color="#D97706")
plt.bar(x + 0.25, tst_m, 0.24, label="Combined Test", color="#10B981")
plt.xticks(x, labels); plt.ylabel("mAP@0.50:0.95"); plt.title("4. CHIRLA vs WiseNET vs Combined (Test)")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "04_chirla_vs_wisenet_map.png", dpi=150); plt.close()

fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
e2e_lat = [speed_by_model.get(m, {}).get("e2e_mean_ms") or 0 for m in MODELS]
e2e_fps = [speed_by_model.get(m, {}).get("e2e_fps") or 0 for m in MODELS]
ax1.bar(x - 0.18, e2e_lat, 0.35, color="#DC2626"); ax1.set_ylabel("E2E Latency (ms)", color="#DC2626")
ax1.set_xticks(x); ax1.set_xticklabels(labels)
ax2 = ax1.twinx()
ax2.bar(x + 0.18, e2e_fps, 0.35, color="#2563EB"); ax2.set_ylabel("E2E FPS", color="#2563EB")
plt.title(f"5. E2E Latency & FPS (Batch=1, FP32, {gpu_name})")
fig.tight_layout(); plt.savefig(fig_dir / "05_latency_and_fps.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4.5))
plt.scatter(e2e_lat, tst_m, s=140, color="#2563EB", zorder=3)
for lx, ly, lb in zip(e2e_lat, tst_m, labels):
    plt.annotate(lb, (lx, ly), textcoords="offset points", xytext=(8, 6), fontweight="bold")
plt.xlabel("E2E Latency (ms/ảnh)"); plt.ylabel("Test Combined mAP@0.50:0.95")
plt.title("6. Accuracy vs Speed Trade-off"); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(fig_dir / "06_accuracy_vs_latency_scatter.png", dpi=150); plt.close()

vrams = [speed_by_model.get(m, {}).get("peak_vram_mb") or 0 for m in MODELS]
plt.figure(figsize=(7, 4.5))
plt.bar(x, vrams, 0.45, color="#7C3AED")
for xi, vv in zip(x, vrams):
    plt.text(xi, vv + max(vrams)*0.02, f"{vv:.1f} MB", ha="center", fontweight="bold")
plt.xticks(x, labels); plt.ylabel("Peak VRAM (MB)"); plt.title(f"7. Peak GPU VRAM ({gpu_name})")
plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(fig_dir / "07_peak_vram.png", dpi=150); plt.close()
print("Đã xuất 7 biểu đồ vào:", fig_dir)'''),

        ('code', '''# === TRỰC QUAN HÓA DỰ ĐOÁN THỰC TẾ: GT vs YOLOv8n vs YOLOv8m vs YOLOv8x (VIS_CONF=0.25) ===
def load_gt_xyxy(img_path, w, h):
    p = Path(img_path)
    parts = list(p.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            break
    lb_p = Path(*parts).with_suffix(".txt")
    boxes = []
    if lb_p.is_file():
        for ln in lb_p.read_text(encoding="utf-8").splitlines():
            sp = ln.split()
            if len(sp) == 5 and sp[0] == "0":
                xc, yc, bw, bh = map(float, sp[1:])
                boxes.append((int((xc - bw/2)*w), int((yc - bh/2)*h), int((xc + bw/2)*w), int((yc + bh/2)*h)))
    return boxes

def draw_panel(img_bgr, boxes, color, title):
    canvas = img_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if len(b) >= 5:
            cv2.putText(canvas, f"{b[4]:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    scale = 480 / canvas.shape[1]
    resized = cv2.resize(canvas, (480, max(1, int(canvas.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    header = np.zeros((32, 480, 3), dtype=np.uint8)
    cv2.putText(header, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.vstack([header, resized])

root_p = Path(dataset_info["root"])
test_meta = [json.loads(ln) for ln in (root_p / "metadata/samples.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(ln)["split"] == "test"]

selected_vis = []
for src in ("chirla", "wisenet"):
    pool = [r for r in test_meta if r["source"] == src]
    if not pool:
        continue
    small_c = sorted([r for r in pool if r.get("min_area", 1.0) < 0.01], key=lambda x: x["min_area"])
    crowd_c = sorted(pool, key=lambda x: (-x["bbox_count"], x["image"]))
    clip_c = sorted([r for r in pool if r.get("clipped")], key=lambda x: x["image"])
    gen_c = sorted(pool, key=lambda x: x["image"])
    for tag, clist in [("small_person", small_c), ("crowded", crowd_c), ("clipped_or_edge", clip_c), ("general", gen_c)]:
        for c in clist:
            if c["image"] not in {x[1]["image"] for x in selected_vis}:
                selected_vis.append((f"{src}_{tag}", c))
                break

vis_preds = {m: {} for m in MODELS}
for m_name in MODELS:
    model = YOLO(model_paths[m_name])
    for _, rec in selected_vis:
        res = model.predict(
            str(root_p / rec["image"]), imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU,
            classes=[PERSON_CLASS_ID], half=USE_FP16, device=DEVICE, verbose=False
        )[0]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            boxes = [(a, b, c, d, float(cf)) for (a, b, c, d), cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
        vis_preds[m_name][rec["image"]] = boxes
    del model
    gc.collect()
    torch.cuda.empty_cache()

for idx, (tag, rec) in enumerate(selected_vis):
    im_path = root_p / rec["image"]
    img = cv2.imread(str(im_path))
    h, w = img.shape[:2]
    gt = load_gt_xyxy(im_path, w, h)
    panels = [draw_panel(img, gt, (0, 220, 0), f"GT ({len(gt)} person) | {tag}")]
    for m_name, col in zip(MODELS, [(255, 160, 0), (0, 180, 255), (0, 80, 255)]):
        pb = vis_preds[m_name][rec["image"]]
        panels.append(draw_panel(img, pb, col, f"{m_name.replace('.pt','').upper()} ({len(pb)} det, conf>={VIS_CONF})"))
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    footer = np.zeros((28, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(footer, f"Image: {rec['image']} | VIS_CONF={VIS_CONF} (AP uses VAL_CONF={VAL_CONF})",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    cv2.imwrite(str(OUT_DIR / "predictions" / f"{idx+1:02d}_{tag}.png"), np.vstack([grid, footer]))
print(f"Đã lưu {len(selected_vis)} bảng ảnh so sánh tại:", OUT_DIR / "predictions")'''),

        ('code', '''# === XUẤT BASELINE_REPORT.md, manifest.json, ĐỒNG BỘ DRIVE & IN TRẠNG THÁI CUỐI ===
overall_status = determine_overall_status(MODELS, SUBSETS, completed_pairs, speed_completed)
report_md = format_report_markdown(
    dataset_info=dataset_info, env_info=env_info, eval_cfg=eval_cfg,
    model_specs=model_specs, eval_rows=eval_rows, macro_rows=macro_rows,
    speed_rows=speed_rows, overall_status=overall_status,
    sanity_summary=sanity_summary, vis_conf=VIS_CONF,
)
(OUT_DIR / "BASELINE_REPORT.md").write_text(report_md, encoding="utf-8")

manifest = dict(
    status=overall_status,
    dataset_hash=dataset_info["dataset_hash"],
    dataset_root=dataset_info["root"],
    data_colab_yaml=dataset_info["data_colab_yaml"],
    code_id=CODE_ID,
    models=MODELS,
    completed_evals=sorted([f"{m}::{k}" for m, k in completed_pairs]),
    completed_speed=sorted(speed_completed),
    drive_backup_dir=SAVE_TO_DRIVE_DIR,
)
save(OUT_DIR / "manifest.json", manifest)
sync_results_to_drive()

print("=" * 68)
print(f"BASELINE STATUS: {overall_status}")
print(f"Dataset hash   : {dataset_info['dataset_hash']}")
print(f"Evals completed: {len(completed_pairs)} / {len(MODELS) * len(SUBSETS)}")
print(f"Speed completed: {len(speed_completed)} / {len(MODELS)}")
print(f"Report         : {OUT_DIR / 'BASELINE_REPORT.md'}")
if SAVE_TO_DRIVE_DIR:
    print(f"Drive backup   : {SAVE_TO_DRIVE_DIR}")
print("=" * 68)'''),
    ]
    write_notebook(content, 'cw-colab-base', ROOT / 'notebooks/02_COCO_Baseline_Colab.ipynb')


def generate():
    code_id, literal = build_helper_bundle()
    generate_notebook_a(code_id, literal)
    generate_notebook_b(code_id, literal)


if __name__ == '__main__':
    generate()
