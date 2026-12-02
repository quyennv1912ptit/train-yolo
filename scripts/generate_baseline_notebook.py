"""Generate the standalone Kaggle Notebook 02 (YOLOv8n/m/x COCO Pretrained Baseline)."""
import base64
import hashlib
import io
import zipfile
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def bundle():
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
    return out.getvalue()


def generate():
    payload = bundle()
    code_id = hashlib.sha256(payload).hexdigest()
    chunks = base64.b64encode(payload).decode('ascii')
    literal = '\n'.join(repr(chunks[i:i+100]) for i in range(0, len(chunks), 100))

    content = [
        ('markdown', '''# 02 — YOLOv8n / YOLOv8m / YOLOv8x COCO Pretrained Baseline (Google Colab / Kaggle T4)

**Phạm vi:** Chỉ đánh giá các mô hình **COCO pretrained chính thức** (`yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt`) cho bài toán phát hiện người một lớp (`0: person`) trên **Dataset CHIRLA + WiseNET V2** đã khóa từ Notebook 01.
- **KHÔNG** fine-tune, **KHÔNG** train, **KHÔNG** export ONNX/TensorRT, **KHÔNG** quantization, **KHÔNG** chỉnh sửa dataset gốc.
- Đánh giá tuần tự `n → m → x` trên **cùng 1 GPU T4**, cùng `imgsz=640`, **FP32**, `classes=[0]`, `single_cls=False` để bảo đảm công bằng tuyệt đối.

### Hướng dẫn nhanh trên Google Colab
1. Chọn Runtime → **Change runtime type** → **T4 GPU**.
2. Vào biểu tượng **Secrets (chìa khóa)** ở thanh bên trái Colab, thêm secret tên `KAGGLE_API_TOKEN` và bật quyền truy cập cho notebook này.
3. Bấm **Run All** một lần duy nhất. Notebook tự tải Output của `quyennv1912/01-build-dataset` bằng `kagglehub` vào `/content/kaggle_outputs`, tự dò bản V2 đã khóa (`metadata/dataset_lock.json`), đánh giá đủ 3 mô hình và lưu kết quả tại `/content/baseline_yolov8/`.'''),

        ('code', '''import importlib.util
from pathlib import Path

# === CẤU HÌNH ĐÁNH GIÁ ĐỒNG NHẤT (CỐ ĐỊNH TRƯỚC KHI CHẠY TEST) ===
MODELS = [
    "yolov8n.pt",
    "yolov8m.pt",
    "yolov8x.pt",
]

IMGSZ = 640
DEVICE = 0
SEED = 42

VAL_CONF = 0.001
VAL_IOU = 0.7
PERSON_CLASS_ID = 0

USE_TTA = False
USE_FP16 = False

# Ngưỡng hiển thị trực quan (KHÁC VAL_CONF=0.001 dùng để tính AP)
VIS_CONF = 0.25
SPEED_BENCHMARK_IMAGES = 200
SPEED_WARMUP = 20

# Nguồn Dataset V2 trên Kaggle (dùng khi chạy Google Colab)
KAGGLE_NOTEBOOK_HANDLE = "quyennv1912/01-build-dataset"
DATASET_ROOT = None
EXPECTED_DATASET_HASH = None  # Tùy chọn: khóa cứng hash V2 nếu muốn kiểm tra chặt
ALLOW_CPU_FALLBACK = False    # Mặc định yêu cầu GPU NVIDIA T4

IS_COLAB = importlib.util.find_spec("google.colab") is not None or (
    Path("/content").is_dir() and not Path("/kaggle/working").is_dir()
)
WORK_BASE = Path("/content") if IS_COLAB else Path("/kaggle/working")
INPUT_ROOT = Path("/content/kaggle_outputs") if IS_COLAB else Path("/kaggle/input")
OUT_DIR = WORK_BASE / "baseline_yolov8"
WEIGHTS_CACHE = WORK_BASE / ".yolo_weights"

for sub in ("results", "logs", "figures", "predictions", "subsets"):
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
WEIGHTS_CACHE.mkdir(parents=True, exist_ok=True)
print(f"Runtime: {'Google Colab' if IS_COLAB else 'Kaggle'} | Input: {INPUT_ROOT} | Output: {OUT_DIR}")'''),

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
pkg_root = WORK_BASE / ".cw-baseline-pkg" / CODE_ID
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
    select_speed_benchmark_images,
    validate_dataset_samples,
)
from chirla_wisenet.core import Stop, digest, save

print("Helper bundle verified. CODE_ID:", CODE_ID[:16])'''),

        ('code', '''# === TẢI DATASET V2 TỪ KAGGLE OUTPUT KHI CHẠY TRÊN GOOGLE COLAB ===
import os
import subprocess

if IS_COLAB and DATASET_ROOT is None:
    # Bỏ qua tải lại nếu đã có dataset V2 khóa trong /content/kaggle_outputs
    already_ready = False
    if INPUT_ROOT.is_dir():
        try:
            _ = discover_locked_dataset(INPUT_ROOT, expected_hash=EXPECTED_DATASET_HASH)
            already_ready = True
            print("Đã có sẵn Dataset V2 khóa tại:", INPUT_ROOT, "(bỏ qua bước tải lại).")
        except Stop:
            already_ready = False

    if not already_ready:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "kagglehub"], check=True)
        import kagglehub
        from google.colab import userdata

        token = userdata.get("KAGGLE_API_TOKEN")
        if not token:
            raise RuntimeError(
                "BLOCKED: Thiếu secret KAGGLE_API_TOKEN trong Colab Secrets. "
                "Hãy mở mục Secrets (biểu tượng chìa khóa bên trái Colab), thêm KAGGLE_API_TOKEN và bật quyền truy cập."
            )
        os.environ["KAGGLE_API_TOKEN"] = token
        INPUT_ROOT.mkdir(parents=True, exist_ok=True)
        output_path = kagglehub.notebook_output_download(
            KAGGLE_NOTEBOOK_HANDLE,
            output_dir=str(INPUT_ROOT),
        )
        INPUT_ROOT = Path(output_path)
        print("Đã tải về:", output_path)
else:
    print("Sử dụng đường dẫn Input sẵn có:", DATASET_ROOT or INPUT_ROOT)'''),

        ('code', '''import gc
import importlib
import json
import os
import platform
import random
import subprocess
import time

if importlib.util.find_spec("ultralytics") is None:
    print("Đang cài đặt ultralytics...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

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
gpu_count = torch.cuda.device_count() if cuda_ok else 0
if not cuda_ok and not ALLOW_CPU_FALLBACK:
    raise RuntimeError("BLOCKED: Không phát hiện GPU CUDA. Hãy chọn Accelerator GPU T4 trên Kaggle trước khi chạy.")

if cuda_ok:
    if DEVICE >= gpu_count:
        raise RuntimeError(f"BLOCKED: DEVICE={DEVICE} vượt quá số GPU hiện có ({gpu_count}).")
    gpu_name = torch.cuda.get_device_name(DEVICE)
    gpu_vram_gb = round(torch.cuda.get_device_properties(DEVICE).total_memory / (1024 ** 3), 2)
else:
    gpu_name = "CPU"
    gpu_vram_gb = 0.0

env_info = dict(
    python=platform.python_version(),
    platform=platform.platform(),
    torch=torch.__version__,
    cuda_available=cuda_ok,
    cuda_version=torch.version.cuda,
    gpu_count=gpu_count,
    active_device=DEVICE if cuda_ok else "cpu",
    gpu_name=gpu_name,
    gpu_vram_gb=gpu_vram_gb,
    ultralytics=ultralytics.__version__,
    cv2=cv2.__version__,
    numpy=np.__version__,
    matplotlib=matplotlib.__version__,
    code_id=CODE_ID,
)
save(OUT_DIR / "environment.json", env_info)
print(json.dumps(env_info, indent=2, ensure_ascii=False))'''),

        ('code', '''# === TỰ ĐỘNG TÌM VÀ XÁC MINH DATASET V2 ĐÃ KHÓA (READ-ONLY) ===
dataset_info = discover_locked_dataset(
    INPUT_ROOT,
    explicit_root=DATASET_ROOT,
    expected_hash=EXPECTED_DATASET_HASH,
)
sample_audit = validate_dataset_samples(dataset_info["root"], sample_check_limit=24)
dataset_info["verified_counts"] = sample_audit
save(OUT_DIR / "dataset_info.json", dataset_info)

print("Dataset root:", dataset_info["root"])
print("Dataset hash:", dataset_info["dataset_hash"])
print("Visual review status:", dataset_info["visual_review_status"])
print("Verified counts:", json.dumps(sample_audit, indent=2, ensure_ascii=False))'''),

        ('code', '''# === TẠO DANH SÁCH ẢNH & YAML TẠM THEO NGUỒN (KHÔNG SỬA /kaggle/input) ===
subset_specs = build_subset_manifests(dataset_info["root"], OUT_DIR)
speed_images, speed_txt_path, speed_txt_sha = select_speed_benchmark_images(
    dataset_info["root"], OUT_DIR, target_count=SPEED_BENCHMARK_IMAGES, seed=SEED
)

print("Các tập đánh giá đã tạo:")
for key, spec in subset_specs.items():
    print(f"  - {key:15s}: {spec['images']:5d} ảnh | {spec['gt_boxes']:6d} GT boxes | yaml={spec['yaml']}")
print(f"Tập benchmark tốc độ cố định: {len(speed_images)} ảnh ({speed_txt_path})")'''),

        ('code', '''# === TẢI TRỌNG SỐ COCO CHÍNH THỨC, THỐNG KÊ MODEL & SANITY CHECK CLASS 0 (PERSON) ===
import shutil

eval_cfg = dict(
    imgsz=IMGSZ,
    device=DEVICE if cuda_ok else "cpu",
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

# Chọn 8 ảnh mẫu (4 CHIRLA + 4 WiseNET) từ test để sanity check lọc class 0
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
    if not cached_pt.is_file():
        raise RuntimeError(f"BLOCKED: Không tìm thấy trọng số chính thức {m_name}")
    model_paths[m_name] = str(cached_pt)
    model_hashes[m_name] = digest(cached_pt)

    model = YOLO(str(cached_pt))
    names_map = model.names
    assert names_map.get(0) == "person" if isinstance(names_map, dict) else names_map[0] == "person", (
        f"Class 0 của {m_name} không phải person: {names_map}"
    )

    params = sum(p.numel() for p in model.model.parameters())
    weights_mb = round(cached_pt.stat().st_size / (1024 ** 2), 2)
    try:
        info_tuple = model.info(detailed=False, verbose=False)
        gflops = round(float(info_tuple[3]), 2) if isinstance(info_tuple, (tuple, list)) and len(info_tuple) >= 4 else None
    except Exception:
        gflops = None

    # Sanity check: so sánh predict không lọc class vs lọc classes=[0]
    raw_preds = model.predict(
        sanity_imgs, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU,
        device=eval_cfg["device"], half=USE_FP16, verbose=False
    )
    filt_preds = model.predict(
        sanity_imgs, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
        device=eval_cfg["device"], half=USE_FP16, verbose=False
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
        model=m_name,
        checkpoint=str(cached_pt),
        sha256=model_hashes[m_name],
        parameters=params,
        weights_mb=weights_mb,
        gflops=gflops,
        imgsz=IMGSZ,
        precision="FP16" if USE_FP16 else "FP32",
        gpu=gpu_name,
    ))
    del model
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()

pd.DataFrame(model_specs).to_csv(OUT_DIR / "model_specs.csv", index=False)
print("Model specs:")
display(pd.DataFrame(model_specs)[["model", "parameters", "weights_mb", "gflops", "imgsz", "precision", "gpu"]])
print("Sanity check class 0 (person):", json.dumps(sanity_summary, indent=2, ensure_ascii=False))'''),

        ('code', '''# === ĐÁNH GIÁ TUẦN TỰ YOLOv8n -> YOLOv8m -> YOLOv8x TRÊN 6 SUBSET (CÓ CHECKPOINT & OOM RETRY) ===
def default_val_batch(model_name, vram_gb):
    if vram_gb >= 14:
        return {"yolov8n.pt": 32, "yolov8m.pt": 16, "yolov8x.pt": 8}.get(model_name, 8)
    return {"yolov8n.pt": 16, "yolov8m.pt": 8, "yolov8x.pt": 4}.get(model_name, 4)

def safe_float(val):
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=float).ravel()
        if arr.size == 0 or not np.isfinite(arr[0]):
            return None
        return float(arr[0])
    except Exception:
        return None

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

        batch = default_val_batch(m_name, gpu_vram_gb)
        t0 = time.perf_counter()
        metrics = None
        while True:
            try:
                metrics = model.val(
                    data=spec["yaml"],
                    split="val",
                    imgsz=IMGSZ,
                    batch=batch,
                    conf=VAL_CONF,
                    iou=VAL_IOU,
                    classes=[PERSON_CLASS_ID],
                    single_cls=False,
                    half=USE_FP16,
                    augment=USE_TTA,
                    device=eval_cfg["device"],
                    workers=2,
                    plots=False,
                    save_json=False,
                    verbose=False,
                    project=str(OUT_DIR / "logs"),
                    name=f"{m_name.replace('.pt', '')}_{sub_key}",
                    exist_ok=True,
                )
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and batch > 1:
                    if cuda_ok:
                        torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    print(f"  [OOM RETRY] Giảm batch xuống {batch} (giữ nguyên imgsz={IMGSZ}, FP32)...")
                else:
                    raise

        elapsed_s = round(time.perf_counter() - t0, 2)
        box = getattr(metrics, "box", None)
        speed = getattr(metrics, "speed", {}) or {}
        prec = safe_float(getattr(box, "mp", None) if box is not None else None)
        rec = safe_float(getattr(box, "mr", None) if box is not None else None)
        map50 = safe_float(getattr(box, "map50", None) if box is not None else None)
        map50_95 = safe_float(getattr(box, "map", None) if box is not None else None)
        f1_attr = safe_float(getattr(box, "f1", None) if box is not None else None)
        f1_val = f1_attr if f1_attr is not None else compute_f1(prec, rec)

        pre_ms = safe_float(speed.get("preprocess"))
        inf_ms = safe_float(speed.get("inference"))
        post_ms = safe_float(speed.get("postprocess"))
        tot_ms = (pre_ms + inf_ms + post_ms) if all(x is not None for x in (pre_ms, inf_ms, post_ms)) else None

        row = dict(
            status="PASS",
            cache_key=ckey,
            model=m_name,
            split=sp,
            source=src,
            subset_key=sub_key,
            batch_used=batch,
            images=spec["images"],
            gt_boxes=spec["gt_boxes"],
            pred_boxes=None,
            pred_boxes_note="model.val() dùng conf=0.001 (tối đa 300 box/ảnh cho PR curve); không dùng làm số box dự đoán thực dụng",
            precision=prec,
            recall=rec,
            f1=f1_val,
            map50=map50,
            map50_95=map50_95,
            preprocess_ms=pre_ms,
            inference_ms=inf_ms,
            postprocess_ms=post_ms,
            total_ms_per_img=tot_ms,
            wall_seconds=elapsed_s,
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
    if cuda_ok:
        torch.cuda.empty_cache()'''),

        ('code', '''# === BENCHMARK TỐC ĐỘ INFERENCE CÔNG BẰNG (BATCH=1, FP32, IMGSZ=640, TÁCH KHỎI model.val()) ===
print(f"Đang nạp {len(speed_images)} ảnh benchmark vào RAM để loại trừ thời gian đọc ổ đĩa...")
bench_imgs_bgr = [cv2.imread(p) for p in speed_images]
assert all(im is not None for im in bench_imgs_bgr), "Có ảnh benchmark không đọc được!"

speed_rows = []
speed_completed = set()
speed_cfg = dict(
    imgsz=IMGSZ, batch=1, precision="FP32", half=False,
    warmup=SPEED_WARMUP, n_images=len(bench_imgs_bgr),
    vis_conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
    device=eval_cfg["device"], gpu=gpu_name,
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
    dev_obj = torch.device(f"cuda:{DEVICE}" if cuda_ok else "cpu")
    model.model.to(dev_obj).float().eval()

    if cuda_ok:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)

    # 1. Đo thuần Model Forward (batch=1, 3x640x640, FP32)
    dummy = torch.zeros((1, 3, IMGSZ, IMGSZ), dtype=torch.float32, device=dev_obj)
    with torch.no_grad():
        for _ in range(SPEED_WARMUP):
            _ = model.model(dummy)
        if cuda_ok:
            torch.cuda.synchronize(DEVICE)
        fwd_ms = []
        for _ in range(len(bench_imgs_bgr)):
            if cuda_ok:
                torch.cuda.synchronize(DEVICE)
            t0 = time.perf_counter()
            _ = model.model(dummy)
            if cuda_ok:
                torch.cuda.synchronize(DEVICE)
            fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Đo End-to-End Predict (preprocess + forward + NMS) trên cùng 200 ảnh cố định
    for im in bench_imgs_bgr[:min(SPEED_WARMUP, len(bench_imgs_bgr))]:
        _ = model.predict(
            im, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
            half=False, device=eval_cfg["device"], verbose=False
        )
    if cuda_ok:
        torch.cuda.synchronize(DEVICE)

    e2e_ms = []
    pred_boxes_vis_conf = 0
    for im in bench_imgs_bgr:
        if cuda_ok:
            torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        res = model.predict(
            im, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
            half=False, device=eval_cfg["device"], verbose=False
        )
        if cuda_ok:
            torch.cuda.synchronize(DEVICE)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        if res and res[0].boxes is not None:
            pred_boxes_vis_conf += len(res[0].boxes)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2), 2) if cuda_ok else None
    peak_reserved_mb = round(torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2), 2) if cuda_ok else None

    fwd_arr = np.array(fwd_ms, dtype=float)
    e2e_arr = np.array(e2e_ms, dtype=float)
    sp_row = dict(
        status="PASS",
        cache_key=sp_key,
        model=m_name,
        gpu=gpu_name,
        imgsz=IMGSZ,
        batch=1,
        precision="FP32",
        n_images=len(bench_imgs_bgr),
        forward_mean_ms=round(float(np.mean(fwd_arr)), 3),
        forward_median_ms=round(float(np.median(fwd_arr)), 3),
        forward_p95_ms=round(float(np.percentile(fwd_arr, 95)), 3),
        forward_fps=round(1000.0 / float(np.mean(fwd_arr)), 2),
        e2e_mean_ms=round(float(np.mean(e2e_arr)), 3),
        e2e_median_ms=round(float(np.median(e2e_arr)), 3),
        e2e_p90_ms=round(float(np.percentile(e2e_arr, 90)), 3),
        e2e_p95_ms=round(float(np.percentile(e2e_arr, 95)), 3),
        e2e_fps=round(1000.0 / float(np.mean(e2e_arr)), 2),
        pred_boxes_at_vis_conf=pred_boxes_vis_conf,
        peak_vram_mb=peak_vram_mb,
        peak_vram_reserved_mb=peak_reserved_mb,
    )
    save(sp_file, sp_row)
    speed_rows.append(sp_row)
    speed_completed.add(m_name)
    print(
        f"[SPEED] {m_name:10s} | Forward={sp_row['forward_mean_ms']:6.2f}ms ({sp_row['forward_fps']:6.1f} FPS) | "
        f"E2E={sp_row['e2e_mean_ms']:6.2f}ms (med={sp_row['e2e_median_ms']:6.2f}, P95={sp_row['e2e_p95_ms']:6.2f}, "
        f"{sp_row['e2e_fps']:5.1f} FPS) | Peak VRAM={peak_vram_mb} MB"
    )
    del model, dummy
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()

pd.DataFrame(speed_rows).to_csv(OUT_DIR / "speed_benchmark.csv", index=False)'''),

        ('code', '''# === TỔNG HỢP BẢNG SO SÁNH & SINH 7 BIỂU ĐỒ KẾT QUẢ ===
macro_rows = compute_macro_50_50(eval_rows)
all_results_df = pd.DataFrame(eval_rows + macro_rows)
all_results_df.to_csv(OUT_DIR / "baseline_results.csv", index=False)
save(OUT_DIR / "baseline_results.json", dict(eval_rows=eval_rows, macro_50_50_supplemental=macro_rows))

by_key = {(r["model"], r["split"], r["source"]): r for r in eval_rows}
speed_by_model = {r["model"]: r for r in speed_rows}
spec_by_model = {r["model"]: r for r in model_specs}

# Bảng 1: Tổng hợp trên Test Combined
test_summary = []
source_summary = []
for m in MODELS:
    rt = by_key.get((m, "test", "combined"), {})
    rc = by_key.get((m, "test", "chirla"), {})
    rw = by_key.get((m, "test", "wisenet"), {})
    sp = speed_by_model.get(m, {})
    ms = spec_by_model.get(m, {})
    label = m.replace(".pt", "").upper()
    test_summary.append(dict(
        Model=label, Parameters=ms.get("parameters"), mAP50=rt.get("map50"),
        **{"mAP50-95": rt.get("map50_95")}, Precision=rt.get("precision"), Recall=rt.get("recall"),
        **{"Latency (ms)": sp.get("e2e_mean_ms"), "FPS": sp.get("e2e_fps"), "Peak VRAM (MB)": sp.get("peak_vram_mb")},
    ))
    source_summary.append(dict(
        Model=label,
        **{"CHIRLA mAP50-95": rc.get("map50_95"), "WiseNET mAP50-95": rw.get("map50_95"),
           "Combined mAP50-95": rt.get("map50_95")},
    ))

df_test = pd.DataFrame(test_summary)
df_src = pd.DataFrame(source_summary)
print("\\n=== BẢNG TỔNG HỢP TRÊN TEST (COMBINED) ===")
display(df_test)
print("\\n=== BẢNG ĐÁNH GIÁ RIÊNG NGUỒN TRÊN TEST ===")
display(df_src)

# Sinh 7 biểu đồ thực từ số liệu đo được
labels = [m.replace(".pt", "").upper() for m in MODELS]
x = np.arange(len(labels))
fig_dir = OUT_DIR / "figures"

# 1. mAP50-95 theo model (val vs test combined)
plt.figure(figsize=(7, 4.5))
val_m = [by_key.get((m, "val", "combined"), {}).get("map50_95") or 0 for m in MODELS]
tst_m = [by_key.get((m, "test", "combined"), {}).get("map50_95") or 0 for m in MODELS]
plt.bar(x - 0.18, val_m, 0.35, label="Val Combined", color="#0D9488")
plt.bar(x + 0.18, tst_m, 0.35, label="Test Combined", color="#2563EB")
plt.xticks(x, labels); plt.ylabel("mAP@0.50:0.95"); plt.title("1. mAP50-95 theo Model (COCO Pretrained)")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "01_map50_95_by_model.png", dpi=150); plt.close()

# 2. mAP50 theo model
plt.figure(figsize=(7, 4.5))
val_50 = [by_key.get((m, "val", "combined"), {}).get("map50") or 0 for m in MODELS]
tst_50 = [by_key.get((m, "test", "combined"), {}).get("map50") or 0 for m in MODELS]
plt.bar(x - 0.18, val_50, 0.35, label="Val Combined", color="#0D9488")
plt.bar(x + 0.18, tst_50, 0.35, label="Test Combined", color="#1D4ED8")
plt.xticks(x, labels); plt.ylabel("mAP@0.50"); plt.title("2. mAP50 theo Model (COCO Pretrained)")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "02_map50_by_model.png", dpi=150); plt.close()

# 3. Precision / Recall (Test Combined)
plt.figure(figsize=(7, 4.5))
p_vals = [by_key.get((m, "test", "combined"), {}).get("precision") or 0 for m in MODELS]
r_vals = [by_key.get((m, "test", "combined"), {}).get("recall") or 0 for m in MODELS]
plt.bar(x - 0.18, p_vals, 0.35, label="Precision", color="#2563EB")
plt.bar(x + 0.18, r_vals, 0.35, label="Recall", color="#F59E0B")
plt.xticks(x, labels); plt.ylabel("Score"); plt.title("3. Precision & Recall trên Test Combined")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "03_precision_recall.png", dpi=150); plt.close()

# 4. mAP CHIRLA vs WiseNET (Test)
plt.figure(figsize=(7.5, 4.5))
c_vals = [by_key.get((m, "test", "chirla"), {}).get("map50_95") or 0 for m in MODELS]
w_vals = [by_key.get((m, "test", "wisenet"), {}).get("map50_95") or 0 for m in MODELS]
plt.bar(x - 0.25, c_vals, 0.24, label="CHIRLA Test", color="#2563EB")
plt.bar(x, w_vals, 0.24, label="WiseNET Test", color="#D97706")
plt.bar(x + 0.25, tst_m, 0.24, label="Combined Test", color="#10B981")
plt.xticks(x, labels); plt.ylabel("mAP@0.50:0.95"); plt.title("4. So sánh mAP50-95: CHIRLA vs WiseNET vs Combined (Test)")
plt.ylim(0, 1.0); plt.grid(axis="y", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig(fig_dir / "04_chirla_vs_wisenet_map.png", dpi=150); plt.close()

# 5. Latency & FPS (E2E vs Forward)
fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
e2e_lat = [speed_by_model.get(m, {}).get("e2e_mean_ms") or 0 for m in MODELS]
e2e_fps = [speed_by_model.get(m, {}).get("e2e_fps") or 0 for m in MODELS]
ax1.bar(x - 0.18, e2e_lat, 0.35, label="E2E Latency (ms)", color="#DC2626")
ax1.set_ylabel("Latency (ms)", color="#DC2626"); ax1.set_xticks(x); ax1.set_xticklabels(labels)
ax2 = ax1.twinx()
ax2.bar(x + 0.18, e2e_fps, 0.35, label="E2E FPS", color="#2563EB")
ax2.set_ylabel("FPS", color="#2563EB")
plt.title(f"5. E2E Latency & FPS (Batch=1, FP32, imgsz={IMGSZ}, {gpu_name})")
fig.tight_layout(); plt.savefig(fig_dir / "05_latency_and_fps.png", dpi=150); plt.close()

# 6. Scatter Accuracy vs Latency
plt.figure(figsize=(7, 4.5))
plt.scatter(e2e_lat, tst_m, s=140, color="#2563EB", zorder=3)
for lx, ly, lb in zip(e2e_lat, tst_m, labels):
    plt.annotate(lb, (lx, ly), textcoords="offset points", xytext=(8, 6), fontweight="bold")
plt.xlabel("E2E Latency (ms/ảnh, batch=1, FP32)"); plt.ylabel("Test Combined mAP@0.50:0.95")
plt.title("6. Accuracy vs Latency Trade-off (Test Combined)")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(fig_dir / "06_accuracy_vs_latency_scatter.png", dpi=150); plt.close()

# 7. Peak GPU VRAM
plt.figure(figsize=(7, 4.5))
vrams = [speed_by_model.get(m, {}).get("peak_vram_mb") or 0 for m in MODELS]
plt.bar(x, vrams, 0.45, color="#7C3AED")
for xi, vv in zip(x, vrams):
    plt.text(xi, vv + max(vrams)*0.02, f"{vv:.1f} MB", ha="center", fontsize=10, fontweight="bold")
plt.xticks(x, labels); plt.ylabel("Peak VRAM Allocated (MB)")
plt.title(f"7. Peak GPU VRAM (Batch=1, FP32, {gpu_name})")
plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(fig_dir / "07_peak_vram.png", dpi=150); plt.close()
print("Đã xuất 7 biểu đồ vào:", fig_dir)'''),

        ('code', '''# === HIỂN THỊ ẢNH DỰ ĐOÁN THỰC TẾ: GT vs YOLOv8n vs YOLOv8m vs YOLOv8x (VIS_CONF=0.25) ===
import csv

def load_gt_boxes_xyxy(img_path, w, h):
    p = Path(img_path)
    parts = list(p.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            break
    lb_path = Path(*parts).with_suffix(".txt")
    boxes = []
    if lb_path.is_file():
        for ln in lb_path.read_text(encoding="utf-8").splitlines():
            sp = ln.split()
            if len(sp) == 5 and sp[0] == "0":
                xc, yc, bw, bh = map(float, sp[1:])
                boxes.append((int((xc - bw/2)*w), int((yc - bh/2)*h), int((xc + bw/2)*w), int((yc + bh/2)*h)))
    return boxes

def draw_boxes(img_bgr, boxes, color, title):
    canvas = img_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if len(b) >= 5:
            cv2.putText(canvas, f"{b[4]:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    # Resize uniform panel width=480
    scale = 480 / canvas.shape[1]
    resized = cv2.resize(canvas, (480, max(1, int(canvas.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    header = np.zeros((32, 480, 3), dtype=np.uint8)
    cv2.putText(header, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.vstack([header, resized])

# Chọn mẫu đa dạng từ test (người nhỏ, đông người, CHIRLA + WiseNET)
root_p = Path(dataset_info["root"])
test_meta = []
with (root_p / "metadata/samples.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["split"] == "test":
            test_meta.append(r)

selected_vis = []
for src in ("chirla", "wisenet"):
    pool = [r for r in test_meta if r["source"] == src]
    if not pool:
        continue
    small_cand = sorted([r for r in pool if r.get("min_area", 1.0) < 0.01], key=lambda x: x["min_area"])
    crowd_cand = sorted(pool, key=lambda x: (-x["bbox_count"], x["image"]))
    mid_cand = sorted(pool, key=lambda x: x["image"])
    for tag, cand_list in [("small_person", small_cand), ("crowded", crowd_cand), ("general", mid_cand)]:
        for c in cand_list:
            if c["image"] not in {x[1]["image"] for x in selected_vis}:
                selected_vis.append((f"{src}_{tag}", c))
                break

# Nạp 3 model tuần tự để suy luận trên nhóm ảnh minh họa
vis_preds = {m: {} for m in MODELS}
for m_name in MODELS:
    model = YOLO(model_paths[m_name])
    for tag, rec in selected_vis:
        im_path = str(root_p / rec["image"])
        res = model.predict(
            im_path, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[PERSON_CLASS_ID],
            half=USE_FP16, device=eval_cfg["device"], verbose=False
        )[0]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            boxes = [(a, b, c, d, float(cf)) for (a, b, c, d), cf in zip(xyxy, confs)]
        vis_preds[m_name][rec["image"]] = boxes
    del model
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()

for idx, (tag, rec) in enumerate(selected_vis):
    im_path = root_p / rec["image"]
    img = cv2.imread(str(im_path))
    h, w = img.shape[:2]
    gt = load_gt_boxes_xyxy(im_path, w, h)
    p_gt = draw_boxes(img, gt, (0, 220, 0), f"GT ({len(gt)} person) | {tag}")
    panels = [p_gt]
    for m_name, col in zip(MODELS, [(255, 160, 0), (0, 180, 255), (0, 80, 255)]):
        pb = vis_preds[m_name][rec["image"]]
        panels.append(draw_boxes(img, pb, col, f"{m_name.replace('.pt','').upper()} ({len(pb)} det, conf>={VIS_CONF})"))
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    footer = np.zeros((28, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        footer,
        f"Image: {rec['image']} | VIS_CONF={VIS_CONF} (visualization only; AP uses VAL_CONF={VAL_CONF})",
        (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1
    )
    out_img = OUT_DIR / "predictions" / f"{idx+1:02d}_{tag}.png"
    cv2.imwrite(str(out_img), np.vstack([grid, footer]))

print(f"Đã lưu {len(selected_vis)} bảng ảnh đối chiếu GT vs n/m/x tại:", OUT_DIR / "predictions")'''),

        ('code', '''# === XUẤT BASELINE_REPORT.md, manifest.json & IN TRẠNG THÁI CUỐI ===
overall_status = determine_overall_status(MODELS, SUBSETS, completed_pairs, speed_completed)
report_md = format_report_markdown(
    dataset_info=dataset_info,
    env_info=env_info,
    eval_cfg=eval_cfg,
    model_specs=model_specs,
    eval_rows=eval_rows,
    macro_rows=macro_rows,
    speed_rows=speed_rows,
    overall_status=overall_status,
    sanity_summary=sanity_summary,
    vis_conf=VIS_CONF,
)
(OUT_DIR / "BASELINE_REPORT.md").write_text(report_md, encoding="utf-8")

manifest = dict(
    status=overall_status,
    dataset_hash=dataset_info["dataset_hash"],
    dataset_root=dataset_info["root"],
    code_id=CODE_ID,
    models=MODELS,
    completed_evals=sorted([f"{m}::{k}" for m, k in completed_pairs]),
    completed_speed=sorted(speed_completed),
    outputs={
        "report": str(OUT_DIR / "BASELINE_REPORT.md"),
        "results_csv": str(OUT_DIR / "baseline_results.csv"),
        "results_json": str(OUT_DIR / "baseline_results.json"),
        "model_specs_csv": str(OUT_DIR / "model_specs.csv"),
        "speed_benchmark_csv": str(OUT_DIR / "speed_benchmark.csv"),
        "environment_json": str(OUT_DIR / "environment.json"),
        "dataset_info_json": str(OUT_DIR / "dataset_info.json"),
        "figures_dir": str(OUT_DIR / "figures"),
        "predictions_dir": str(OUT_DIR / "predictions"),
    },
)
save(OUT_DIR / "manifest.json", manifest)

print("=" * 64)
print(f"BASELINE STATUS: {overall_status}")
print(f"Dataset hash   : {dataset_info['dataset_hash']}")
print(f"Evals completed: {len(completed_pairs)} / {len(MODELS) * len(SUBSETS)}")
print(f"Speed completed: {len(speed_completed)} / {len(MODELS)}")
print(f"Report         : {OUT_DIR / 'BASELINE_REPORT.md'}")
print("=" * 64)'''),
    ]

    cells = []
    for index, (kind, text) in enumerate(content):
        cell = nb.v4.new_code_cell(text) if kind == 'code' else nb.v4.new_markdown_cell(text)
        cell.id = f'cw-baseline-{index:02d}'
        if kind == 'code':
            compile(text, cell.id, 'exec')
        cells.append(cell)
    notebook = nb.v4.new_notebook(
        cells=cells,
        metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    )
    nb.validate(notebook)
    nb.write(notebook, ROOT / 'notebooks/02_COCO_Baseline.ipynb')


if __name__ == '__main__':
    generate()
