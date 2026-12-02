"""Generate Notebook 03 (03_Finetune_YOLOv8_NMX_Colab.ipynb) for Google Colab GPU fine-tuning."""
import base64
import hashlib
import io
import zipfile
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def build_bundle():
    paths = sorted([
        ROOT / 'src/chirla_wisenet/__init__.py',
        ROOT / 'src/chirla_wisenet/core.py',
        ROOT / 'src/chirla_wisenet/baseline.py',
        ROOT / 'src/chirla_wisenet/finetune.py',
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


def generate():
    code_id, literal = build_bundle()
    content = [
        ('markdown', '''# 03 — High-Quality Fine-tuning YOLOv8n / YOLOv8m / YOLOv8x trên CHIRLA + WiseNET V2 (Google Colab GPU)

**Mục tiêu nghiên cứu:** Fine-tuning hai giai đoạn từ official COCO pretrained weights (`yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt`) cho bài toán phát hiện người một lớp (`0: person`) trên **Dataset CHIRLA + WiseNET V2** (`dataset_hash = e035c889...`), tối ưu hóa hiệu năng trên cả CHIRLA và đặc biệt cải thiện WiseNET (~40% ở baseline) trong khi kiểm soát catastrophic forgetting và bảo đảm tái lập.

- **Không** xây lại dataset, **không** dùng tập `test` để điều chỉnh hyperparameter hay chọn checkpoint, **không** quantization (để dành Phase 05).
- Hỗ trợ chạy riêng từng model (`SELECT_MODELS = ["yolov8n"]`) hoặc tuần tự `n → m → x`, **lưu bền vững và resume an toàn trên Google Drive** khi Colab ngắt phiên.

### Hướng dẫn chạy trên Google Colab
1. Chọn **Runtime → Change runtime type → T4 GPU** (tương thích L4/A100).
2. Điền nguồn ZIP V2 (`KAGGLE_PACKAGE_NOTEBOOK` từ Notebook 01A + secret `KAGGLE_API_TOKEN` trong Colab Secrets, **hoặc** `DRIVE_ZIP_PATH` trên Google Drive).
3. Chấp nhận mount Google Drive để tự động sao lưu `last.pt`, `best.pt`, logs và báo cáo tại `MyDrive/YOLOv8_CHIRLA_WiseNET_V2/`.
4. Bấm **Run All**. Nếu Colab ngắt giữa chừng, giữ nguyên `RESUME = True` và bấm **Run All** lại — notebook tự khôi phục đúng model & stage chưa xong từ `last.pt` trên Drive.'''),

        ('code', '''from pathlib import Path

# === CẤU HÌNH HUẤN LUYỆN KHỞI ĐIỂM (STARTING CONFIGURATION — CÓ THỂ ĐIỀU CHỈNH THEO VALIDATION) ===
MODELS = ["yolov8n", "yolov8m", "yolov8x"]
SELECT_MODELS = ["yolov8n", "yolov8m", "yolov8x"]  # Có thể đổi thành ["yolov8n"] để chạy từng model

IMGSZ = 640
SEED = 42
DEVICE = 0

OPTIMIZER = "AdamW"       # Bắt buộc tường minh, không dùng "auto"
AMP = True                # AMP FP16 khi train (test cuối cùng vẫn đo FP32 để khớp Baseline NB02)
COS_LR = True
NBS = 32                  # Nominal batch size -> Ultralytics tự tính accumulate = max(round(nbs/batch), 1)

STAGE_A_EPOCHS = 3
STAGE_A_LR = 2e-4
STAGE_A_FREEZE = 10       # Đóng băng 10 tầng đầu backbone YOLOv8 (sẽ kiểm tra thực tế kiến trúc trước khi train)

STAGE_B_MAX_EPOCHS = 45
STAGE_B_LR = 5e-5
STAGE_B_FREEZE = 0        # Mở băng toàn bộ mạng ở Stage B

WEIGHT_DECAY = 5e-4
EARLY_STOP_PATIENCE = 12
SAVE_PERIOD = 5           # Lưu checkpoint định kỳ mỗi 5 epoch để chọn lọc theo Multi-Domain Val

# Tùy chọn cân bằng miền CHIRLA/WiseNET (chỉ áp dụng trên split train)
USE_DOMAIN_BALANCING = False   # False: Natural (80.6/19.4); True: Balanced (~60/40)
BALANCED_WISENET_RATIO = 0.40
RUN_PILOT = False              # True: chạy pilot ngắn trên yolov8n so sánh Natural vs Balanced trên Val
PILOT_EPOCHS = 5

RESUME = True                  # Tự khôi phục từ last.pt trên Drive nếu Colab bị ngắt
VAL_CONF = 0.001
VAL_IOU = 0.7
VIS_CONF = 0.25
SPEED_BENCHMARK_IMAGES = 200
SPEED_WARMUP = 20

# === NGUỒN DATASET V2 & GOOGLE DRIVE ===
KAGGLE_PACKAGE_NOTEBOOK = "quyennv1912/<slug-notebook-package>"  # Slug Notebook 01A trên Kaggle
KAGGLE_PACKAGE_VERSION = None
DRIVE_ZIP_PATH = None          # Ví dụ: "/content/drive/MyDrive/CHIRLA_WiseNET_V2_Colab.zip"
DRIVE_MANIFEST_PATH = None
EXPECTED_DATASET_HASH = "e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704"

# Tùy chọn trỏ tới baseline_results.json thực tế nếu muốn đối chiếu tự động thay vì bảng tham chiếu V1
BASELINE_RESULTS_JSON = None

USE_DRIVE = True
DRIVE_ROOT = Path("/content/drive/MyDrive/YOLOv8_CHIRLA_WiseNET_V2")
DOWNLOAD_DIR = Path("/content/kaggle_package")
EXTRACT_DIR = Path("/content/datasets/chirla_wisenet_v2")
OUT_DIR = Path("/content/finetune_yolov8")
WEIGHTS_CACHE = Path("/content/.yolo_weights")
RESERVE_BYTES = 1_000_000_000

for sub in ("figures", "figures/qualitative", "evaluations", "logs", "models", "subsets"):
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
for m in MODELS:
    (OUT_DIR / "models" / m).mkdir(parents=True, exist_ok=True)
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
    raise RuntimeError("Embedded finetune helper bundle integrity failure")
pkg_root = Path("/content/.cw-finetune-pkg") / CODE_ID
pkg_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(pkg_root)
src_dir = str(pkg_root / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from chirla_wisenet.baseline import (
    build_subset_manifests,
    compute_f1,
    compute_macro_50_50,
    discover_locked_dataset,
    safe_extract_dataset_zip,
    select_speed_benchmark_images,
    validate_dataset_samples,
    write_colab_data_yaml,
)
from chirla_wisenet.core import Stop, digest, fingerprint, read_json, save
from chirla_wisenet.finetune import (
    BASELINE_V1_REFERENCE,
    DEFAULT_PHYSICAL_BATCH,
    FINETUNE_MODELS,
    atomic_sync_file,
    build_stage_train_args,
    build_train_manifests,
    compute_before_after_comparison,
    determine_finetune_status,
    effective_accumulation,
    format_finetune_report_markdown,
    select_best_checkpoint_by_val,
    verify_resume_compatibility,
)
print("Helper bundle verified. CODE_ID:", CODE_ID[:16])'''),

        ('code', '''# === MOUNT GOOGLE DRIVE, TẢI/GIẢI NÉN DATASET V2 & XÁC MINH HASH ===
import json
import os
import shutil
import subprocess

if USE_DRIVE or DRIVE_ZIP_PATH:
    if not Path("/content/drive/MyDrive").is_dir():
        from google.colab import drive
        drive.mount("/content/drive")
    if USE_DRIVE:
        for sub in ("yolov8n", "yolov8m", "yolov8x", "experiments", "reports"):
            (DRIVE_ROOT / sub).mkdir(parents=True, exist_ok=True)
        print("Google Drive backup root:", DRIVE_ROOT)

dataset_ready = False
if EXTRACT_DIR.is_dir():
    try:
        dataset_info = discover_locked_dataset(EXTRACT_DIR, expected_hash=EXPECTED_DATASET_HASH)
        dataset_info["verified_counts"] = validate_dataset_samples(dataset_info["root"], sample_check_limit=24)
        dataset_ready = True
        print("Đã có Dataset V2 hợp lệ tại:", dataset_info["root"], "(bỏ qua tải/giải nén).")
    except Stop:
        dataset_ready = False

if not dataset_ready:
    ZIP_PATH, PKG_MAN = None, None
    if DRIVE_ZIP_PATH:
        ZIP_PATH = Path(DRIVE_ZIP_PATH)
        if not ZIP_PATH.is_file():
            raise RuntimeError(f"BLOCKED: Không tìm thấy ZIP trên Drive: {ZIP_PATH}")
        PKG_MAN = Path(DRIVE_MANIFEST_PATH) if DRIVE_MANIFEST_PATH else (ZIP_PATH.parent / "package_manifest.json")
        PKG_MAN = PKG_MAN if PKG_MAN.is_file() else None
    else:
        existing = sorted(DOWNLOAD_DIR.rglob("CHIRLA_WiseNET_V2_Colab.zip"))
        if existing:
            ZIP_PATH = existing[0]
            cand_m = ZIP_PATH.parent / "package_manifest.json"
            PKG_MAN = cand_m if cand_m.is_file() else None
        else:
            if "<slug" in KAGGLE_PACKAGE_NOTEBOOK:
                raise RuntimeError("BLOCKED: Hãy điền slug Notebook 01A vào KAGGLE_PACKAGE_NOTEBOOK hoặc chỉ định DRIVE_ZIP_PATH.")
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "kagglehub"], check=True)
            import kagglehub
            from google.colab import userdata

            def _sec(k):
                try:
                    return userdata.get(k)
                except Exception:
                    return None

            tok, ku, kk = _sec("KAGGLE_API_TOKEN"), _sec("KAGGLE_USERNAME"), _sec("KAGGLE_KEY")
            if tok:
                os.environ["KAGGLE_API_TOKEN"] = tok
            elif ku and kk:
                os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = ku, kk
            else:
                raise RuntimeError("BLOCKED: Thiếu KAGGLE_API_TOKEN (hoặc KAGGLE_USERNAME/KAGGLE_KEY) trong Colab Secrets.")
            handle = KAGGLE_PACKAGE_NOTEBOOK.strip().rstrip("/")
            if KAGGLE_PACKAGE_VERSION is not None:
                handle = f"{handle}/versions/{int(KAGGLE_PACKAGE_VERSION)}"
            dl_root = Path(kagglehub.notebook_output_download(handle, output_dir=str(DOWNLOAD_DIR)))
            zips = sorted(dl_root.rglob("CHIRLA_WiseNET_V2_Colab.zip")) or sorted(dl_root.rglob("*.zip"))
            if not zips:
                raise RuntimeError(f"BLOCKED: Không thấy file ZIP trong {dl_root}")
            ZIP_PATH = zips[0]
            mans = sorted(dl_root.rglob("package_manifest.json"))
            PKG_MAN = mans[0] if mans else None

    dataset_info = safe_extract_dataset_zip(
        ZIP_PATH, EXTRACT_DIR, package_manifest_path=PKG_MAN,
        expected_dataset_hash=EXPECTED_DATASET_HASH, reserve_bytes=RESERVE_BYTES
    )

data_colab_yaml = write_colab_data_yaml(dataset_info["root"], OUT_DIR / "data_colab.yaml")
dataset_info["data_colab_yaml"] = data_colab_yaml
save(OUT_DIR / "dataset_info.json", dataset_info)
print("Dataset hash  :", dataset_info["dataset_hash"])
print("Verified counts:", json.dumps(dataset_info["verified_counts"], indent=2, ensure_ascii=False))'''),

        ('code', '''# === CÀI ULTRALYTICS, KIỂM TRA GPU & GHI ENVIRONMENT + CONFIG ===
import gc
import importlib.util
import platform
import random
import time

if importlib.util.find_spec("ultralytics") is None:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics"], check=True)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
import ultralytics
from ultralytics import YOLO

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("BLOCKED: Không phát hiện GPU CUDA. Hãy bật GPU T4/L4/A100 trên Colab trước khi fine-tune.")

gpu_name = torch.cuda.get_device_name(DEVICE)
total_vram_gb = round(torch.cuda.get_device_properties(DEVICE).total_memory / (1024 ** 3), 2)
free_b, _ = torch.cuda.mem_get_info(DEVICE)
free_vram_gb = round(free_b / (1024 ** 3), 2)

env_info = dict(
    runtime="Google Colab",
    python=platform.python_version(),
    platform=platform.platform(),
    torch=torch.__version__,
    cuda_version=torch.version.cuda,
    gpu_name=gpu_name,
    gpu_vram_gb=total_vram_gb,
    gpu_free_vram_gb=free_vram_gb,
    ultralytics=ultralytics.__version__,
    cv2=cv2.__version__,
    numpy=np.__version__,
    code_id=CODE_ID,
)
save(OUT_DIR / "environment.json", env_info)

config_summary = dict(
    models=MODELS, select_models=SELECT_MODELS, imgsz=IMGSZ, seed=SEED,
    optimizer=OPTIMIZER, amp=AMP, cos_lr=COS_LR, nbs=NBS,
    stage_a_epochs=STAGE_A_EPOCHS, stage_a_lr=STAGE_A_LR, stage_a_freeze=STAGE_A_FREEZE,
    stage_b_max_epochs=STAGE_B_MAX_EPOCHS, stage_b_lr=STAGE_B_LR, stage_b_freeze=STAGE_B_FREEZE,
    weight_decay=WEIGHT_DECAY, patience=EARLY_STOP_PATIENCE, save_period=SAVE_PERIOD,
    use_domain_balancing=USE_DOMAIN_BALANCING, balanced_wisenet_ratio=BALANCED_WISENET_RATIO,
    run_pilot=RUN_PILOT, resume=RESUME, val_conf=VAL_CONF, val_iou=VAL_IOU,
)
(OUT_DIR / "config.yaml").write_text(yaml.safe_dump(config_summary, sort_keys=False), encoding="utf-8")
print(json.dumps(env_info, indent=2, ensure_ascii=False))'''),

        ('code', '''# === TẠO DANH SÁCH TRAIN (NATURAL & BALANCED 60/40) VÀ 6 SUBSET VAL/TEST ===
subset_specs = build_subset_manifests(dataset_info["root"], OUT_DIR)
train_specs = build_train_manifests(
    dataset_info["root"], OUT_DIR, subset_specs["val_combined"]["txt"],
    balanced_wisenet_ratio=BALANCED_WISENET_RATIO, seed=SEED
)
speed_images, speed_txt_path, speed_txt_sha = select_speed_benchmark_images(
    dataset_info["root"], OUT_DIR, target_count=SPEED_BENCHMARK_IMAGES, seed=SEED
)

active_train_mode = "balanced" if USE_DOMAIN_BALANCING else "natural"
active_train_yaml = train_specs[active_train_mode]["yaml"]
print("Natural train :", train_specs["natural"])
print("Balanced train:", train_specs["balanced"])
print("Chế độ train đang chọn:", active_train_mode, "->", active_train_yaml)'''),

        ('code', '''# === (TÙY CHỌN) PILOT NGẮN TRÊN YOLOv8n SO SÁNH NATURAL vs BALANCED 60/40 TRÊN VALIDATION ===
if RUN_PILOT:
    print(f"Đang chạy Pilot ({PILOT_EPOCHS} epochs) trên yolov8n để so sánh Natural vs Balanced trên Validation...")
    pilot_report = {}
    for mode_name in ("natural", "balanced"):
        p_model = YOLO("yolov8n.pt")
        p_args = build_stage_train_args(
            "stage_b", train_specs[mode_name]["yaml"], OUT_DIR / "logs" / "pilot", f"pilot_{mode_name}",
            imgsz=IMGSZ, batch=DEFAULT_PHYSICAL_BATCH["yolov8n"], nbs=NBS, seed=SEED, device=DEVICE,
            amp=AMP, cos_lr=COS_LR, optimizer=OPTIMIZER, weight_decay=WEIGHT_DECAY,
            stage_b_epochs=PILOT_EPOCHS, stage_b_lr=1e-4, stage_b_freeze=0, patience=0, save_period=-1,
        )
        p_model.train(**p_args)
        best_p = OUT_DIR / "logs" / "pilot" / f"pilot_{mode_name}" / "weights" / "best.pt"
        ev_m = YOLO(str(best_p))
        res_mode = {}
        for sub_k in ("val_combined", "val_chirla", "val_wisenet"):
            m_res = ev_m.val(
                data=subset_specs[sub_k]["yaml"], split="val", imgsz=IMGSZ, batch=16,
                conf=VAL_CONF, iou=VAL_IOU, classes=[0], single_cls=False, half=False, augment=False,
                device=DEVICE, plots=False, verbose=False,
            )
            res_mode[sub_k] = round(float(m_res.box.map), 4)
        res_mode["val_macro_50_50"] = round((res_mode["val_chirla"] + res_mode["val_wisenet"]) / 2.0, 4)
        pilot_report[mode_name] = res_mode
        del p_model, ev_m
        gc.collect()
        torch.cuda.empty_cache()
    save(OUT_DIR / "evaluations" / "pilot_natural_vs_balanced.json", pilot_report)
    if USE_DRIVE:
        atomic_sync_file(OUT_DIR / "evaluations" / "pilot_natural_vs_balanced.json",
                         DRIVE_ROOT / "experiments" / "pilot_natural_vs_balanced.json")
    print("Kết quả Pilot (chỉ trên Validation):", json.dumps(pilot_report, indent=2, ensure_ascii=False))
else:
    print("RUN_PILOT=False — bỏ qua bước pilot, chạy thẳng với chế độ:", active_train_mode)'''),

        ('code', '''# === HUẤN LUYỆN HAI GIAI ĐOẠN (STAGE A -> STAGE B) VỚI TRUE RESUME, OOM RECOVERY & DRIVE SYNC ===
def inspect_freeze_effect(model_obj, freeze_n):
    total_p, frozen_p = 0, 0
    freeze_prefixes = tuple(f"model.{i}." for i in range(freeze_n))
    for name, p in model_obj.model.named_parameters():
        total_p += p.numel()
        if freeze_n > 0 and name.startswith(freeze_prefixes):
            frozen_p += p.numel()
    return dict(total_params=total_p, frozen_params=frozen_p, trainable_params=total_p - frozen_p,
                frozen_pct=round(frozen_p * 100.0 / max(1, total_p), 2))

def check_results_csv_for_nan(csv_path):
    p = Path(csv_path)
    if not p.is_file():
        return dict(epochs_logged=0, has_nan=False)
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    loss_cols = [c for c in df.columns if "loss" in c.lower()]
    has_nan = bool(df[loss_cols].isna().any().any() or np.isinf(df[loss_cols].to_numpy(dtype=float)).any()) if loss_cols else False
    return dict(epochs_logged=len(df), has_nan=has_nan)

def sync_stage_to_drive(model_name, stage_name, run_dir, meta_file):
    if not USE_DRIVE:
        return
    dst_stage = DRIVE_ROOT / model_name / stage_name
    dst_stage.mkdir(parents=True, exist_ok=True)
    for rel in ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml"):
        src_f = run_dir / rel
        if src_f.is_file():
            atomic_sync_file(src_f, dst_stage / rel)
    if meta_file.is_file():
        atomic_sync_file(meta_file, dst_stage / "stage_meta.json")

def restore_stage_from_drive(model_name, stage_name, run_dir, meta_file):
    if not USE_DRIVE:
        return
    src_stage = DRIVE_ROOT / model_name / stage_name
    if not src_stage.is_dir():
        return
    for rel in ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml"):
        sf = src_stage / rel
        df = run_dir / rel
        if sf.is_file() and not df.is_file():
            atomic_sync_file(sf, df)
    sm = src_stage / "stage_meta.json"
    if sm.is_file() and not meta_file.is_file():
        atomic_sync_file(sm, meta_file)

def run_stage_with_resume_and_oom(model_name, stage_name, init_weights, data_yaml, physical_batch):
    run_dir = OUT_DIR / "logs" / f"{model_name}_{stage_name}"
    meta_file = run_dir / "stage_meta.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    if RESUME:
        restore_stage_from_drive(model_name, stage_name, run_dir, meta_file)

    prior_meta = verify_resume_compatibility(meta_file, model_name, dataset_info["dataset_hash"], stage_name)
    if RESUME and prior_meta and prior_meta.get("status") == "COMPLETED" and (run_dir / "weights/best.pt").is_file():
        print(f"  [SKIP COMPLETED] {model_name} {stage_name} đã hoàn tất trước đó.")
        return run_dir, prior_meta

    batch = int(physical_batch)
    t0 = time.perf_counter()
    resumed_from_last = False
    last_pt = run_dir / "weights/last.pt"

    # Kiểm tra true same-stage resume từ last.pt (phải có optimizer state & epoch hợp lệ)
    if RESUME and prior_meta and prior_meta.get("status") == "RUNNING" and last_pt.is_file():
        ckpt = torch.load(str(last_pt), map_location="cpu", weights_only=False)
        if ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) >= 0:
            print(f"  [TRUE RESUME] Khôi phục {model_name} {stage_name} từ {last_pt} (epoch={ckpt.get('epoch')})...")
            resumed_from_last = True
        else:
            print(f"  [WARN] {last_pt} không chứa optimizer state đầy đủ; khởi chạy sạch {stage_name}.")

    while True:
        accum = effective_accumulation(batch, NBS)
        t_args = build_stage_train_args(
            stage_name, data_yaml, OUT_DIR / "logs", f"{model_name}_{stage_name}",
            imgsz=IMGSZ, batch=batch, nbs=NBS, seed=SEED, device=DEVICE, workers=2,
            amp=AMP, cos_lr=COS_LR, optimizer=OPTIMIZER, weight_decay=WEIGHT_DECAY,
            stage_a_epochs=STAGE_A_EPOCHS, stage_a_lr=STAGE_A_LR, stage_a_freeze=STAGE_A_FREEZE,
            stage_b_epochs=STAGE_B_MAX_EPOCHS, stage_b_lr=STAGE_B_LR, stage_b_freeze=STAGE_B_FREEZE,
            patience=EARLY_STOP_PATIENCE, save_period=SAVE_PERIOD,
        )
        run_id = fingerprint([model_name, stage_name, dataset_info["dataset_hash"], active_train_mode, SEED])[:16]
        stage_meta = dict(
            model=model_name, dataset_hash=dataset_info["dataset_hash"], stage=stage_name,
            seed=SEED, optimizer=OPTIMIZER, physical_batch=batch, nbs=NBS, accumulate=accum,
            hyperparameters=t_args, ultralytics_version=env_info["ultralytics"],
            run_id=run_id, status="RUNNING", resumed_from_last=resumed_from_last,
            note="Stage B khởi tạo optimizer/scheduler mới từ checkpoint Stage A (không phải resume cùng optimizer)." if stage_name == "stage_b" and not resumed_from_last else "",
        )
        save(meta_file, stage_meta)

        try:
            model = YOLO(str(last_pt) if resumed_from_last else str(init_weights))
            if not resumed_from_last:
                frz_info = inspect_freeze_effect(model, t_args["freeze"])
                stage_meta["freeze_inspection"] = frz_info
                print(f"  [{model_name} {stage_name}] batch={batch}, accum={accum}x (eff={batch*accum}), freeze={t_args['freeze']} -> {frz_info}")

            def _on_fit_epoch_end(trainer):
                if (trainer.epoch + 1) % max(1, SAVE_PERIOD) == 0:
                    sync_stage_to_drive(model_name, stage_name, run_dir, meta_file)

            model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
            if resumed_from_last:
                model.train(resume=True)
            else:
                model.train(**t_args)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch > 1:
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                resumed_from_last = False
                print(f"  [OOM RECOVERY] Giảm physical batch xuống {batch} (giữ nguyên imgsz={IMGSZ}, nbs={NBS})...")
            else:
                raise
        finally:
            if "model" in locals():
                del model
            gc.collect()
            torch.cuda.empty_cache()

    nan_check = check_results_csv_for_nan(run_dir / "results.csv")
    if nan_check["has_nan"]:
        raise RuntimeError(f"FAIL: Phát hiện NaN/Inf loss trong {run_dir / 'results.csv'}!")

    stage_meta.update(
        status="COMPLETED",
        epochs_logged=nan_check["epochs_logged"],
        duration_seconds=round(time.perf_counter() - t0, 2),
        best_pt_sha256=digest(run_dir / "weights/best.pt") if (run_dir / "weights/best.pt").is_file() else None,
        last_pt_sha256=digest(run_dir / "weights/last.pt") if (run_dir / "weights/last.pt").is_file() else None,
    )
    save(meta_file, stage_meta)
    sync_stage_to_drive(model_name, stage_name, run_dir, meta_file)
    return run_dir, stage_meta

stage_records = {}
for m_name in SELECT_MODELS:
    print(f"\\n==================== FINE-TUNE {m_name.upper()} ====================")
    base_pt = WEIGHTS_CACHE / f"{m_name}.pt"
    if not base_pt.is_file():
        tmp = YOLO(f"{m_name}.pt")
        src_p = Path(tmp.ckpt_path) if getattr(tmp, "ckpt_path", None) else Path(f"{m_name}.pt")
        if src_p.is_file() and src_p.resolve() != base_pt.resolve():
            shutil.copy2(src_p, base_pt)
        del tmp
        gc.collect()

    p_batch = DEFAULT_PHYSICAL_BATCH[m_name]
    dir_a, meta_a = run_stage_with_resume_and_oom(m_name, "stage_a", base_pt, active_train_yaml, p_batch)
    stage_a_ckpt = dir_a / "weights/best.pt" if (dir_a / "weights/best.pt").is_file() else dir_a / "weights/last.pt"
    dir_b, meta_b = run_stage_with_resume_and_oom(m_name, "stage_b", stage_a_ckpt, active_train_yaml, p_batch)
    stage_records[m_name] = dict(dir_a=dir_a, meta_a=meta_a, dir_b=dir_b, meta_b=meta_b)'''),

        ('code', '''# === ĐÁNH GIÁ CHECKPOINT ỨNG VIÊN TRÊN MULTI-DOMAIN VALIDATION & CHỌN BEST CHECKPOINT ===
# Tuyệt đối chỉ dùng Validation (combined + chirla + wisenet), KHÔNG dùng Test!
selected_checkpoints = {}

for m_name in SELECT_MODELS:
    w_dir = stage_records[m_name]["dir_b"] / "weights"
    candidates = []
    for fixed in ("best.pt", "last.pt"):
        if (w_dir / fixed).is_file():
            candidates.append(w_dir / fixed)
    # Bổ sung tối đa 3 periodic epoch*.pt gần nhất nếu có
    epoch_ckpts = sorted(w_dir.glob("epoch*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)[:3]
    for ep in epoch_ckpts:
        if ep not in candidates:
            candidates.append(ep)

    cand_evals = []
    print(f"\\n[CHECKPOINT SELECTION] {m_name.upper()} — đánh giá {len(candidates)} ứng viên trên Validation...")
    for ckpt_p in candidates:
        ev_m = YOLO(str(ckpt_p))
        scores = {}
        for sub_k in ("val_combined", "val_chirla", "val_wisenet"):
            res = ev_m.val(
                data=subset_specs[sub_k]["yaml"], split="val", imgsz=IMGSZ, batch=8,
                conf=VAL_CONF, iou=VAL_IOU, classes=[0], single_cls=False, half=False, augment=False,
                device=DEVICE, workers=2, plots=False, save_json=False, verbose=False,
            )
            scores[f"{sub_k}_map50_95"] = round(float(res.box.map), 6)
            scores[f"{sub_k}_map50"] = round(float(res.box.map50), 6)
        cand_evals.append(dict(
            checkpoint_name=ckpt_p.name,
            checkpoint_path=str(ckpt_p),
            checkpoint_sha256=digest(ckpt_p),
            **scores,
        ))
        del ev_m
        gc.collect()
        torch.cuda.empty_cache()

    base_ch_val = BASELINE_V1_REFERENCE["val"].get(m_name, {}).get("chirla")
    winner, all_scored = select_best_checkpoint_by_val(cand_evals, baseline_chirla_val=base_ch_val)
    save(OUT_DIR / "evaluations" / f"{m_name}_checkpoint_selection.json", dict(winner=winner, candidates=all_scored))

    # Sao chép an toàn checkpoint được chọn vào OUT_DIR/models/<m>/best.pt và Drive
    final_best = OUT_DIR / "models" / m_name / "best.pt"
    final_last = OUT_DIR / "models" / m_name / "last.pt"
    atomic_sync_file(winner["checkpoint_path"], final_best)
    if (w_dir / "last.pt").is_file():
        atomic_sync_file(w_dir / "last.pt", final_last)
    if USE_DRIVE:
        atomic_sync_file(final_best, DRIVE_ROOT / m_name / "best.pt")
        if final_last.is_file():
            atomic_sync_file(final_last, DRIVE_ROOT / m_name / "last.pt")
        atomic_sync_file(OUT_DIR / "evaluations" / f"{m_name}_checkpoint_selection.json",
                         DRIVE_ROOT / m_name / "checkpoint_selection.json")

    selected_checkpoints[m_name] = winner | dict(final_best_path=str(final_best))
    print(
        f"  -> CHỌN {winner['checkpoint_name']} | score={winner['selection_score']:.4f} "
        f"(val_comb={winner['val_combined_map50_95']:.4f}, val_ch={winner['val_chirla_map50_95']:.4f}, "
        f"val_wi={winner['val_wisenet_map50_95']:.4f}, warn_chirla_drop={winner['chirla_drop_warning']})"
    )'''),

        ('code', '''# === ĐÁNH GIÁ TEST CUỐI CÙNG & SPEED BENCHMARK (CÙNG PROTOCOL FP32 VỚI BASELINE NB02) ===
ft_test_rows = []
ft_speed_rows = []
completed_models = set()

bench_imgs_bgr = [cv2.imread(p) for p in speed_images]
assert all(im is not None for im in bench_imgs_bgr), "Có ảnh benchmark không đọc được!"

for m_name in SELECT_MODELS:
    best_p = selected_checkpoints[m_name]["final_best_path"]
    print(f"\\n[FINAL TEST] {m_name.upper()} ({best_p}) — FP32, imgsz={IMGSZ}, conf={VAL_CONF}, iou={VAL_IOU}...")
    model = YOLO(best_p)
    for src in ("combined", "chirla", "wisenet"):
        sub_k = f"test_{src}"
        spec = subset_specs[sub_k]
        torch.cuda.reset_peak_memory_stats(DEVICE)
        res = model.val(
            data=spec["yaml"], split="val", imgsz=IMGSZ, batch=8,
            conf=VAL_CONF, iou=VAL_IOU, classes=[0], single_cls=False, half=False, augment=False,
            device=DEVICE, workers=2, plots=False, save_json=False, verbose=False,
        )
        prec, rec = float(res.box.mp), float(res.box.mr)
        row = dict(
            model=m_name, split="test", source=src, images=spec["images"], gt_boxes=spec["gt_boxes"],
            precision=round(prec, 6), recall=round(rec, 6), f1=round(compute_f1(prec, rec), 6),
            map50=round(float(res.box.map50), 6), map50_95=round(float(res.box.map), 6),
            inference_ms=round(float(res.speed.get("inference", 0.0)), 3),
            val_peak_vram_mb=round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2), 2),
        )
        ft_test_rows.append(row)
        print(f"  test/{src:8s}: P={prec:.4f} R={rec:.4f} mAP50={row['map50']:.4f} mAP50-95={row['map50_95']:.4f}")

    # Fair speed benchmark (batch=1, FP32, 200 ảnh cố định)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for im in bench_imgs_bgr[:min(SPEED_WARMUP, len(bench_imgs_bgr))]:
        _ = model.predict(im, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[0], half=False, device=DEVICE, verbose=False)
    torch.cuda.synchronize(DEVICE)
    e2e_ms = []
    for im in bench_imgs_bgr:
        torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        _ = model.predict(im, imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[0], half=False, device=DEVICE, verbose=False)
        torch.cuda.synchronize(DEVICE)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(e2e_ms, dtype=float)
    ft_speed_rows.append(dict(
        model=m_name, gpu=gpu_name, imgsz=IMGSZ, batch=1, precision="FP32", n_images=len(bench_imgs_bgr),
        e2e_mean_ms=round(float(np.mean(arr)), 3), e2e_median_ms=round(float(np.median(arr)), 3),
        e2e_p95_ms=round(float(np.percentile(arr, 95)), 3), e2e_fps=round(1000.0 / float(np.mean(arr)), 2),
        peak_vram_mb=round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2), 2),
    ))
    completed_models.add(m_name)
    del model
    gc.collect()
    torch.cuda.empty_cache()

save(OUT_DIR / "evaluations" / "final_test_results.json", dict(test_rows=ft_test_rows, speed_rows=ft_speed_rows))'''),

        ('code', '''# === SO SÁNH BEFORE/AFTER, BIỂU ĐỒ HUẤN LUYỆN & XUẤT CSV ===
baseline_ref_test = BASELINE_V1_REFERENCE["test"]
if BASELINE_RESULTS_JSON and Path(BASELINE_RESULTS_JSON).is_file():
    b_data = read_json(Path(BASELINE_RESULTS_JSON))
    loaded_ref = {}
    for r in b_data.get("eval_rows", []):
        if r.get("split") == "test":
            m_short = r["model"].replace(".pt", "")
            loaded_ref.setdefault(m_short, {})[r["source"]] = r.get("map50_95")
            if r["source"] == "combined":
                loaded_ref[m_short].update(map50=r.get("map50"), precision=r.get("precision"), recall=r.get("recall"))
    for m_short, d in loaded_ref.items():
        if "chirla" in d and "wisenet" in d:
            d["macro_50_50"] = round((d["chirla"] + d["wisenet"]) / 2.0, 6)
    if loaded_ref:
        baseline_ref_test = loaded_ref

before_after_rows, domain_rows = compute_before_after_comparison(ft_test_rows, baseline_ref_test)
pd.DataFrame(before_after_rows).to_csv(OUT_DIR / "before_after_comparison.csv", index=False)
pd.DataFrame(domain_rows).to_csv(OUT_DIR / "domain_comparison.csv", index=False)

by_test = {(r["model"], r["source"]): r for r in ft_test_rows}
by_spd = {r["model"]: r for r in ft_speed_rows}
model_summaries = []
for m_name in SELECT_MODELS:
    ma, mb = stage_records[m_name]["meta_a"], stage_records[m_name]["meta_b"]
    sel = selected_checkpoints[m_name]
    model_summaries.append(dict(
        model=m_name,
        stage_completed="Stage A + Stage B",
        physical_batch=mb.get("physical_batch"),
        accumulate=mb.get("accumulate"),
        stage_b_epochs_ran=mb.get("epochs_logged"),
        best_val_selection_score=sel.get("selection_score"),
        test_combined_map50_95=by_test.get((m_name, "combined"), {}).get("map50_95"),
        test_chirla_map50_95=by_test.get((m_name, "chirla"), {}).get("map50_95"),
        test_wisenet_map50_95=by_test.get((m_name, "wisenet"), {}).get("map50_95"),
        e2e_fps=by_spd.get(m_name, {}).get("e2e_fps"),
        peak_vram_mb=by_spd.get(m_name, {}).get("peak_vram_mb"),
        duration_minutes=round((ma.get("duration_seconds", 0) + mb.get("duration_seconds", 0)) / 60.0, 2),
        selected_checkpoint=sel.get("final_best_path"),
    ))
pd.DataFrame(model_summaries).to_csv(OUT_DIR / "finetune_summary.csv", index=False)

print("\\n=== BẢNG SO SÁNH TRƯỚC / SAU FINE-TUNING (TEST COMBINED) ===")
display(pd.DataFrame(before_after_rows))
print("\\n=== BẢNG SO SÁNH THEO DOMAIN (CHIRLA vs WISENET) ===")
display(pd.DataFrame(domain_rows))

# Vẽ training curves (Stage B) cho từng model & biểu đồ Before/After
fig_dir = OUT_DIR / "figures"
for m_name in SELECT_MODELS:
    csv_b = stage_records[m_name]["dir_b"] / "results.csv"
    if not csv_b.is_file():
        continue
    df = pd.read_csv(csv_b)
    df.columns = [c.strip() for c in df.columns]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ep = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)
    for col in ("train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss"):
        if col in df.columns:
            axes[0].plot(ep, df[col], label=col)
    axes[0].set_title(f"{m_name.upper()} — Losses (Stage B)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    for col in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
        if col in df.columns:
            axes[1].plot(ep, df[col], label=col.replace("metrics/", ""))
    axes[1].set_title(f"{m_name.upper()} — Val Metrics (Stage B)"); axes[1].set_ylim(0, 1.0); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    for col in ("lr/pg0", "lr/pg1"):
        if col in df.columns:
            axes[2].plot(ep, df[col], label=col)
    axes[2].set_title(f"{m_name.upper()} — Learning Rate"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / f"{m_name}_stage_b_curves.png", dpi=150); plt.close()

if domain_rows:
    labels = [r["model"] for r in domain_rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x - 0.18, [r["chirla_before"] or 0 for r in domain_rows], 0.35, label="Baseline", color="#94A3B8")
    axes[0].bar(x + 0.18, [r["chirla_after"] or 0 for r in domain_rows], 0.35, label="Fine-tuned", color="#2563EB")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels); axes[0].set_ylim(0, 1.0)
    axes[0].set_title("CHIRLA Test mAP50-95 (Before vs After)"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x - 0.18, [r["wisenet_before"] or 0 for r in domain_rows], 0.35, label="Baseline", color="#94A3B8")
    axes[1].bar(x + 0.18, [r["wisenet_after"] or 0 for r in domain_rows], 0.35, label="Fine-tuned", color="#D97706")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels); axes[1].set_ylim(0, 1.0)
    axes[1].set_title("WiseNET Test mAP50-95 (Before vs After)"); axes[1].legend(); axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "before_after_domain_comparison.png", dpi=150); plt.close()'''),

        ('code', '''# === PHÂN TÍCH LỖI TRỰC QUAN: GT vs COCO BASELINE vs FINE-TUNED (VIS_CONF=0.25) ===
def _load_gt(img_path, w, h):
    parts = list(Path(img_path).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    lb = Path(*parts).with_suffix(".txt")
    out = []
    if lb.is_file():
        for ln in lb.read_text(encoding="utf-8").splitlines():
            sp = ln.split()
            if len(sp) == 5 and sp[0] == "0":
                xc, yc, bw, bh = map(float, sp[1:])
                out.append((int((xc - bw/2)*w), int((yc - bh/2)*h), int((xc + bw/2)*w), int((yc + bh/2)*h)))
    return out

def _panel(img_bgr, boxes, color, title):
    c = img_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        cv2.rectangle(c, (x1, y1), (x2, y2), color, 2)
        if len(b) >= 5:
            cv2.putText(c, f"{b[4]:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    sc = 480 / c.shape[1]
    rs = cv2.resize(c, (480, max(1, int(c.shape[0] * sc))), interpolation=cv2.INTER_AREA)
    hd = np.zeros((30, 480, 3), dtype=np.uint8)
    cv2.putText(hd, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return np.vstack([hd, rs])

root_p = Path(dataset_info["root"])
test_meta = [json.loads(ln) for ln in (root_p / "metadata/samples.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(ln)["split"] == "test"]
vis_samples = []
for src in ("chirla", "wisenet"):
    pool = [r for r in test_meta if r["source"] == src]
    for tag, cand in [
        ("small", sorted([r for r in pool if r.get("min_area", 1.0) < 0.01], key=lambda x: x["min_area"])),
        ("crowded", sorted(pool, key=lambda x: (-x["bbox_count"], x["image"]))),
        ("edge", sorted([r for r in pool if r.get("clipped")], key=lambda x: x["image"])),
    ]:
        for c in cand:
            if c["image"] not in {x[1]["image"] for x in vis_samples}:
                vis_samples.append((f"{src}_{tag}", c))
                break

for m_name in SELECT_MODELS:
    base_m = YOLO(str(WEIGHTS_CACHE / f"{m_name}.pt"))
    ft_m = YOLO(selected_checkpoints[m_name]["final_best_path"])
    for idx, (tag, rec) in enumerate(vis_samples):
        im_p = root_p / rec["image"]
        img = cv2.imread(str(im_p))
        h, w = img.shape[:2]
        gt = _load_gt(im_p, w, h)
        rb = base_m.predict(str(im_p), imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[0], half=False, device=DEVICE, verbose=False)[0]
        rf = ft_m.predict(str(im_p), imgsz=IMGSZ, conf=VIS_CONF, iou=VAL_IOU, classes=[0], half=False, device=DEVICE, verbose=False)[0]
        pb = [(a, b, c, d, float(cf)) for (a, b, c, d), cf in zip(rb.boxes.xyxy.cpu().numpy(), rb.boxes.conf.cpu().numpy())] if rb.boxes is not None and len(rb.boxes) else []
        pf = [(a, b, c, d, float(cf)) for (a, b, c, d), cf in zip(rf.boxes.xyxy.cpu().numpy(), rf.boxes.conf.cpu().numpy())] if rf.boxes is not None and len(rf.boxes) else []
        row_img = np.hstack([
            _panel(img, gt, (0, 220, 0), f"GT ({len(gt)}) | {tag}"),
            _panel(img, pb, (0, 165, 255), f"{m_name.upper()} Baseline ({len(pb)})"),
            _panel(img, pf, (255, 100, 0), f"{m_name.upper()} Fine-tuned ({len(pf)})"),
        ])
        cv2.imwrite(str(OUT_DIR / "figures/qualitative" / f"{m_name}_{idx+1:02d}_{tag}.png"), row_img)
    del base_m, ft_m
    gc.collect()
    torch.cuda.empty_cache()
print("Đã xuất ảnh đối chiếu GT vs Baseline vs Fine-tuned tại:", OUT_DIR / "figures/qualitative")'''),

        ('code', '''# === XUẤT FINETUNE_REPORT.md, experiment_manifest.json, ĐỒNG BỘ DRIVE & TRẠNG THÁI CUỐI ===
overall_status = determine_finetune_status(SELECT_MODELS, completed_models)
report_md = format_finetune_report_markdown(
    dataset_info=dataset_info, env_info=env_info, config_summary=config_summary,
    model_summaries=model_summaries, before_after_rows=before_after_rows,
    domain_rows=domain_rows, overall_status=overall_status,
)
(OUT_DIR / "FINETUNE_REPORT.md").write_text(report_md, encoding="utf-8")

exp_manifest = dict(
    status=overall_status,
    dataset_hash=dataset_info["dataset_hash"],
    code_id=CODE_ID,
    active_train_mode=active_train_mode,
    select_models=SELECT_MODELS,
    completed_models=sorted(completed_models),
    selected_checkpoints=selected_checkpoints,
    drive_root=str(DRIVE_ROOT) if USE_DRIVE else None,
)
save(OUT_DIR / "experiment_manifest.json", exp_manifest)

if USE_DRIVE:
    for fname in ("FINETUNE_REPORT.md", "finetune_summary.csv", "before_after_comparison.csv",
                  "domain_comparison.csv", "experiment_manifest.json", "environment.json", "config.yaml"):
        if (OUT_DIR / fname).is_file():
            atomic_sync_file(OUT_DIR / fname, DRIVE_ROOT / "reports" / fname)
    shutil.copytree(OUT_DIR / "figures", DRIVE_ROOT / "reports" / "figures", dirs_exist_ok=True)
    shutil.copytree(OUT_DIR / "evaluations", DRIVE_ROOT / "experiments" / "evaluations", dirs_exist_ok=True)

print("=" * 72)
print(f"FINE-TUNE STATUS : {overall_status}")
print(f"Dataset hash     : {dataset_info['dataset_hash']}")
print(f"Models completed : {sorted(completed_models)} / {MODELS}")
print(f"Report (Colab)   : {OUT_DIR / 'FINETUNE_REPORT.md'}")
if USE_DRIVE:
    print(f"Drive backup     : {DRIVE_ROOT}")
print("=" * 72)'''),
    ]

    cells = []
    for idx, (kind, text) in enumerate(content):
        cell = nb.v4.new_code_cell(text) if kind == 'code' else nb.v4.new_markdown_cell(text)
        cell.id = f'cw-ft-{idx:02d}'
        if kind == 'code':
            compile(text, cell.id, 'exec')
        cells.append(cell)
    notebook = nb.v4.new_notebook(
        cells=cells,
        metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    )
    nb.validate(notebook)
    nb.write(notebook, ROOT / 'notebooks/03_Finetune_YOLOv8_NMX_Colab.ipynb')


if __name__ == '__main__':
    generate()
