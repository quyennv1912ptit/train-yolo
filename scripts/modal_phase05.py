"""Modal.com Cloud-Native Phase 05 — OFFICIAL SCOPE: 2 Models (FT-M, FT-X) x 2 Precisions (FP16, INT8) = 4 TensorRT Engines.

Compared against the 6 PyTorch FP32 baselines from Phase 04 (B-N, FT-N, B-M, FT-M, B-X, FT-X) -> 10 configurations total.
No B-X export, no TensorRT FP32 export, no YOLOv8n export.

Usage (from F:\\train_yolo):
    modal deploy scripts/modal_phase05.py
    modal run --detach scripts/modal_phase05.py --mode full
"""
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")
APP_NAME = "chirla-wisenet-v2-phase05-trt"

app = modal.App(APP_NAME)

DATA_VOL = modal.Volume.from_name("chirla-wisenet-v2-data", create_if_missing=False)
RUNS_VOL = modal.Volume.from_name("chirla-wisenet-v2-runs", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.3.0",
        "onnx>=1.16.0",
        "onnxslim>=0.1.31",
        "onnxruntime-gpu",
        "nvidia-modelopt[onnx]>=0.44",
        "tensorrt",
        "pyyaml>=6.0",
        "matplotlib>=3.8",
        "pandas>=2.2",
        "opencv-python-headless>=4.10",
    )
    .add_local_dir(str(ROOT / "src/chirla_wisenet"), remote_path="/root/src/chirla_wisenet")
)

EXPECTED_DATASET_HASH = "e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704"
OUT_ROOT = Path("/runs/phase05_quantization")
PHASE04_ROOT = Path("/runs/phase04_final_evaluation")


def _import_helpers():
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")
    from chirla_wisenet import baseline, core, phase04, phase05
    return core, baseline, phase04, phase05


def _now_iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _inspect_trt_engine_metadata(engine_path: Path):
    meta = dict(engine_path=str(engine_path), engine_mb=round(engine_path.stat().st_size / (1024 ** 2), 3))
    try:
        import json
        import struct
        import tensorrt as trt

        meta["tensorrt_version"] = trt.__version__
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        raw = engine_path.read_bytes()
        engine = runtime.deserialize_cuda_engine(raw)
        if engine is None and len(raw) > 8:
            meta_len = struct.unpack("<I", raw[:4])[0]
            if 0 < meta_len < 1_000_000 and len(raw) > 4 + meta_len:
                try:
                    meta["ultralytics_header"] = json.loads(raw[4:4 + meta_len].decode("utf-8", errors="ignore"))
                except Exception:
                    pass
                engine = runtime.deserialize_cuda_engine(raw[4 + meta_len:])
        if engine is not None:
            io_tensors = []
            for idx in range(engine.num_io_tensors):
                tname = engine.get_tensor_name(idx)
                io_tensors.append(dict(
                    name=tname,
                    mode=str(engine.get_tensor_mode(tname)),
                    dtype=str(engine.get_tensor_dtype(tname)),
                    shape=list(engine.get_tensor_shape(tname)),
                ))
            meta["io_tensors"] = io_tensors
            meta["num_layers"] = int(engine.num_layers)
            meta["device_memory_mb"] = round(getattr(engine, "device_memory_size_v2", getattr(engine, "device_memory_size", 0)) / (1024 ** 2), 2)
    except Exception as exc:
        meta["inspect_warning"] = f"{type(exc).__name__}: {exc}"
    return meta


def _export_one_trt_engine(model_pt: Path, target_engine: Path, target_onnx: Path, precision: str, cal_yaml: Path, workspace_gb: int = 4):
    """Export ONLY trt_fp16 or trt_int8 (no trt_fp32)."""
    import shutil
    import time
    from ultralytics import YOLO

    if precision not in ("trt_fp16", "trt_int8"):
        raise ValueError(f"Precision không thuộc phạm vi 4 engines: {precision}")

    t0 = time.perf_counter()
    work_dir = target_engine.parent / f"_work_{precision}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = work_dir / f"{model_pt.stem}_{precision}.pt"
    shutil.copy2(model_pt, tmp_pt)

    model = YOLO(str(tmp_pt))
    export_kwargs = dict(
        format="engine",
        imgsz=640,
        batch=1,
        device=0,
        workspace=workspace_gb,
        simplify=True,
        nms=False,
        verbose=False,
    )
    if precision == "trt_fp16":
        export_kwargs["half"] = True
        export_kwargs["int8"] = False
    else:
        # Stage the 800 calibration images onto local container NVMe (/tmp) to avoid slow remote volume I/O during ModelOpt INT8 calibration
        local_cal_dir = Path("/tmp/p05_cal_local")
        local_img_dir = local_cal_dir / "images"
        local_lbl_dir = local_cal_dir / "labels"
        local_cal_yaml = local_cal_dir / "cal_local.yaml"
        if not local_cal_yaml.is_file():
            import yaml as _yaml
            local_img_dir.mkdir(parents=True, exist_ok=True)
            local_lbl_dir.mkdir(parents=True, exist_ok=True)
            cal_cfg = _yaml.safe_load(cal_yaml.read_text(encoding="utf-8"))
            src_imgs = Path(cal_cfg["val"]).read_text(encoding="utf-8").splitlines()
            staged = []
            for p_str in src_imgs:
                sp = Path(p_str)
                dst_im = local_img_dir / sp.name
                if not dst_im.is_file():
                    shutil.copy2(sp, dst_im)
                # Copy matching label if present
                lbl_src = Path(str(sp).replace("/images/", "/labels/")).with_suffix(".txt")
                if lbl_src.is_file():
                    dst_lb = local_lbl_dir / lbl_src.name
                    if not dst_lb.is_file():
                        shutil.copy2(lbl_src, dst_lb)
                staged.append(str(dst_im))
            local_txt = local_cal_dir / "cal_local.txt"
            local_txt.write_text("\n".join(staged) + "\n", encoding="utf-8")
            local_cal_yaml.write_text(
                _yaml.safe_dump({"path": str(local_cal_dir), "train": str(local_txt), "val": str(local_txt), "names": {0: "person"}}, sort_keys=False),
                encoding="utf-8",
            )
            print(f"[STAGED LOCAL CAL] {len(staged)} images copied to /tmp/p05_cal_local")
        export_kwargs["half"] = False
        export_kwargs["int8"] = True
        export_kwargs["data"] = str(local_cal_yaml)
        export_kwargs["fraction"] = 1.0

    exported = Path(model.export(**export_kwargs))
    if not exported.is_file():
        raise RuntimeError(f"Export thất bại: không tìm thấy engine tại {exported}")

    target_engine.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, target_engine)
    gen_onnx = tmp_pt.with_suffix(".onnx")
    if gen_onnx.is_file() and not target_onnx.is_file():
        shutil.copy2(gen_onnx, target_onnx)

    shutil.rmtree(work_dir, ignore_errors=True)
    return dict(
        engine_path=str(target_engine),
        onnx_path=str(target_onnx) if target_onnx.is_file() else None,
        export_seconds=round(time.perf_counter() - t0, 2),
        export_kwargs=export_kwargs,
    )


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def task_preflight_and_calibration_cpu(run_id: str, cal_per_source: int = 400, seed: int = 42):
    """CPU Task 01 + 02: verify Dataset V2, verify ONLY 2 checkpoints (FT-M, FT-X), reuse 800-image TRAIN calibration."""
    core, _, _, phase05 = _import_helpers()
    DATA_VOL.reload()
    RUNS_VOL.reload()

    t0_iso = _now_iso()
    for sub in ("calibration", "engines", "evaluations", "benchmarks", "diagnostics", "figures", "reports", "logs", "status"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    prep = core.read_json(Path("/data/prepared/prepared_manifest.json"))
    dataset_info = prep["dataset_info"]
    if dataset_info.get("dataset_hash") != EXPECTED_DATASET_HASH:
        raise RuntimeError(f"BLOCKED: dataset_hash không khớp: {dataset_info.get('dataset_hash')}")
    core.save(OUT_ROOT / "dataset_info.json", dataset_info)

    # Verify Phase 04 6-model FP32 baseline CSV exists on Volume
    p04_csv = PHASE04_ROOT / "six_model_comparison.csv"
    if not p04_csv.is_file():
        raise RuntimeError(f"BLOCKED: Thiếu bảng baseline Phase 04 tại {p04_csv}")

    # Verify ONLY 2 checkpoints: FT-M & FT-X
    ckpts = {}
    for spec in phase05.PHASE05_MODELS:
        mid = spec["id"]
        p = Path("/runs") / spec["rel_path"]
        if not p.is_file():
            raise RuntimeError(f"BLOCKED: Thiếu checkpoint {mid} tại {p}")
        ckpts[mid] = dict(
            model_id=mid, family=spec["family"], type=spec["type"],
            expected_nc=spec["expected_nc"], path=str(p),
            sha256=core.digest(p), size_mb=round(p.stat().st_size / (1024 ** 2), 3),
        )
    core.save(OUT_ROOT / "checkpoint_manifest.json", dict(
        status="PASS", run_id=run_id, scope="2models_4engines_10configs", checkpoints=ckpts,
    ))

    # Reuse verified 800-image TRAIN-only calibration manifest (400 CHIRLA + 400 WiseNET, seed=42)
    cal_dir = OUT_ROOT / "calibration"
    cal_manifest_p = cal_dir / "calibration_manifest.json"
    cal_manifest = None
    if cal_manifest_p.is_file():
        old = core.read_json(cal_manifest_p)
        if (
            old.get("status") == "PASS"
            and old.get("dataset_hash") == EXPECTED_DATASET_HASH
            and old.get("seed") == seed
            and old.get("per_source_target") == cal_per_source
            and old.get("source_split") == "train_only"
            and Path(old.get("calibration_yaml", "")).is_file()
        ):
            cal_manifest = old
            print(f"[REUSE CALIBRATION] {old['total_images']} TRAIN images ({old['by_source']})")

    if cal_manifest is None:
        cal_manifest = phase05.build_calibration_manifest(
            dataset_info["root"], cal_dir, EXPECTED_DATASET_HASH,
            per_source_target=cal_per_source, seed=seed, compute_checksums=True,
        )

    out = dict(
        status="PASS", run_id=run_id, scope="2models_4engines_10configs",
        started_at=t0_iso, ended_at=_now_iso(), dataset_hash=EXPECTED_DATASET_HASH,
        checkpoints=ckpts, calibration_total=cal_manifest["total_images"],
        calibration_by_source=cal_manifest["by_source"],
        calibration_config_hash=cal_manifest["calibration_config_hash"],
    )
    core.save(OUT_ROOT / "status/task01_02_preflight_cal.json", out)
    RUNS_VOL.commit()
    return out


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=4,
    memory=16384,
    timeout=7200,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def task_gpu_export_model(run_id: str, model_id: str, resume: bool = True):
    """GPU NVIDIA L4: export ONLY trt_fp16 & trt_int8 for FT-M or FT-X (never B-X, never trt_fp32)."""
    import gc
    import platform
    import cv2
    import numpy as np
    import tensorrt as trt
    import torch
    import ultralytics
    from ultralytics import YOLO

    core, _, _, phase05 = _import_helpers()
    DATA_VOL.reload()
    RUNS_VOL.reload()

    if model_id not in phase05.ALLOWED_MODEL_IDS:
        raise RuntimeError(f"BLOCKED: Model {model_id} ngoài phạm vi chính thức {phase05.ALLOWED_MODEL_IDS}")
    if not torch.cuda.is_available():
        raise RuntimeError("BLOCKED: Không phát hiện GPU CUDA trên Modal.")

    gpu_name = torch.cuda.get_device_name(0)
    env_info = dict(
        runtime="Modal", python=platform.python_version(), platform=platform.platform(),
        torch=torch.__version__, cuda_version=torch.version.cuda, tensorrt=trt.__version__,
        gpu_name=gpu_name, gpu_vram_gb=round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        ultralytics=ultralytics.__version__, cv2=cv2.__version__, numpy=np.__version__,
    )
    core.save(OUT_ROOT / "environment.json", env_info)

    ckpt_info = core.read_json(OUT_ROOT / "checkpoint_manifest.json")["checkpoints"][model_id]
    ckpt_p = Path(ckpt_info["path"])
    cal_man = core.read_json(OUT_ROOT / "calibration/calibration_manifest.json")
    cal_yaml = Path(cal_man["calibration_yaml"])

    prep = core.read_json(Path("/data/prepared/prepared_manifest.json"))
    sample_imgs = (
        Path(prep["subset_specs"]["val_chirla"]["txt"]).read_text(encoding="utf-8").splitlines()[:2]
        + Path(prep["subset_specs"]["val_wisenet"]["txt"]).read_text(encoding="utf-8").splitlines()[:2]
    )

    pt_m = YOLO(str(ckpt_p))
    nc = len(pt_m.names)
    c0 = pt_m.names.get(0) if isinstance(pt_m.names, dict) else pt_m.names[0]
    if c0 != "person" or nc != ckpt_info["expected_nc"]:
        raise RuntimeError(f"BLOCKED: {model_id} class0={c0}, nc={nc} != {ckpt_info['expected_nc']}")
    del pt_m
    gc.collect()
    torch.cuda.empty_cache()

    results = {}
    for prec in phase05.TRT_PRECISIONS:
        eng_p = OUT_ROOT / phase05.engine_rel_path(model_id, prec)
        onnx_p = OUT_ROOT / phase05.onnx_rel_path(model_id)
        meta_p = OUT_ROOT / "engines" / model_id / f"{prec}_meta.json"
        ckey = phase05.phase05_cache_key(
            EXPECTED_DATASET_HASH, model_id, ckpt_info["sha256"], prec, "export",
            dict(imgsz=640, batch=1, cal_hash=cal_man["calibration_config_hash"] if prec == "trt_int8" else None),
            gpu_name, trt.__version__, ultralytics.__version__,
        )
        cached = phase05.load_phase05_cache(meta_p, ckey) if resume else None
        if cached is not None and eng_p.is_file():
            print(f"[CACHE HIT EXPORT] {model_id} {prec}")
            results[prec] = cached
            continue

        t0_iso = _now_iso()
        try:
            exp_info = _export_one_trt_engine(ckpt_p, eng_p, onnx_p, prec, cal_yaml)
            trt_meta = _inspect_trt_engine_metadata(eng_p)

            eng_m = YOLO(str(eng_p), task="detect")
            preds = eng_m.predict(sample_imgs, imgsz=640, conf=0.25, iou=0.7, classes=[0], device=0, verbose=False)
            n_boxes = 0
            for r in preds:
                if r.boxes is not None and len(r.boxes) > 0:
                    xyxy = r.boxes.xyxy.detach().cpu().numpy()
                    confs = r.boxes.conf.detach().cpu().numpy()
                    cls_arr = r.boxes.cls.detach().cpu().numpy()
                    if not (np.isfinite(xyxy).all() and np.isfinite(confs).all()):
                        raise RuntimeError(f"Non-finite output in {model_id} {prec}")
                    if int((cls_arr != 0).sum()) != 0:
                        raise RuntimeError(f"Non-person class leaked in {model_id} {prec}")
                    n_boxes += len(r.boxes)
            del eng_m
            gc.collect()
            torch.cuda.empty_cache()

            rec = dict(
                status="PASS", run_id=run_id, cache_key=ckey, model_id=model_id, precision=prec,
                started_at=t0_iso, ended_at=_now_iso(),
                engine_sha256=core.digest(eng_p), engine_mb=round(eng_p.stat().st_size / (1024 ** 2), 3),
                onnx_sha256=core.digest(onnx_p) if onnx_p.is_file() else None,
                sample_person_boxes=n_boxes, gpu=gpu_name, tensorrt=trt.__version__,
                **exp_info, trt_metadata=trt_meta,
            )
            core.save(meta_p, rec)
            RUNS_VOL.commit()
            print(f"[EXPORT PASS] {model_id} {prec}: {rec['engine_mb']} MB in {rec['export_seconds']}s | sample_boxes={n_boxes}")
            results[prec] = rec
        except Exception as exc:
            err_rec = dict(
                status="FAILED", run_id=run_id, model_id=model_id, precision=prec,
                started_at=t0_iso, ended_at=_now_iso(), error=f"{type(exc).__name__}: {exc}",
            )
            core.save(meta_p, err_rec)
            RUNS_VOL.commit()
            print(f"[EXPORT FAILED] {model_id} {prec}: {err_rec['error']}")
            results[prec] = err_rec

    return dict(model_id=model_id, gpu=gpu_name, tensorrt=trt.__version__, results=results)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def task_gpu_eval_and_benchmark_model(run_id: str, model_id: str, resume: bool = True, speed_warmup: int = 20, speed_repeats: int = 2):
    """GPU NVIDIA L4: Val + Test accuracy, diagnostics, and unified L4 benchmark for ONLY trt_fp16 & trt_int8."""
    import csv
    import gc
    import random
    import time
    from collections import defaultdict

    import cv2
    import numpy as np
    import tensorrt as trt
    import torch
    import ultralytics
    from ultralytics import YOLO

    core, baseline, phase04, phase05 = _import_helpers()
    DATA_VOL.reload()
    RUNS_VOL.reload()

    if model_id not in phase05.ALLOWED_MODEL_IDS:
        raise RuntimeError(f"BLOCKED: Model {model_id} ngoài phạm vi chính thức {phase05.ALLOWED_MODEL_IDS}")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    gpu_name = torch.cuda.get_device_name(0)
    prep = core.read_json(Path("/data/prepared/prepared_manifest.json"))
    subset_specs = prep["subset_specs"]
    dataset_root = Path(prep["dataset_info"]["root"])

    speed_paths = Path(prep["speed_benchmark"]["txt"]).read_text(encoding="utf-8").splitlines()
    bench_bgr = [cv2.imread(p) for p in speed_paths]
    assert all(im is not None for im in bench_bgr)

    test_manifest = []
    with (dataset_root / "metadata/dataset_manifest.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                test_manifest.append(r)

    def _read_gt(row):
        lb_p = dataset_root / row["label"]
        w, h = int(row["width"]), int(row["height"])
        boxes = []
        if lb_p.is_file():
            for ln in lb_p.read_text(encoding="utf-8").splitlines():
                sp = ln.split()
                if len(sp) == 5 and sp[0] == "0":
                    xc, yc, bw, bh = map(float, sp[1:])
                    boxes.append(((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
        return boxes

    gt_by_image = {r["image"]: _read_gt(r) for r in test_manifest}
    eval_cfg = dict(phase05.DEFAULT_EVAL_CFG)
    out_summary = {}

    for prec in phase05.TRT_PRECISIONS:
        var_id = phase05.variant_id(model_id, prec)
        eval_dir = OUT_ROOT / "evaluations" / model_id / prec
        eval_dir.mkdir(parents=True, exist_ok=True)
        bench_file = OUT_ROOT / "benchmarks" / f"{model_id}_{prec}_speed.json"
        diag_file = OUT_ROOT / "diagnostics" / f"{model_id}_{prec}_diagnostics.json"

        eng_meta_p = OUT_ROOT / "engines" / model_id / f"{prec}_meta.json"
        if not eng_meta_p.is_file() or core.read_json(eng_meta_p).get("status") != "PASS":
            out_summary[prec] = dict(status="FAILED", reason="Export engine failed or missing")
            continue
        eng_meta = core.read_json(eng_meta_p)
        artifact_p = Path(eng_meta["engine_path"])
        artifact_sha = eng_meta["engine_sha256"]

        print(f"\n================ PHASE 05 EVAL & BENCH: {var_id} ================")
        model = YOLO(str(artifact_p), task="detect")

        val_ok = True
        for split_group in (phase05.EVAL_SUBSETS_VAL, phase05.EVAL_SUBSETS_TEST):
            if split_group == phase05.EVAL_SUBSETS_TEST and not val_ok:
                break
            for sub_key in split_group:
                res_f = eval_dir / f"{sub_key}.json"
                ckey = phase05.phase05_cache_key(
                    EXPECTED_DATASET_HASH, model_id, artifact_sha, prec, sub_key, eval_cfg,
                    gpu_name, trt.__version__, ultralytics.__version__,
                )
                if resume and phase05.load_phase05_cache(res_f, ckey) is not None:
                    print(f"  [CACHE HIT] {var_id} {sub_key}")
                    continue
                t0 = time.perf_counter()
                try:
                    spec = subset_specs[sub_key]
                    torch.cuda.reset_peak_memory_stats(0)
                    r = model.val(
                        data=spec["yaml"], split="val", imgsz=640, batch=1,
                        conf=0.001, iou=0.7, max_det=300, classes=[0], single_cls=False,
                        half=False, rect=False, augment=False, device=0, workers=4,
                        plots=False, save_json=False, verbose=False,
                    )
                    pr, rc = float(r.box.mp), float(r.box.mr)
                    m50, m95 = float(r.box.map50), float(r.box.map)
                    if not all(np.isfinite([pr, rc, m50, m95])):
                        raise RuntimeError("Non-finite validation metric!")
                    rec = dict(
                        status="PASS", run_id=run_id, cache_key=ckey,
                        model_id=model_id, precision=prec, variant_id=var_id, subset=sub_key,
                        images=spec["images"], gt_boxes=spec["gt_boxes"],
                        precision_val=round(pr, 6), recall=round(rc, 6),
                        f1=round(baseline.compute_f1(pr, rc), 6),
                        map50=round(m50, 6), map50_95=round(m95, 6),
                        val_peak_vram_mb=round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
                        duration_s=round(time.perf_counter() - t0, 2), gpu=gpu_name,
                    )
                    core.save(res_f, rec)
                    RUNS_VOL.commit()
                    print(f"  [EVAL PASS] {var_id} {sub_key}: mAP50={m50:.4f} mAP50-95={m95:.4f} ({rec['duration_s']}s)")
                except Exception as exc:
                    val_ok = False
                    core.save(res_f, dict(status="FAILED", run_id=run_id, model_id=model_id, precision=prec, subset=sub_key, error=f"{type(exc).__name__}: {exc}"))
                    RUNS_VOL.commit()
                    print(f"  [EVAL FAILED] {var_id} {sub_key}: {exc}")

        # Speed benchmark (200 fixed BGR images x 2 repeats = 400 runs, CUDA sync)
        b_ckey = phase05.phase05_cache_key(
            EXPECTED_DATASET_HASH, model_id, artifact_sha, prec, "speed_benchmark",
            dict(imgsz=640, batch=1, n_images=len(bench_bgr), warmup=speed_warmup, repeats=speed_repeats, speed_sha=prep["speed_benchmark"]["sha256"]),
            gpu_name, trt.__version__, ultralytics.__version__,
        )
        if resume and phase05.load_phase05_cache(bench_file, b_ckey) is not None:
            print(f"  [CACHE HIT] {var_id} speed_benchmark")
        else:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            base_alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            for im in bench_bgr[:speed_warmup]:
                _ = model.predict(im, imgsz=640, conf=0.25, iou=0.7, classes=[0], device=0, verbose=False)
            torch.cuda.synchronize(0)

            e2e_ms, pre_ms, inf_ms, post_ms = [], [], [], []
            for _ in range(speed_repeats):
                for im in bench_bgr:
                    torch.cuda.synchronize(0)
                    t0 = time.perf_counter()
                    res = model.predict(im, imgsz=640, conf=0.25, iou=0.7, classes=[0], device=0, verbose=False)
                    torch.cuda.synchronize(0)
                    e2e_ms.append((time.perf_counter() - t0) * 1000.0)
                    sp = res[0].speed
                    pre_ms.append(float(sp.get("preprocess", 0.0)))
                    inf_ms.append(float(sp.get("inference", 0.0)))
                    post_ms.append(float(sp.get("postprocess", 0.0)))

            peak_alloc_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
            peak_resv_mb = torch.cuda.max_memory_reserved(0) / (1024 ** 2)

            fwd_ms = []
            try:
                backend = model.predictor.model
                x_dummy = torch.zeros((1, 3, 640, 640), device="cuda:0", dtype=torch.float16 if getattr(backend, "fp16", False) else torch.float32)
                for _ in range(30):
                    _ = backend(x_dummy)
                torch.cuda.synchronize(0)
                ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for _ in range(200):
                    ev_s.record()
                    _ = backend(x_dummy)
                    ev_e.record()
                    torch.cuda.synchronize(0)
                    fwd_ms.append(float(ev_s.elapsed_time(ev_e)))
            except Exception:
                fwd_ms = list(inf_ms)

            arr_e2e, arr_fwd = np.array(e2e_ms, dtype=float), np.array(fwd_ms, dtype=float)
            speed_rec = dict(
                status="PASS", run_id=run_id, cache_key=b_ckey,
                model_id=model_id, precision=prec, variant_id=var_id,
                gpu=gpu_name, tensorrt=trt.__version__, imgsz=640, batch=1,
                n_images=len(bench_bgr), repeats=speed_repeats, total_timed_runs=len(e2e_ms),
                speed_set_sha256=prep["speed_benchmark"]["sha256"],
                artifact_mb=round(artifact_p.stat().st_size / (1024 ** 2), 3),
                forward_mean_ms=round(float(np.mean(arr_fwd)), 3),
                forward_median_ms=round(float(np.median(arr_fwd)), 3),
                forward_p95_ms=round(float(np.percentile(arr_fwd, 95)), 3),
                forward_std_ms=round(float(np.std(arr_fwd)), 3),
                forward_fps=round(1000.0 / float(np.mean(arr_fwd)), 2),
                e2e_mean_ms=round(float(np.mean(arr_e2e)), 3),
                e2e_median_ms=round(float(np.median(arr_e2e)), 3),
                e2e_p90_ms=round(float(np.percentile(arr_e2e, 90)), 3),
                e2e_p95_ms=round(float(np.percentile(arr_e2e, 95)), 3),
                e2e_std_ms=round(float(np.std(arr_e2e)), 3),
                e2e_fps=round(1000.0 / float(np.mean(arr_e2e)), 2),
                preprocess_mean_ms=round(float(np.mean(pre_ms)), 3),
                inference_internal_mean_ms=round(float(np.mean(inf_ms)), 3),
                postprocess_mean_ms=round(float(np.mean(post_ms)), 3),
                peak_vram_allocated_mb=round(peak_alloc_mb, 2),
                peak_vram_reserved_mb=round(peak_resv_mb, 2),
                peak_vram_incremental_mb=round(max(0.0, peak_alloc_mb - base_alloc_mb), 2),
                timing_consistent=bool(float(np.mean(arr_e2e)) >= float(np.mean(arr_fwd)) * 0.95),
            )
            core.save(bench_file, speed_rec)
            RUNS_VOL.commit()
            print(f"  [SPEED PASS] {var_id}: Fwd={speed_rec['forward_mean_ms']}ms | E2E={speed_rec['e2e_mean_ms']}ms ({speed_rec['e2e_fps']} FPS) | VRAM={speed_rec['peak_vram_allocated_mb']} MB")

        # Diagnostics (@conf=0.25)
        d_ckey = phase05.phase05_cache_key(
            EXPECTED_DATASET_HASH, model_id, artifact_sha, prec, "diagnostics_conf025",
            dict(conf=0.25, iou_nms=0.7, iou_match=0.5), gpu_name, trt.__version__, ultralytics.__version__,
        )
        if resume and phase05.load_phase05_cache(diag_file, d_ckey) is not None:
            print(f"  [CACHE HIT] {var_id} diagnostics")
        else:
            agg_src = defaultdict(lambda: dict(tp=0, fp=0, fn=0, gt=0, preds=0, iou_ge_75=0, ious=[]))
            agg_cam = defaultdict(lambda: dict(tp=0, fp=0, fn=0, gt=0, preds=0, iou_ge_75=0, ious=[]))
            agg_size = defaultdict(lambda: dict(gt=0, tp=0, ious=[]))
            for row in test_manifest:
                r = model.predict(str(dataset_root / row["image"]), imgsz=640, conf=0.25, iou=0.7, classes=[0], device=0, verbose=False)[0]
                preds_xyxy = []
                if r.boxes is not None and len(r.boxes) > 0:
                    for b, cf in zip(r.boxes.xyxy.detach().cpu().numpy(), r.boxes.conf.detach().cpu().numpy()):
                        preds_xyxy.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(cf)))
                m_res = phase04.match_detections_for_diagnostics(gt_by_image[row["image"]], preds_xyxy, int(row["width"]), int(row["height"]), iou_thresh=0.50)
                src = row["source"]
                cam_k = f"{src}/{row.get('camera', 'unknown')}"
                for store, key in ((agg_src, src), (agg_src, "combined"), (agg_cam, cam_k)):
                    st = store[key]
                    for f in ("tp", "fp", "fn", "gt", "preds", "iou_ge_75"):
                        st[f] += m_res[f]
                    st["ious"].extend(m_res["matched_ious"])
                for bk, cnt in m_res["bucket_gt"].items():
                    sb = agg_size[f"{src}/{bk}"]
                    sb["gt"] += cnt
                    sb["tp"] += m_res["bucket_tp"].get(bk, 0)
                    sb["ious"].extend(m_res["bucket_ious"].get(bk, []))

            def _fin(d):
                return {
                    k: dict(
                        gt=v["gt"], preds=v["preds"], tp=v["tp"], fp=v["fp"], fn=v["fn"],
                        precision=round(v["tp"] / max(1, v["tp"] + v["fp"]), 4),
                        recall=round(v["tp"] / max(1, v["gt"]), 4),
                        f1=round(baseline.compute_f1(v["tp"] / max(1, v["tp"] + v["fp"]), v["tp"] / max(1, v["gt"])), 4),
                        mean_matched_iou=round(float(np.mean(v["ious"])), 4) if v["ious"] else 0.0,
                        iou_ge_75_rate=round(v["iou_ge_75"] / max(1, v["tp"]), 4),
                    )
                    for k, v in sorted(d.items())
                }

            size_fin = {
                k: dict(gt=v["gt"], tp=v["tp"], recall=round(v["tp"] / max(1, v["gt"]), 4),
                        mean_iou=round(float(np.mean(v["ious"])), 4) if v["ious"] else 0.0)
                for k, v in sorted(agg_size.items())
            }
            core.save(diag_file, dict(
                status="PASS", run_id=run_id, cache_key=d_ckey, model_id=model_id, precision=prec,
                variant_id=var_id, conf_threshold=0.25, iou_match_threshold=0.50,
                by_source=_fin(agg_src), by_camera=_fin(agg_cam), by_size_bucket=size_fin,
            ))
            RUNS_VOL.commit()

        del model
        gc.collect()
        torch.cuda.empty_cache()
        out_summary[prec] = dict(status="PASS")

    return dict(model_id=model_id, gpu=gpu_name, results=out_summary)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1200,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def task_aggregate_and_report_cpu(run_id: str):
    """CPU Task: combine 6 Phase 04 FP32 baselines + 4 Phase 05 TRT engines = 10 configurations, Pareto, charts & report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    core, _, _, phase05 = _import_helpers()
    RUNS_VOL.reload()

    rep_dir = OUT_ROOT / "reports"
    fig_dir = OUT_ROOT / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    env_info = core.read_json(OUT_ROOT / "environment.json") if (OUT_ROOT / "environment.json").is_file() else {}
    cal_man = core.read_json(OUT_ROOT / "calibration/calibration_manifest.json") if (OUT_ROOT / "calibration/calibration_manifest.json").is_file() else {}

    # 1. Load 6 Phase 04 FP32 baselines (NVIDIA L4)
    p04_df = pd.read_csv(PHASE04_ROOT / "six_model_comparison.csv")
    ten_rows = []
    for _, r in p04_df.iterrows():
        mid = str(r["model_id"])
        ten_rows.append(dict(
            variant_id=phase05.variant_id(mid, "pytorch_fp32"),
            model_id=mid, family=str(r["family"]), precision="pytorch_fp32", source_phase="Phase04_L4_FP32",
            val_combined_map50_95=None, val_macro_50_50_map50_95=None,
            combined_map50=float(r["combined_map50"]), combined_map50_95=float(r["combined_map50_95"]),
            combined_precision=float(r["combined_precision"]), combined_recall=float(r["combined_recall"]),
            combined_f1=float(r["combined_f1"]),
            chirla_map50=float(r["chirla_map50"]), chirla_map50_95=float(r["chirla_map50_95"]),
            wisenet_map50=float(r["wisenet_map50"]), wisenet_map50_95=float(r["wisenet_map50_95"]),
            macro_50_50_map50_95=float(r["macro_50_50_map50_95"]),
            forward_mean_ms=float(r["forward_mean_ms"]), forward_fps=float(r["forward_fps"]),
            e2e_mean_ms=float(r["e2e_mean_ms"]), e2e_median_ms=float(r["e2e_median_ms"]),
            e2e_p95_ms=float(r["e2e_p95_ms"]), e2e_std_ms=float(r["e2e_std_ms"]),
            e2e_fps=float(r["e2e_fps"]),
            peak_vram_allocated_mb=float(r["peak_vram_allocated_mb"]),
            peak_vram_reserved_mb=float(r["peak_vram_reserved_mb"]),
            artifact_mb=float(r["weights_mb"]),
        ))

    # 2. Load 4 Phase 05 TensorRT engines (FT-M & FT-X x FP16 & INT8)
    exported_engines, completed_val, completed_test, completed_bench, failed_tasks = [], [], [], [], []
    spec_rows, speed_rows = [], []

    for m in phase05.PHASE05_MODELS:
        mid = m["id"]
        for prec in phase05.TRT_PRECISIONS:
            var_id = phase05.variant_id(mid, prec)
            em_p = OUT_ROOT / "engines" / mid / f"{prec}_meta.json"
            if em_p.is_file():
                em = core.read_json(em_p)
                if em.get("status") == "PASS":
                    exported_engines.append((mid, prec))
                    spec_rows.append(dict(
                        variant_id=var_id, model_id=mid, precision=prec,
                        artifact_mb=em.get("engine_mb"), sha256=em.get("engine_sha256"),
                        export_seconds=em.get("export_seconds"), tensorrt=em.get("tensorrt"),
                        num_layers=em.get("trt_metadata", {}).get("num_layers"),
                    ))
                else:
                    failed_tasks.append(f"export:{var_id}")

            ev = {}
            for sub in (*phase05.EVAL_SUBSETS_VAL, *phase05.EVAL_SUBSETS_TEST):
                ep = OUT_ROOT / "evaluations" / mid / prec / f"{sub}.json"
                if ep.is_file():
                    d = core.read_json(ep)
                    if d.get("status") == "PASS":
                        ev[sub] = d
                        (completed_val if sub in phase05.EVAL_SUBSETS_VAL else completed_test).append((mid, prec, sub))
                    else:
                        failed_tasks.append(f"eval:{var_id}:{sub}")

            bp = OUT_ROOT / "benchmarks" / f"{mid}_{prec}_speed.json"
            sp = core.read_json(bp) if bp.is_file() and core.read_json(bp).get("status") == "PASS" else {}
            if sp:
                completed_bench.append((mid, prec))
                speed_rows.append(sp)

            tc, tch, twi = ev.get("test_combined", {}), ev.get("test_chirla", {}), ev.get("test_wisenet", {})
            vc, vch, vwi = ev.get("val_combined", {}), ev.get("val_chirla", {}), ev.get("val_wisenet", {})
            macro_t = round((tch["map50_95"] + twi["map50_95"]) / 2.0, 6) if ("map50_95" in tch and "map50_95" in twi) else None
            macro_v = round((vch["map50_95"] + vwi["map50_95"]) / 2.0, 6) if ("map50_95" in vch and "map50_95" in vwi) else None

            ten_rows.append(dict(
                variant_id=var_id, model_id=mid, family=m["family"], precision=prec, source_phase="Phase05_L4_TRT",
                val_combined_map50_95=vc.get("map50_95"), val_macro_50_50_map50_95=macro_v,
                combined_map50=tc.get("map50"), combined_map50_95=tc.get("map50_95"),
                combined_precision=tc.get("precision_val"), combined_recall=tc.get("recall"), combined_f1=tc.get("f1"),
                chirla_map50=tch.get("map50"), chirla_map50_95=tch.get("map50_95"),
                wisenet_map50=twi.get("map50"), wisenet_map50_95=twi.get("map50_95"),
                macro_50_50_map50_95=macro_t,
                forward_mean_ms=sp.get("forward_mean_ms"), forward_fps=sp.get("forward_fps"),
                e2e_mean_ms=sp.get("e2e_mean_ms"), e2e_median_ms=sp.get("e2e_median_ms"),
                e2e_p95_ms=sp.get("e2e_p95_ms"), e2e_std_ms=sp.get("e2e_std_ms"),
                e2e_fps=sp.get("e2e_fps"),
                peak_vram_allocated_mb=sp.get("peak_vram_allocated_mb"),
                peak_vram_reserved_mb=sp.get("peak_vram_reserved_mb"),
                artifact_mb=sp.get("artifact_mb"),
            ))

    speedups = phase05.compute_speedup_metrics(ten_rows)
    p_comb = {r["variant_id"]: r for r in phase05.compute_variant_pareto(ten_rows, ("combined_map50_95",), ("e2e_mean_ms",))}
    p_macro = {r["variant_id"]: r for r in phase05.compute_variant_pareto(ten_rows, ("macro_50_50_map50_95",), ("e2e_mean_ms",))}
    p_wise = {r["variant_id"]: r for r in phase05.compute_variant_pareto(ten_rows, ("wisenet_map50_95",), ("e2e_mean_ms",))}
    p_3d = {r["variant_id"]: r for r in phase05.compute_variant_pareto(ten_rows, ("macro_50_50_map50_95",), ("e2e_mean_ms", "peak_vram_allocated_mb"))}

    pareto_rows = [
        dict(
            variant_id=r["variant_id"], model_id=r["model_id"], precision=r["precision"], source_phase=r["source_phase"],
            combined_map50_95=r["combined_map50_95"], macro_50_50_map50_95=r["macro_50_50_map50_95"],
            wisenet_map50_95=r["wisenet_map50_95"], e2e_mean_ms=r["e2e_mean_ms"], e2e_fps=r["e2e_fps"],
            peak_vram_allocated_mb=r["peak_vram_allocated_mb"], artifact_mb=r["artifact_mb"],
            pareto_combined_latency=p_comb.get(r["variant_id"], {}).get("is_pareto"),
            dominated_by_combined=";".join(p_comb.get(r["variant_id"], {}).get("dominated_by", [])),
            pareto_macro_latency=p_macro.get(r["variant_id"], {}).get("is_pareto"),
            dominated_by_macro=";".join(p_macro.get(r["variant_id"], {}).get("dominated_by", [])),
            pareto_wisenet_latency=p_wise.get(r["variant_id"], {}).get("is_pareto"),
            pareto_3d_macro_latency_vram=p_3d.get(r["variant_id"], {}).get("is_pareto"),
        )
        for r in ten_rows
    ]

    pd.DataFrame(ten_rows).to_csv(rep_dir / "quantization_comparison.csv", index=False)
    pd.DataFrame(speed_rows).to_csv(rep_dir / "speed_comparison.csv", index=False)
    pd.DataFrame(speedups).to_csv(rep_dir / "speedup_analysis.csv", index=False)
    pd.DataFrame(spec_rows).to_csv(rep_dir / "model_specs.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(rep_dir / "pareto_analysis.csv", index=False)

    valid_df = pd.DataFrame([r for r in ten_rows if r["e2e_mean_ms"] is not None and r["combined_map50_95"] is not None])
    if len(valid_df) > 0:
        cmap = {"pytorch_fp32": "#64748B", "trt_fp16": "#2563EB", "trt_int8": "#DC2626"}
        mmap = {"pytorch_fp32": "o", "trt_fp16": "^", "trt_int8": "D"}
        for ycol, title, fname in (
            ("combined_map50_95", "10 Configurations: Combined mAP50-95 vs E2E Latency (L4)", "01_combined_vs_latency"),
            ("macro_50_50_map50_95", "10 Configurations: Macro 50/50 mAP50-95 vs E2E Latency (L4)", "02_macro_vs_latency"),
            ("wisenet_map50_95", "10 Configurations: WiseNET mAP50-95 vs E2E Latency (L4)", "03_wisenet_vs_latency"),
        ):
            fig, ax = plt.subplots(figsize=(8.6, 5.2))
            for _, rr in valid_df.iterrows():
                ax.scatter(rr["e2e_mean_ms"], rr[ycol], color=cmap[rr["precision"]], marker=mmap[rr["precision"]], s=85, zorder=4)
                lbl = f"{rr['model_id']} {rr['precision'].replace('pytorch_', 'FP32').replace('trt_', 'TRT-').upper()}"
                ax.annotate(lbl, (rr["e2e_mean_ms"], rr[ycol]), textcoords="offset points", xytext=(5, 4), fontsize=8)
            ax.set_xlabel("E2E Latency Mean (ms, batch=1, NVIDIA L4)"); ax.set_ylabel(ycol); ax.set_title(title, fontweight="bold"); ax.grid(alpha=0.25)
            fig.tight_layout(); fig.savefig(fig_dir / f"{fname}.png", dpi=160); fig.savefig(fig_dir / f"{fname}.svg"); plt.close(fig)

        for xcol, ycol, xl, yl, title, fname in (
            ("peak_vram_allocated_mb", "e2e_fps", "Peak VRAM Allocated (MB)", "E2E FPS (batch=1, L4)", "10 Configurations: E2E FPS vs Peak VRAM (L4)", "04_fps_vs_vram"),
            ("artifact_mb", "macro_50_50_map50_95", "Model / Engine Size (MB)", "Macro 50/50 mAP50-95", "10 Configurations: Macro 50/50 vs Artifact Size", "05_accuracy_vs_size"),
        ):
            fig, ax = plt.subplots(figsize=(8.6, 5.0))
            for _, rr in valid_df.iterrows():
                ax.scatter(rr[xcol], rr[ycol], color=cmap[rr["precision"]], marker=mmap[rr["precision"]], s=85, zorder=4)
                lbl = f"{rr['model_id']} {rr['precision'].replace('pytorch_', 'FP32').replace('trt_', 'TRT-').upper()}"
                ax.annotate(lbl, (rr[xcol], rr[ycol]), textcoords="offset points", xytext=(5, 4), fontsize=8)
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, fontweight="bold"); ax.grid(alpha=0.25)
            fig.tight_layout(); fig.savefig(fig_dir / f"{fname}.png", dpi=160); fig.savefig(fig_dir / f"{fname}.svg"); plt.close(fig)

    status = phase05.determine_phase05_status(
        exported_engines, completed_val, completed_test, completed_bench, failed_tasks=failed_tasks
    )
    manifest = dict(
        run_id=run_id, scope="2models_4engines_10configs", status=status,
        dataset_hash=EXPECTED_DATASET_HASH, gpu=env_info.get("gpu_name"),
        tensorrt=env_info.get("tensorrt"), ultralytics=env_info.get("ultralytics"),
        exported_engines_count=len(exported_engines), expected_engines_count=4,
        completed_val_evals_count=len(completed_val), expected_val_evals_count=12,
        completed_test_evals_count=len(completed_test), expected_test_evals_count=12,
        completed_benchmarks_count=len(completed_bench), expected_benchmarks_count=4,
        total_comparison_configs=len(ten_rows),
        failed_tasks=failed_tasks, updated_at=_now_iso(),
    )
    core.save(OUT_ROOT / "run_manifest.json", manifest)

    md_lines = [
        "# PHASE 05 — TENSORRT QUANTIZATION SUMMARY REPORT (2 MODELS, 4 ENGINES, 10 CONFIGS)",
        "",
        f"- **Run ID:** `{run_id}` | **Status:** `{status}` | **Scope:** `2 models (FT-M, FT-X) x 2 precisions (FP16, INT8) = 4 engines` + `6 Phase 04 FP32 baselines` = **10 configurations**",
        f"- **GPU:** `{env_info.get('gpu_name')}` | **TensorRT:** `{env_info.get('tensorrt')}` | **Dataset Hash:** `{EXPECTED_DATASET_HASH}`",
        f"- **Calibration:** `{cal_man.get('total_images')}` TRAIN images (`{cal_man.get('by_source')}`)",
        "",
        "| Variant | Source | Combined mAP50-95 | CHIRLA mAP50-95 | WiseNET mAP50-95 | Macro 50/50 | E2E ms | E2E FPS | VRAM Alloc (MB) | Size (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ten_rows:
        f4 = lambda v: f"{v:.4f}" if isinstance(v, float) else "N/A"
        f2 = lambda v: f"{v:.2f}" if isinstance(v, float) else "N/A"
        md_lines.append(
            f"| {r['variant_id']} | {r['source_phase']} | {f4(r['combined_map50_95'])} | {f4(r['chirla_map50_95'])} | "
            f"{f4(r['wisenet_map50_95'])} | {f4(r['macro_50_50_map50_95'])} | {f2(r['e2e_mean_ms'])} | {f2(r['e2e_fps'])} | "
            f"{f2(r['peak_vram_allocated_mb'])} | {f2(r['artifact_mb'])} |"
        )
    (rep_dir / "PHASE05_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    RUNS_VOL.commit()
    print(f"[AGGREGATE DONE] STATUS={status} | engines={len(exported_engines)}/4 | test={len(completed_test)}/12 | bench={len(completed_bench)}/4")
    return manifest


@app.function(
    image=image,
    cpu=1,
    memory=1024,
    timeout=6 * 3600,
    volumes={"/runs": RUNS_VOL},
)
def cloud_coordinator(run_id: str, mode: str = "full", resume: bool = True, max_retries: int = 1, max_gpu_minutes: float = 180.0):
    """Cloud-native coordinator for official 4-engine scope: FT-M & FT-X x {FP16, INT8}."""
    import time
    _, _, _, phase05 = _import_helpers()
    RUNS_VOL.reload()
    (OUT_ROOT / "status").mkdir(parents=True, exist_ok=True)
    status_file = OUT_ROOT / "status/cloud_status.json"
    completed_tasks, failed_tasks, gpu_seconds_used = [], [], 0.0

    def _set_status(state, current_task, extra=None):
        phase05.update_cloud_status(
            status_file, run_id=run_id, state=state, current_task=current_task,
            completed_tasks=completed_tasks, failed_tasks=failed_tasks,
            extra=dict(scope="2models_4engines_10configs", mode=mode, gpu_minutes_used=round(gpu_seconds_used / 60.0, 2), updated_at=_now_iso(), **(extra or {})),
        )
        RUNS_VOL.commit()

    def _run_with_retry(task_label, fn, *args, is_gpu=False, **kwargs):
        nonlocal gpu_seconds_used
        if is_gpu and (gpu_seconds_used / 60.0) >= max_gpu_minutes:
            raise RuntimeError(f"GPU_BUDGET_EXCEEDED: {gpu_seconds_used/60.0:.1f}m >= {max_gpu_minutes}m")
        last_exc = None
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                _set_status("RUNNING_ON_CLOUD", f"{task_label} (attempt {attempt + 1})")
                res = fn.remote(*args, **kwargs)
                if is_gpu:
                    gpu_seconds_used += time.perf_counter() - t0
                completed_tasks.append(task_label)
                return res
            except Exception as exc:
                if is_gpu:
                    gpu_seconds_used += time.perf_counter() - t0
                last_exc = exc
                print(f"[RETRY {attempt}/{max_retries}] {task_label}: {type(exc).__name__}: {exc}")
        failed_tasks.append(f"{task_label}: {type(last_exc).__name__}: {last_exc}")
        return None

    # Task 01 & 02: CPU Preflight + reuse 800-image TRAIN calibration
    pref = _run_with_retry("task01_02_preflight_cal", task_preflight_and_calibration_cpu, run_id, is_gpu=False)
    if pref is None:
        _set_status("BLOCKED", "preflight_failed")
        return dict(run_id=run_id, status="BLOCKED", failed_tasks=failed_tasks)

    # Task 03: Export FT-M (FP16 + INT8) — acts as smoke gate
    ftm_exp = _run_with_retry("task03_export_FT-M_fp16_int8", task_gpu_export_model, run_id, "FT-M", resume, is_gpu=True)
    if ftm_exp is None or any(v.get("status") != "PASS" for v in ftm_exp.get("results", {}).values()):
        _set_status("FAILED", "ftm_export_failed", extra=dict(ftm_export=ftm_exp))
        return dict(run_id=run_id, status="FAILED", ftm_export=ftm_exp)

    if mode == "smoke":
        _set_status("SMOKE_PASS", "smoke_completed", extra=dict(ftm_export=ftm_exp))
        return dict(run_id=run_id, status="SMOKE_PASS", ftm_export=ftm_exp)

    # Task 04: Export FT-X (FP16 + INT8)
    _run_with_retry("task04_export_FT-X_fp16_int8", task_gpu_export_model, run_id, "FT-X", resume, is_gpu=True)

    # Task 05-07: Val, Test, Diagnostics & Fair L4 Benchmark for FT-M and FT-X (FP16 + INT8)
    for mid in ("FT-M", "FT-X"):
        _run_with_retry(f"task05_07_eval_bench_{mid}", task_gpu_eval_and_benchmark_model, run_id, mid, resume, is_gpu=True)

    # Task 08-10: CPU 10-config Aggregation, Pareto, Charts & Report
    final_man = _run_with_retry("task08_10_aggregate_10configs", task_aggregate_and_report_cpu, run_id, is_gpu=False)
    final_state = final_man.get("status", "FAILED") if isinstance(final_man, dict) else "FAILED"
    _set_status(final_state, "completed", extra=dict(run_manifest=final_man))
    return dict(run_id=run_id, status=final_state, gpu_minutes_used=round(gpu_seconds_used / 60.0, 2), manifest=final_man)


@app.local_entrypoint()
def main(mode: str = "full", resume: bool = True, max_gpu_minutes: float = 180.0):
    from datetime import datetime, timezone
    run_id = f"p05_4eng_{mode}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    try:
        deployed_coord = modal.Function.from_name(APP_NAME, "cloud_coordinator")
        call = deployed_coord.spawn(run_id=run_id, mode=mode, resume=resume, max_gpu_minutes=max_gpu_minutes)
        launch_type = "DEPLOYED_SPAWN"
    except Exception:
        call = cloud_coordinator.spawn(run_id=run_id, mode=mode, resume=resume, max_gpu_minutes=max_gpu_minutes)
        launch_type = "EPHEMERAL_DETACHED_SPAWN"

    print("=" * 76)
    print(f"[PHASE 05 (4 ENGINES) SUBMITTED_TO_CLOUD] Launch={launch_type}")
    print(f"  Modal App Name   : {APP_NAME}")
    print(f"  Scope            : 2 models (FT-M, FT-X) x 2 precisions (FP16, INT8) = 4 engines (+ 6 Phase 04 FP32 = 10 configs)")
    print(f"  Run ID           : {run_id}")
    print(f"  Function Call ID : {call.object_id}")
    print(f"  Mode / GPU       : {mode} / NVIDIA {GPU_TYPE} (max 1 GPU worker, budget {max_gpu_minutes} min)")
    print(f"  Volume Path      : chirla-wisenet-v2-runs:/phase05_quantization/")
    print("=" * 76)
