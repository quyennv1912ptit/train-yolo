"""Modal.com GPU fine-tuning pipeline for YOLOv8n/m/x on CHIRLA + WiseNET V2.

Reuses canonical helpers in src/chirla_wisenet/{core,baseline,finetune}.py:
- CPU-only step downloads & verifies ZIP from Notebook 01A onto persistent Modal Volume `/data` (zero GPU billed).
- GPU step (default NVIDIA L4 24GB; override via env MODAL_GPU=T4|L4|A10G|L40S) runs two-stage fine-tuning
  (Stage A conservative freeze=10 -> Stage B full fine-tune), true same-stage resume, OOM recovery,
  multi-domain validation checkpoint selection, and final FP32 test + 200-image speed benchmark.
- CPU report step aggregates before/after tables, plots curves, and writes FINETUNE_REPORT.md to `/runs/reports/`.

Usage (from F:\\train_yolo):
    modal secret create kaggle-secret KAGGLE_API_TOKEN=<your_token>
    modal run scripts/modal_finetune_yolov8.py --step prepare --kaggle-notebook "quyennv1912/<slug-01a>"
    modal run scripts/modal_finetune_yolov8.py --step train --models yolov8n
    modal run scripts/modal_finetune_yolov8.py --step all --kaggle-notebook "quyennv1912/<slug-01a>"
"""
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")  # L4 (24GB, ~$0.80/h) optimal $/epoch; T4/A10G/L40S also supported

app = modal.App("chirla-wisenet-v2-finetune")

DATA_VOL = modal.Volume.from_name("chirla-wisenet-v2-data", create_if_missing=True)
RUNS_VOL = modal.Volume.from_name("chirla-wisenet-v2-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.3.0",
        "kagglehub>=0.3.0",
        "pyyaml>=6.0",
        "matplotlib>=3.8",
        "pandas>=2.2",
        "opencv-python-headless>=4.10",
    )
    .add_local_dir(str(ROOT / "src/chirla_wisenet"), remote_path="/root/src/chirla_wisenet")
)

EXPECTED_DATASET_HASH_DEFAULT = "e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704"
L4_PHYSICAL_BATCH = {"yolov8n": 32, "yolov8m": 16, "yolov8x": 8}
T4_PHYSICAL_BATCH = {"yolov8n": 16, "yolov8m": 8, "yolov8x": 4}


def _import_helpers():
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")
    from chirla_wisenet import baseline, core, finetune
    return core, baseline, finetune


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={"/data": DATA_VOL},
    secrets=[modal.Secret.from_name("kaggle-secret")],
)
def prepare_dataset(
    kaggle_notebook: str,
    kaggle_version: int | None = None,
    expected_hash: str = EXPECTED_DATASET_HASH_DEFAULT,
    balanced_wisenet_ratio: float = 0.40,
    seed: int = 42,
):
    """CPU-only: download Notebook 01A ZIP, verify SHA-256, extract to /data, and build train/val/test manifests."""
    import json
    import kagglehub

    core, baseline, finetune = _import_helpers()
    download_dir = Path("/data/kaggle_package")
    extract_dir = Path("/data/datasets/chirla_wisenet_v2")
    meta_out = Path("/data/prepared")
    download_dir.mkdir(parents=True, exist_ok=True)
    meta_out.mkdir(parents=True, exist_ok=True)

    dataset_ready = False
    if extract_dir.is_dir():
        try:
            dataset_info = baseline.discover_locked_dataset(extract_dir, expected_hash=expected_hash or None)
            dataset_info["verified_counts"] = baseline.validate_dataset_samples(dataset_info["root"], sample_check_limit=24)
            dataset_ready = True
            print(f"[SKIP] Dataset V2 đã sẵn sàng tại {dataset_info['root']} (hash={dataset_info['dataset_hash'][:12]})")
        except core.Stop:
            dataset_ready = False

    if not dataset_ready:
        existing_zips = sorted(download_dir.rglob("CHIRLA_WiseNET_V2_Colab.zip"))
        if existing_zips:
            zip_path = existing_zips[0]
            cand_m = zip_path.parent / "package_manifest.json"
            pkg_man = cand_m if cand_m.is_file() else None
            print(f"[CACHE] Dùng ZIP sẵn có: {zip_path}")
        else:
            if not kaggle_notebook or "<slug" in kaggle_notebook:
                raise RuntimeError(
                    "BLOCKED: Hãy truyền --kaggle-notebook 'quyennv1912/<slug-notebook-01a>' thực tế sau khi Commit 01A."
                )
            handle = kaggle_notebook.strip().rstrip("/")
            if kaggle_version is not None:
                handle = f"{handle}/versions/{int(kaggle_version)}"
            print(f"[DOWNLOAD] Đang tải ZIP từ Kaggle Output: {handle}")
            import time as _time
            last_exc = None
            dl_root = None
            for attempt in range(1, 5):
                try:
                    dl_root = Path(kagglehub.notebook_output_download(
                        handle, output_dir=str(download_dir), force_download=True
                    ))
                    break
                except Exception as exc:
                    last_exc = exc
                    print(f"[RETRY {attempt}/4] Lỗi tải ({type(exc).__name__}: {exc}); thử lại sau {attempt * 5}s...")
                    _time.sleep(attempt * 5)
            if dl_root is None:
                raise last_exc
            DATA_VOL.commit()
            found_zips = sorted(dl_root.rglob("CHIRLA_WiseNET_V2_Colab.zip")) or sorted(dl_root.rglob("*.zip"))
            if not found_zips:
                raise RuntimeError(f"BLOCKED: Không tìm thấy file ZIP trong {dl_root}")
            zip_path = found_zips[0]
            found_m = sorted(dl_root.rglob("package_manifest.json"))
            pkg_man = found_m[0] if found_m else None
            print(f"[DOWNLOADED] {zip_path} ({zip_path.stat().st_size / (1024**3):.2f} GB)")

        dataset_info = baseline.safe_extract_dataset_zip(
            zip_path, extract_dir, package_manifest_path=pkg_man,
            expected_dataset_hash=expected_hash or None, reserve_bytes=1_000_000_000,
        )

    subset_specs = baseline.build_subset_manifests(dataset_info["root"], meta_out)
    train_specs = finetune.build_train_manifests(
        dataset_info["root"], meta_out, subset_specs["val_combined"]["txt"],
        balanced_wisenet_ratio=balanced_wisenet_ratio, seed=seed,
    )
    speed_imgs, speed_txt, speed_sha = baseline.select_speed_benchmark_images(
        dataset_info["root"], meta_out, target_count=200, seed=seed
    )
    data_yaml = baseline.write_colab_data_yaml(dataset_info["root"], meta_out / "data_modal.yaml")

    prep_summary = dict(
        dataset_info=dataset_info,
        data_yaml=data_yaml,
        subset_specs=subset_specs,
        train_specs=train_specs,
        speed_benchmark=dict(n_images=len(speed_imgs), txt=speed_txt, sha256=speed_sha),
    )
    core.save(meta_out / "prepared_manifest.json", prep_summary)
    DATA_VOL.commit()
    print("[PREPARE PASS]", json.dumps(dataset_info["verified_counts"], ensure_ascii=False))
    return prep_summary


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=4,
    memory=16384,
    timeout=6 * 3600,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def finetune_one_model(
    model_name: str,
    use_domain_balancing: bool = False,
    resume: bool = True,
    stage_a_epochs: int = 3,
    stage_a_lr: float = 2e-4,
    stage_a_freeze: int = 10,
    stage_b_max_epochs: int = 45,
    stage_b_lr: float = 5e-5,
    patience: int = 12,
    save_period: int = 5,
    nbs: int = 32,
    weight_decay: float = 5e-4,
    seed: int = 42,
):
    """GPU: Two-stage fine-tuning (Stage A -> Stage B), multi-domain val selection, and final FP32 test + speed."""
    import gc
    import json
    import platform
    import random
    import shutil
    import time

    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import ultralytics
    from ultralytics import YOLO

    core, baseline, finetune = _import_helpers()
    DATA_VOL.reload()
    RUNS_VOL.reload()

    if model_name not in finetune.FINETUNE_MODELS:
        raise ValueError(f"Model phải thuộc {finetune.FINETUNE_MODELS}, nhận: {model_name}")
    if not torch.cuda.is_available():
        raise RuntimeError("BLOCKED: Không phát hiện GPU CUDA trên Modal container.")

    prep_path = Path("/data/prepared/prepared_manifest.json")
    if not prep_path.is_file():
        raise RuntimeError("BLOCKED: Chưa chạy bước prepare! Hãy chạy: modal run scripts/modal_finetune_yolov8.py --step prepare ...")
    prep = core.read_json(prep_path)
    dataset_info = prep["dataset_info"]
    subset_specs = prep["subset_specs"]
    train_specs = prep["train_specs"]
    active_mode = "balanced" if use_domain_balancing else "natural"
    active_train_yaml = train_specs[active_mode]["yaml"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    env_info = dict(
        runtime="Modal",
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        cuda_version=torch.version.cuda,
        gpu_name=gpu_name,
        gpu_vram_gb=total_vram_gb,
        ultralytics=ultralytics.__version__,
        cv2=cv2.__version__,
        numpy=np.__version__,
    )
    out_root = Path("/runs")
    for d in ("logs", "models", "evaluations", "reports", "weights_cache"):
        (out_root / d).mkdir(parents=True, exist_ok=True)
    (out_root / "models" / model_name).mkdir(parents=True, exist_ok=True)
    core.save(out_root / "environment.json", env_info)

    # Cache official COCO pretrained weights on Volume
    base_pt = out_root / "weights_cache" / f"{model_name}.pt"
    if not base_pt.is_file():
        tmp = YOLO(f"{model_name}.pt")
        src_p = Path(tmp.ckpt_path) if getattr(tmp, "ckpt_path", None) else Path(f"{model_name}.pt")
        if src_p.is_file() and src_p.resolve() != base_pt.resolve():
            shutil.copy2(src_p, base_pt)
        del tmp
        gc.collect()

    default_batch_map = L4_PHYSICAL_BATCH if total_vram_gb >= 20 else T4_PHYSICAL_BATCH
    init_batch = default_batch_map[model_name]

    def _inspect_freeze(model_obj, freeze_n):
        tot_p, frz_p = 0, 0
        prefixes = tuple(f"model.{i}." for i in range(freeze_n))
        for n, p in model_obj.model.named_parameters():
            tot_p += p.numel()
            if freeze_n > 0 and n.startswith(prefixes):
                frz_p += p.numel()
        return dict(total_params=tot_p, frozen_params=frz_p, trainable_params=tot_p - frz_p,
                    frozen_pct=round(frz_p * 100.0 / max(1, tot_p), 2))

    def _check_nan(csv_p):
        if not csv_p.is_file():
            return dict(epochs_logged=0, has_nan=False)
        df = pd.read_csv(csv_p)
        df.columns = [c.strip() for c in df.columns]
        lcols = [c for c in df.columns if "loss" in c.lower()]
        has_nan = bool(df[lcols].isna().any().any() or np.isinf(df[lcols].to_numpy(dtype=float)).any()) if lcols else False
        return dict(epochs_logged=len(df), has_nan=has_nan)

    def _run_stage(stage_name, init_weights):
        run_dir = out_root / "logs" / f"{model_name}_{stage_name}"
        meta_file = run_dir / "stage_meta.json"
        run_dir.mkdir(parents=True, exist_ok=True)

        prior = finetune.verify_resume_compatibility(meta_file, model_name, dataset_info["dataset_hash"], stage_name)
        if resume and prior and prior.get("status") == "COMPLETED" and (run_dir / "weights/best.pt").is_file():
            print(f"[SKIP COMPLETED] {model_name} {stage_name}")
            return run_dir, prior

        batch = int(init_batch)
        t0 = time.perf_counter()
        last_pt = run_dir / "weights/last.pt"
        resumed = False
        if resume and prior and prior.get("status") == "RUNNING" and last_pt.is_file():
            ckpt = torch.load(str(last_pt), map_location="cpu", weights_only=False)
            if ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) >= 0:
                print(f"[TRUE RESUME] {model_name} {stage_name} từ epoch={ckpt.get('epoch')}")
                resumed = True

        while True:
            accum = finetune.effective_accumulation(batch, nbs)
            t_args = finetune.build_stage_train_args(
                stage_name, active_train_yaml, out_root / "logs", f"{model_name}_{stage_name}",
                imgsz=640, batch=batch, nbs=nbs, seed=seed, device=0, workers=4,
                amp=True, cos_lr=True, optimizer="AdamW", weight_decay=weight_decay,
                stage_a_epochs=stage_a_epochs, stage_a_lr=stage_a_lr, stage_a_freeze=stage_a_freeze,
                stage_b_epochs=stage_b_max_epochs, stage_b_lr=stage_b_lr, stage_b_freeze=0,
                patience=patience, save_period=save_period,
            )
            meta = dict(
                model=model_name, dataset_hash=dataset_info["dataset_hash"], stage=stage_name,
                seed=seed, optimizer="AdamW", physical_batch=batch, nbs=nbs, accumulate=accum,
                active_train_mode=active_mode, hyperparameters=t_args,
                ultralytics_version=env_info["ultralytics"], status="RUNNING", resumed_from_last=resumed,
                note="Stage B khởi tạo optimizer/cosine LR mới từ Stage A." if stage_name == "stage_b" and not resumed else "",
            )
            core.save(meta_file, meta)
            RUNS_VOL.commit()

            try:
                model = YOLO(str(last_pt) if resumed else str(init_weights))
                if not resumed:
                    meta["freeze_inspection"] = _inspect_freeze(model, t_args["freeze"])
                    print(f"[{model_name} {stage_name}] GPU={gpu_name} batch={batch} accum={accum}x freeze={t_args['freeze']} -> {meta['freeze_inspection']}")

                def _on_epoch_end(trainer):
                    if (trainer.epoch + 1) % 2 == 0:
                        RUNS_VOL.commit()

                model.add_callback("on_fit_epoch_end", _on_epoch_end)
                if resumed:
                    model.train(resume=True)
                else:
                    model.train(**t_args)
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and batch > 1:
                    torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    resumed = False
                    print(f"[OOM RECOVERY] Giảm physical batch -> {batch} (giữ imgsz=640, nbs={nbs})")
                else:
                    raise
            finally:
                if "model" in locals():
                    del model
                gc.collect()
                torch.cuda.empty_cache()

        nan_res = _check_nan(run_dir / "results.csv")
        if nan_res["has_nan"]:
            raise RuntimeError(f"FAIL: NaN/Inf loss trong {run_dir / 'results.csv'}")
        meta.update(
            status="COMPLETED",
            epochs_logged=nan_res["epochs_logged"],
            duration_seconds=round(time.perf_counter() - t0, 2),
            best_pt_sha256=core.digest(run_dir / "weights/best.pt") if (run_dir / "weights/best.pt").is_file() else None,
            last_pt_sha256=core.digest(run_dir / "weights/last.pt") if (run_dir / "weights/last.pt").is_file() else None,
        )
        core.save(meta_file, meta)
        RUNS_VOL.commit()
        return run_dir, meta

    dir_a, meta_a = _run_stage("stage_a", base_pt)
    stage_a_ckpt = dir_a / "weights/best.pt" if (dir_a / "weights/best.pt").is_file() else dir_a / "weights/last.pt"
    dir_b, meta_b = _run_stage("stage_b", stage_a_ckpt)

    # Multi-Domain Validation Checkpoint Selection (NEVER touches Test)
    w_dir = dir_b / "weights"
    candidates = [w_dir / f for f in ("best.pt", "last.pt") if (w_dir / f).is_file()]
    for ep in sorted(w_dir.glob("epoch*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)[:3]:
        if ep not in candidates:
            candidates.append(ep)

    cand_evals = []
    for ckpt_p in candidates:
        ev_m = YOLO(str(ckpt_p))
        sc = {}
        for sub_k in ("val_combined", "val_chirla", "val_wisenet"):
            r = ev_m.val(
                data=subset_specs[sub_k]["yaml"], split="val", imgsz=640, batch=16,
                conf=0.001, iou=0.7, classes=[0], single_cls=False, half=False, augment=False,
                device=0, workers=4, plots=False, save_json=False, verbose=False,
            )
            sc[f"{sub_k}_map50_95"] = round(float(r.box.map), 6)
            sc[f"{sub_k}_map50"] = round(float(r.box.map50), 6)
        cand_evals.append(dict(checkpoint_name=ckpt_p.name, checkpoint_path=str(ckpt_p), checkpoint_sha256=core.digest(ckpt_p), **sc))
        del ev_m
        gc.collect()
        torch.cuda.empty_cache()

    base_ch_val = finetune.BASELINE_V1_REFERENCE["val"][model_name]["chirla"]
    winner, all_scored = finetune.select_best_checkpoint_by_val(cand_evals, baseline_chirla_val=base_ch_val)
    final_best = out_root / "models" / model_name / "best.pt"
    final_last = out_root / "models" / model_name / "last.pt"
    finetune.atomic_sync_file(winner["checkpoint_path"], final_best)
    if (w_dir / "last.pt").is_file():
        finetune.atomic_sync_file(w_dir / "last.pt", final_last)
    core.save(out_root / "evaluations" / f"{model_name}_checkpoint_selection.json", dict(winner=winner, candidates=all_scored))

    # Final Test Evaluation + Fair Speed Benchmark (exact Notebook 02 FP32 protocol)
    ev_best = YOLO(str(final_best))
    test_rows = []
    for src in ("combined", "chirla", "wisenet"):
        sub_k = f"test_{src}"
        spec = subset_specs[sub_k]
        torch.cuda.reset_peak_memory_stats(0)
        r = ev_best.val(
            data=spec["yaml"], split="val", imgsz=640, batch=16,
            conf=0.001, iou=0.7, classes=[0], single_cls=False, half=False, augment=False,
            device=0, workers=4, plots=False, save_json=False, verbose=False,
        )
        prec, rec = float(r.box.mp), float(r.box.mr)
        test_rows.append(dict(
            model=model_name, split="test", source=src, images=spec["images"], gt_boxes=spec["gt_boxes"],
            precision=round(prec, 6), recall=round(rec, 6), f1=round(baseline.compute_f1(prec, rec), 6),
            map50=round(float(r.box.map50), 6), map50_95=round(float(r.box.map), 6),
            val_peak_vram_mb=round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
        ))

    speed_imgs = Path(prep["speed_benchmark"]["txt"]).read_text(encoding="utf-8").splitlines()
    bench_bgr = [cv2.imread(p) for p in speed_imgs]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    for im in bench_bgr[:20]:
        _ = ev_best.predict(im, imgsz=640, conf=0.25, iou=0.7, classes=[0], half=False, device=0, verbose=False)
    torch.cuda.synchronize(0)
    e2e_ms = []
    for im in bench_bgr:
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        _ = ev_best.predict(im, imgsz=640, conf=0.25, iou=0.7, classes=[0], half=False, device=0, verbose=False)
        torch.cuda.synchronize(0)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(e2e_ms, dtype=float)
    speed_row = dict(
        model=model_name, gpu=gpu_name, imgsz=640, batch=1, precision="FP32", n_images=len(bench_bgr),
        e2e_mean_ms=round(float(np.mean(arr)), 3), e2e_median_ms=round(float(np.median(arr)), 3),
        e2e_p95_ms=round(float(np.percentile(arr, 95)), 3), e2e_fps=round(1000.0 / float(np.mean(arr)), 2),
        peak_vram_mb=round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
    )

    model_result = dict(
        model=model_name, status="COMPLETED", dataset_hash=dataset_info["dataset_hash"],
        active_train_mode=active_mode, gpu=gpu_name,
        meta_a=meta_a, meta_b=meta_b, selected_checkpoint=winner | dict(final_best_path=str(final_best)),
        test_rows=test_rows, speed_row=speed_row,
    )
    core.save(out_root / "evaluations" / f"{model_name}_final_result.json", model_result)
    RUNS_VOL.commit()
    print(f"[MODEL PASS] {model_name.upper()} -> test_rows={json.dumps(test_rows)}")
    return model_result


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def build_final_report(select_models: list[str]):
    """CPU-only: aggregate all completed models into CSV tables, training/domain PNGs, and FINETUNE_REPORT.md."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    core, _, finetune = _import_helpers()
    DATA_VOL.reload()
    RUNS_VOL.reload()

    out_root = Path("/runs")
    rep_dir = out_root / "reports"
    fig_dir = rep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    prep = core.read_json(Path("/data/prepared/prepared_manifest.json"))
    env_info = core.read_json(out_root / "environment.json") if (out_root / "environment.json").is_file() else {}

    all_test_rows, model_summaries, completed = [], [], set()
    config_summary = dict(
        stage_a_freeze=10, stage_a_epochs=3, optimizer="AdamW", stage_a_lr=2e-4, amp=True,
        stage_b_freeze=0, stage_b_max_epochs=45, stage_b_lr=5e-5, weight_decay=5e-4,
        patience=12, nbs=32, use_domain_balancing=False,
    )

    for m in finetune.FINETUNE_MODELS:
        res_p = out_root / "evaluations" / f"{m}_final_result.json"
        if not res_p.is_file():
            continue
        rec = core.read_json(res_p)
        completed.add(m)
        all_test_rows.extend(rec["test_rows"])
        ma, mb = rec["meta_a"], rec["meta_b"]
        config_summary["use_domain_balancing"] = rec.get("active_train_mode") == "balanced"
        by_src = {r["source"]: r for r in rec["test_rows"]}
        model_summaries.append(dict(
            model=m, stage_completed="Stage A + Stage B",
            physical_batch=mb.get("physical_batch"), accumulate=mb.get("accumulate"),
            stage_b_epochs_ran=mb.get("epochs_logged"),
            best_val_selection_score=rec["selected_checkpoint"].get("selection_score"),
            test_combined_map50_95=by_src.get("combined", {}).get("map50_95"),
            test_chirla_map50_95=by_src.get("chirla", {}).get("map50_95"),
            test_wisenet_map50_95=by_src.get("wisenet", {}).get("map50_95"),
            e2e_fps=rec["speed_row"].get("e2e_fps"),
            peak_vram_mb=rec["speed_row"].get("peak_vram_mb"),
            duration_minutes=round((ma.get("duration_seconds", 0) + mb.get("duration_seconds", 0)) / 60.0, 2),
            selected_checkpoint=rec["selected_checkpoint"].get("final_best_path"),
        ))

        csv_b = out_root / "logs" / f"{m}_stage_b" / "results.csv"
        if csv_b.is_file():
            df = pd.read_csv(csv_b)
            df.columns = [c.strip() for c in df.columns]
            ep = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
            for col in ("train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss"):
                if col in df.columns:
                    axes[0].plot(ep, df[col], label=col)
            axes[0].set_title(f"{m.upper()} — Losses (Stage B)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
            for col in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
                if col in df.columns:
                    axes[1].plot(ep, df[col], label=col.replace("metrics/", ""))
            axes[1].set_title(f"{m.upper()} — Val Metrics"); axes[1].set_ylim(0, 1.0); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
            for col in ("lr/pg0", "lr/pg1"):
                if col in df.columns:
                    axes[2].plot(ep, df[col], label=col)
            axes[2].set_title(f"{m.upper()} — LR"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(fig_dir / f"{m}_stage_b_curves.png", dpi=150); plt.close()

    ba_rows, dom_rows = finetune.compute_before_after_comparison(all_test_rows)
    pd.DataFrame(model_summaries).to_csv(rep_dir / "finetune_summary.csv", index=False)
    pd.DataFrame(ba_rows).to_csv(rep_dir / "before_after_comparison.csv", index=False)
    pd.DataFrame(dom_rows).to_csv(rep_dir / "domain_comparison.csv", index=False)

    if dom_rows:
        labels = [r["model"] for r in dom_rows]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].bar(x - 0.18, [r["chirla_before"] or 0 for r in dom_rows], 0.35, label="Baseline", color="#94A3B8")
        axes[0].bar(x + 0.18, [r["chirla_after"] or 0 for r in dom_rows], 0.35, label="Fine-tuned", color="#2563EB")
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels); axes[0].set_ylim(0, 1.0); axes[0].set_title("CHIRLA Test mAP50-95"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
        axes[1].bar(x - 0.18, [r["wisenet_before"] or 0 for r in dom_rows], 0.35, label="Baseline", color="#94A3B8")
        axes[1].bar(x + 0.18, [r["wisenet_after"] or 0 for r in dom_rows], 0.35, label="Fine-tuned", color="#D97706")
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels); axes[1].set_ylim(0, 1.0); axes[1].set_title("WiseNET Test mAP50-95"); axes[1].legend(); axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "before_after_domain_comparison.png", dpi=150); plt.close()

    status = finetune.determine_finetune_status(select_models, completed)
    md = finetune.format_finetune_report_markdown(
        prep["dataset_info"], env_info, config_summary, model_summaries, ba_rows, dom_rows, status
    )
    (rep_dir / "FINETUNE_REPORT.md").write_text(md, encoding="utf-8")
    core.save(rep_dir / "experiment_manifest.json", dict(
        status=status, dataset_hash=prep["dataset_info"]["dataset_hash"],
        completed_models=sorted(completed), select_models=select_models,
    ))
    RUNS_VOL.commit()
    return dict(status=status, completed_models=sorted(completed), report_markdown=md)


@app.function(
    image=image,
    cpu=1,
    memory=1024,
    timeout=8 * 3600,
)
def run_cloud_pipeline(
    models_to_train: list[str],
    all_report_models: list[str],
    balanced: bool = False,
    resume: bool = True,
    stage_b_epochs: int = 45,
):
    """Lightweight cloud orchestrator: runs remaining GPU models then builds final report, safe to close PC."""
    for m in models_to_train:
        print(f"[CLOUD] Launching GPU ({GPU_TYPE}) fine-tune for {m}...")
        finetune_one_model.remote(
            model_name=m,
            use_domain_balancing=balanced,
            resume=resume,
            stage_b_max_epochs=stage_b_epochs,
        )
    print(f"[CLOUD] Building final report for {all_report_models}...")
    out = build_final_report.remote(all_report_models)
    print(f"[CLOUD DONE] STATUS={out['status']} | Completed={out['completed_models']}")
    return out


@app.local_entrypoint()
def main(
    step: str = "all",
    kaggle_notebook: str = "",
    kaggle_version: int = 0,
    models: str = "yolov8n,yolov8m,yolov8x",
    balanced: bool = False,
    resume: bool = True,
    stage_b_epochs: int = 45,
):
    """CLI entrypoint: --step prepare | train | report | all | cloud."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    kv = kaggle_version if kaggle_version > 0 else None

    if step == "cloud":
        call = run_cloud_pipeline.spawn(
            models_to_train=model_list,
            all_report_models=["yolov8n", "yolov8m", "yolov8x"],
            balanced=balanced,
            resume=resume,
            stage_b_epochs=stage_b_epochs,
        )
        print(f"[SPAWNED ON MODAL CLOUD] FunctionCall ID: {call.object_id}")
        print("Bạn có thể tắt máy / đóng terminal; Modal sẽ tự chạy nốt trên cloud và lưu toàn bộ vào Volume chirla-wisenet-v2-runs.")
        return

    if step in ("prepare", "all"):
        prepare_dataset.remote(kaggle_notebook=kaggle_notebook, kaggle_version=kv)

    if step in ("train", "all"):
        for m in model_list:
            print(f"\n>>> Launching Modal GPU ({GPU_TYPE}) fine-tuning for {m} (balanced={balanced}, resume={resume})...")
            finetune_one_model.remote(
                model_name=m,
                use_domain_balancing=balanced,
                resume=resume,
                stage_b_max_epochs=stage_b_epochs,
            )

    if step in ("report", "all"):
        out = build_final_report.remote(model_list)
        print("\n" + "=" * 72)
        print(f"MODAL FINE-TUNE STATUS: {out['status']} | Completed: {out['completed_models']}")
        print("=" * 72)
        print(out["report_markdown"])
