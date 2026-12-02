"""Modal.com Phase 04 Final Evaluation: fair 6-model benchmark (B-N/M/X vs FT-N/M/X) on NVIDIA L4.

Reuses existing Modal Volumes from Phase 03:
- `chirla-wisenet-v2-data` (/data): locked Dataset V2 + test manifests + speed_benchmark_200.txt
- `chirla-wisenet-v2-runs` (/runs): B-N/M/X pretrained weights + FT-N/M/X best.pt + phase04_final_evaluation/

Usage (from F:\\train_yolo):
    modal run scripts/modal_phase04.py --step all
    modal volume get chirla-wisenet-v2-runs /phase04_final_evaluation F:\\train_yolo\\research_data\\phase04_final
"""
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")

app = modal.App("chirla-wisenet-v2-phase04-eval")

DATA_VOL = modal.Volume.from_name("chirla-wisenet-v2-data", create_if_missing=False)
RUNS_VOL = modal.Volume.from_name("chirla-wisenet-v2-runs", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.3.0",
        "pyyaml>=6.0",
        "matplotlib>=3.8",
        "pandas>=2.2",
        "opencv-python-headless>=4.10",
    )
    .add_local_dir(str(ROOT / "src/chirla_wisenet"), remote_path="/root/src/chirla_wisenet")
)

EXPECTED_DATASET_HASH = "e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704"
OUT_ROOT = Path("/runs/phase04_final_evaluation")


def _import_helpers():
    if "/root/src" not in sys.path:
        sys.path.insert(0, "/root/src")
    from chirla_wisenet import baseline, core, phase04
    return core, baseline, phase04


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=4,
    memory=16384,
    timeout=3 * 3600,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def run_six_model_eval_on_l4(
    resume: bool = True,
    speed_warmup: int = 20,
    speed_repeats: int = 2,
    vis_conf: float = 0.25,
):
    """GPU NVIDIA L4: verify 6 checkpoints, run 18 test evals, 6 fair speed benchmarks, diagnostics & 7-panel grids."""
    import csv
    import gc
    import json
    import platform
    import random
    import time
    from collections import Counter, defaultdict

    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    core, baseline, phase04 = _import_helpers()
    DATA_VOL.reload()
    RUNS_VOL.reload()

    if not torch.cuda.is_available():
        raise RuntimeError("BLOCKED: Không phát hiện GPU CUDA trên Modal.")

    seed = 42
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

    # Verify locked Dataset V2 on /data
    prep_path = Path("/data/prepared/prepared_manifest.json")
    if not prep_path.is_file():
        raise RuntimeError("BLOCKED: Thiếu /data/prepared/prepared_manifest.json trên Volume chirla-wisenet-v2-data.")
    prep = core.read_json(prep_path)
    dataset_info = prep["dataset_info"]
    if dataset_info.get("dataset_hash") != EXPECTED_DATASET_HASH:
        raise RuntimeError(f"BLOCKED: dataset_hash không khớp: {dataset_info.get('dataset_hash')}")
    subset_specs = prep["subset_specs"]
    dataset_root = Path(dataset_info["root"])

    for sub in ("evaluations", "figures", "predictions", "logs"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)
    for m in phase04.SIX_MODELS:
        (OUT_ROOT / "evaluations" / m["id"]).mkdir(parents=True, exist_ok=True)

    eval_cfg = dict(
        imgsz=640,
        device=0,
        precision="FP32",
        half=False,
        val_conf=0.001,
        val_iou=0.7,
        classes=[0],
        single_cls=False,
        seed=seed,
        tta=False,
        vis_conf=vis_conf,
        speed_batch=1,
        speed_warmup=speed_warmup,
        speed_repeats=speed_repeats,
    )
    core.save(OUT_ROOT / "environment.json", env_info)
    core.save(OUT_ROOT / "evaluation_config.json", eval_cfg)
    core.save(OUT_ROOT / "dataset_info.json", dataset_info)

    # 1. Verify all 6 checkpoints + SHA-256 + nc + class 0 sanity check
    sanity_imgs = (
        Path(subset_specs["test_chirla"]["txt"]).read_text(encoding="utf-8").splitlines()[:4]
        + Path(subset_specs["test_wisenet"]["txt"]).read_text(encoding="utf-8").splitlines()[:4]
    )
    model_specs = []
    ckpt_map = {}
    sanity_results = {}

    for spec in phase04.SIX_MODELS:
        mid = spec["id"]
        ckpt_p = Path("/runs") / spec["rel_path"]
        if not ckpt_p.is_file():
            raise RuntimeError(f"BLOCKED: Thiếu checkpoint {mid} tại {ckpt_p}")
        sha = core.digest(ckpt_p)
        model = YOLO(str(ckpt_p))
        names_map = model.names
        nc = len(names_map)
        c0_name = names_map.get(0) if isinstance(names_map, dict) else names_map[0]
        if c0_name != "person":
            raise RuntimeError(f"BLOCKED: Class 0 của {mid} không phải person: {c0_name}")
        if nc != spec["expected_nc"]:
            raise RuntimeError(f"BLOCKED: Số class của {mid} là {nc}, kỳ vọng {spec['expected_nc']}")

        # Explicit FP32 assertion & person-class filtering sanity check
        model.model.float()
        assert next(model.model.parameters()).dtype == torch.float32, f"{mid} không ở FP32!"
        raw_p = model.predict(sanity_imgs, imgsz=640, conf=vis_conf, iou=0.7, device=0, half=False, verbose=False)
        flt_p = model.predict(sanity_imgs, imgsz=640, conf=vis_conf, iou=0.7, classes=[0], device=0, half=False, verbose=False)
        raw_non = sum(int((r.boxes.cls != 0).sum().item()) for r in raw_p if r.boxes is not None)
        flt_non = sum(int((r.boxes.cls != 0).sum().item()) for r in flt_p if r.boxes is not None)
        flt_per = sum(int((r.boxes.cls == 0).sum().item()) for r in flt_p if r.boxes is not None)
        if flt_non != 0:
            raise RuntimeError(f"BLOCKED: Lỗi lọc class 0 trên {mid}: còn {flt_non} dự đoán khác person!")

        params = sum(p.numel() for p in model.model.parameters())
        weights_mb = round(ckpt_p.stat().st_size / (1024 ** 2), 2)
        ckpt_map[mid] = dict(path=str(ckpt_p), sha256=sha)
        sanity_results[mid] = dict(
            nc=nc, class_0=c0_name, raw_non_person=raw_non,
            filtered_non_person=flt_non, filtered_person=flt_per,
        )
        model_specs.append(dict(
            model_id=mid, family=spec["family"], type=spec["type"],
            checkpoint_path=str(ckpt_p), sha256=sha, nc=nc,
            parameters=params, weights_mb=weights_mb, imgsz=640,
            precision="FP32", gpu=gpu_name, ultralytics=env_info["ultralytics"],
        ))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    core.save(OUT_ROOT / "model_specs.json", dict(specs=model_specs, sanity=sanity_results))
    RUNS_VOL.commit()
    print("[CHECKPOINTS VERIFIED]", json.dumps(sanity_results, ensure_ascii=False))

    # Load test manifest & GT boxes for diagnostic error analysis + 7-panel visualization
    test_manifest = []
    with (dataset_root / "metadata/dataset_manifest.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                test_manifest.append(r)

    def _read_gt_xyxy(row):
        lb_p = dataset_root / row["label"]
        w, h = int(row["width"]), int(row["height"])
        boxes = []
        if lb_p.is_file():
            for ln in lb_p.read_text(encoding="utf-8").splitlines():
                sp = ln.split()
                if len(sp) == 5 and sp[0] == "0":
                    xc, yc, bw, bh = map(float, sp[1:])
                    boxes.append(((xc - bw/2)*w, (yc - bh/2)*h, (xc + bw/2)*w, (yc + bh/2)*h))
        return boxes

    gt_by_image = {r["image"]: _read_gt_xyxy(r) for r in test_manifest}

    # Pre-load 200 fixed speed benchmark images into RAM (excludes disk I/O; includes CPU->GPU + letterbox + forward + NMS)
    speed_paths = Path(prep["speed_benchmark"]["txt"]).read_text(encoding="utf-8").splitlines()
    bench_imgs_bgr = [cv2.imread(p) for p in speed_paths]
    assert all(im is not None for im in bench_imgs_bgr), "Có ảnh benchmark không đọc được!"

    # 2. Sequential evaluation (18 test evals + 6 fair L4 speed benchmarks + 6 diagnostic passes)
    val_batch_map = {"B-N": 32, "FT-N": 32, "B-M": 16, "FT-M": 16, "B-X": 16, "FT-X": 16}
    per_image_preds_store = {}  # saved for qualitative case mining (B-X vs FT-X differences)

    for spec in phase04.SIX_MODELS:
        mid = spec["id"]
        ckpt_p = ckpt_map[mid]["path"]
        ckpt_sha = ckpt_map[mid]["sha256"]
        print(f"\n==================== PHASE 04: {mid} ({spec['family']} {spec['type']}) ====================")

        model = YOLO(ckpt_p)
        model.model.float()

        # A. 3 Test Subsets (Combined, CHIRLA, WiseNET)
        for sub_key in phase04.TEST_SUBSETS:
            res_file = OUT_ROOT / "evaluations" / mid / f"{sub_key}.json"
            ckey = phase04.phase04_cache_key(
                EXPECTED_DATASET_HASH, mid, ckpt_sha, sub_key, eval_cfg, gpu_name, env_info["ultralytics"]
            )
            if resume and phase04.load_phase04_cache(res_file, ckey) is not None:
                print(f"  [CACHE HIT] {mid} {sub_key}")
                continue

            sub_spec = subset_specs[sub_key]
            batch = val_batch_map[mid]
            t0 = time.perf_counter()
            while True:
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(0)
                    r = model.val(
                        data=sub_spec["yaml"], split="val", imgsz=640, batch=batch,
                        conf=0.001, iou=0.7, classes=[0], single_cls=False, half=False, augment=False,
                        device=0, workers=4, plots=False, save_json=False, verbose=False,
                        project=str(OUT_ROOT / "logs"), name=f"{mid}_{sub_key}", exist_ok=True,
                    )
                    break
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and batch > 1:
                        torch.cuda.empty_cache()
                        batch = max(1, batch // 2)
                        print(f"  [OOM RETRY] {mid} {sub_key} batch -> {batch}")
                    else:
                        raise

            prec, rec = float(r.box.mp), float(r.box.mr)
            spd = getattr(r, "speed", {}) or {}
            row = dict(
                status="PASS", cache_key=ckey, model_id=mid, family=spec["family"], type=spec["type"],
                subset_key=sub_key, source=sub_spec["source"], split="test",
                images=sub_spec["images"], gt_boxes=sub_spec["gt_boxes"], batch_used=batch,
                precision=round(prec, 6), recall=round(rec, 6), f1=round(baseline.compute_f1(prec, rec), 6),
                map50=round(float(r.box.map50), 6), map50_95=round(float(r.box.map), 6),
                preprocess_ms=round(float(spd.get("preprocess", 0.0)), 3),
                inference_ms=round(float(spd.get("inference", 0.0)), 3),
                postprocess_ms=round(float(spd.get("postprocess", 0.0)), 3),
                val_peak_vram_allocated_mb=round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
                wall_seconds=round(time.perf_counter() - t0, 2),
                precision_recall_note="Ultralytics box.mp/box.mr computed at max-F1 confidence operating point on PR curve (not fixed conf=0.25)",
            )
            core.save(res_file, row)
            RUNS_VOL.commit()
            print(f"  [VAL PASS] {mid} | {sub_key:13s}: P={prec:.4f} R={rec:.4f} mAP50={row['map50']:.4f} mAP50-95={row['map50_95']:.4f}")

        # B. Fair Speed & Memory Benchmark (NVIDIA L4, FP32, batch=1, imgsz=640, 200 images x speed_repeats)
        sp_file = OUT_ROOT / "evaluations" / mid / "speed_benchmark.json"
        sp_key = phase04.phase04_cache_key(
            EXPECTED_DATASET_HASH, mid, ckpt_sha, "speed_benchmark", eval_cfg, gpu_name, env_info["ultralytics"]
        )
        if not (resume and phase04.load_phase04_cache(sp_file, sp_key) is not None):
            del model
            gc.collect()
            torch.cuda.empty_cache()
            base_alloc_b = torch.cuda.memory_allocated(0)
            torch.cuda.reset_peak_memory_stats(0)

            model = YOLO(ckpt_p)
            dev = torch.device("cuda:0")
            model.model.to(dev).float().eval()

            # Trigger fuse() via warmup predict first so BOTH forward-only and E2E use the exact same fused FP32 graph!
            for im in bench_imgs_bgr[:min(speed_warmup, len(bench_imgs_bgr))]:
                _ = model.predict(im, imgsz=640, conf=vis_conf, iou=0.7, classes=[0], half=False, device=0, verbose=False)
            torch.cuda.synchronize(0)

            # 1. Pure Fused Model Forward (batch=1, 1x3x640x640 FP32)
            dummy = torch.zeros((1, 3, 640, 640), dtype=torch.float32, device=dev)
            with torch.no_grad():
                for _ in range(speed_warmup):
                    _ = model.model(dummy)
                torch.cuda.synchronize(0)
                fwd_ms = []
                for _ in range(len(bench_imgs_bgr)):
                    torch.cuda.synchronize(0)
                    t0 = time.perf_counter()
                    _ = model.model(dummy)
                    torch.cuda.synchronize(0)
                    fwd_ms.append((time.perf_counter() - t0) * 1000.0)
            del dummy

            # 2. End-to-End Predict (pre-loaded BGR numpy in RAM -> CPU->GPU + letterbox + forward + NMS)
            e2e_ms, pre_list, inf_list, post_list = [], [], [], []
            for _rep in range(speed_repeats):
                for im in bench_imgs_bgr:
                    torch.cuda.synchronize(0)
                    t0 = time.perf_counter()
                    res = model.predict(im, imgsz=640, conf=vis_conf, iou=0.7, classes=[0], half=False, device=0, verbose=False)
                    torch.cuda.synchronize(0)
                    e2e_ms.append((time.perf_counter() - t0) * 1000.0)
                    sp_d = res[0].speed or {}
                    pre_list.append(float(sp_d.get("preprocess", 0.0)))
                    inf_list.append(float(sp_d.get("inference", 0.0)))
                    post_list.append(float(sp_d.get("postprocess", 0.0)))

            peak_alloc = torch.cuda.max_memory_allocated(0)
            peak_resv = torch.cuda.max_memory_reserved(0)
            fwd_a, e2e_a = np.array(fwd_ms, dtype=float), np.array(e2e_ms, dtype=float)
            sp_row = dict(
                status="PASS", cache_key=sp_key, model_id=mid, family=spec["family"], type=spec["type"],
                gpu=gpu_name, precision="FP32", imgsz=640, batch=1,
                n_images=len(bench_imgs_bgr), repeats=speed_repeats, total_timed_runs=len(e2e_a),
                e2e_scope="Pre-loaded BGR image in RAM -> letterbox preprocess + CPU->GPU + fused FP32 forward + NMS (excludes disk JPEG decode)",
                forward_mean_ms=round(float(np.mean(fwd_a)), 3),
                forward_median_ms=round(float(np.median(fwd_a)), 3),
                forward_p95_ms=round(float(np.percentile(fwd_a, 95)), 3),
                forward_std_ms=round(float(np.std(fwd_a)), 3),
                forward_fps=round(1000.0 / float(np.mean(fwd_a)), 2),
                preprocess_mean_ms=round(float(np.mean(pre_list)), 3),
                inference_internal_mean_ms=round(float(np.mean(inf_list)), 3),
                postprocess_mean_ms=round(float(np.mean(post_list)), 3),
                e2e_mean_ms=round(float(np.mean(e2e_a)), 3),
                e2e_median_ms=round(float(np.median(e2e_a)), 3),
                e2e_p90_ms=round(float(np.percentile(e2e_a, 90)), 3),
                e2e_p95_ms=round(float(np.percentile(e2e_a, 95)), 3),
                e2e_std_ms=round(float(np.std(e2e_a)), 3),
                e2e_fps=round(1000.0 / float(np.mean(e2e_a)), 2),
                peak_vram_allocated_mb=round(peak_alloc / (1024 ** 2), 2),
                peak_vram_reserved_mb=round(peak_resv / (1024 ** 2), 2),
                peak_vram_incremental_mb=round(max(0, peak_alloc - base_alloc_b) / (1024 ** 2), 2),
            )
            core.save(sp_file, sp_row)
            RUNS_VOL.commit()
            print(
                f"  [SPEED PASS] {mid:4s} | Fwd={sp_row['forward_mean_ms']:.2f}ms ({sp_row['forward_fps']:.1f} FPS) | "
                f"E2E={sp_row['e2e_mean_ms']:.2f}ms ± {sp_row['e2e_std_ms']:.2f} (P95={sp_row['e2e_p95_ms']:.2f}, {sp_row['e2e_fps']:.1f} FPS) | "
                f"VRAM alloc={sp_row['peak_vram_allocated_mb']:.1f} MB / resv={sp_row['peak_vram_reserved_mb']:.1f} MB"
            )
        else:
            print(f"  [CACHE HIT] {mid} speed_benchmark")

        # C. Full Test Diagnostic Pass at conf=vis_conf (0.25) -> TP/FP/FN, Mean IoU, IoU>=0.75, Size Buckets, Per-Camera, Per-Group
        diag_file = OUT_ROOT / "evaluations" / mid / "error_diagnostics.json"
        diag_key = phase04.phase04_cache_key(
            EXPECTED_DATASET_HASH, mid, ckpt_sha, "error_diagnostics", eval_cfg, gpu_name, env_info["ultralytics"]
        )
        if not (resume and phase04.load_phase04_cache(diag_file, diag_key) is not None):
            agg_source = defaultdict(lambda: Counter())
            agg_ious_src = defaultdict(list)
            agg_cam = defaultdict(lambda: Counter())
            agg_ious_cam = defaultdict(list)
            agg_grp = defaultdict(lambda: Counter())
            agg_bkt = defaultdict(lambda: Counter())
            agg_bkt_iou = defaultdict(list)
            per_img_summary = {}

            # Batch predict in chunks of 32 for fast diagnostic pass (~15-25s for 1,992 images on L4)
            chunk = 32
            for start in range(0, len(test_manifest), chunk):
                batch_rows = test_manifest[start:start + chunk]
                paths = [str(dataset_root / r["image"]) for r in batch_rows]
                preds = model.predict(paths, imgsz=640, conf=vis_conf, iou=0.7, classes=[0], half=False, device=0, verbose=False)
                for row, res in zip(batch_rows, preds):
                    im_key = row["image"]
                    p_boxes = []
                    if res.boxes is not None and len(res.boxes):
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        cfs = res.boxes.conf.cpu().numpy()
                        p_boxes = [(float(a), float(b), float(c), float(d), float(cf)) for (a, b, c, d), cf in zip(xyxy, cfs)]
                    d = phase04.match_detections_for_diagnostics(gt_by_image[im_key], p_boxes, int(row["width"]), int(row["height"]), 0.50)
                    src = row["source"]
                    cam_k = f"{src}/{row['camera']}"
                    grp_k = f"{src}/{row['group']}"
                    for target_c in (agg_source["combined"], agg_source[src], agg_cam[cam_k], agg_grp[grp_k]):
                        target_c.update(tp=d["tp"], fp=d["fp"], fn=d["fn"], gt=d["gt"], preds=d["preds"], iou_ge_75=d["iou_ge_75"])
                    agg_ious_src["combined"].extend(d["matched_ious"])
                    agg_ious_src[src].extend(d["matched_ious"])
                    agg_ious_cam[cam_k].extend(d["matched_ious"])
                    for bk in ("small", "medium", "large"):
                        agg_bkt[f"{src}/{bk}"].update(gt=d["bucket_gt"].get(bk, 0), tp=d["bucket_tp"].get(bk, 0))
                        agg_bkt_iou[f"{src}/{bk}"].extend(d["bucket_ious"].get(bk, []))
                    per_img_summary[im_key] = dict(
                        tp=d["tp"], fp=d["fp"], fn=d["fn"], gt=d["gt"], preds=d["preds"],
                        mean_iou=round(float(np.mean(d["matched_ious"])), 4) if d["matched_ious"] else 0.0,
                        boxes=p_boxes[:20],
                    )

            def _summarize_counter(c, ious=None):
                tp, fp, fn, gt = c["tp"], c["fp"], c["fn"], c["gt"]
                p = tp / (tp + fp) if (tp + fp) else 0.0
                r = tp / gt if gt else 0.0
                f1 = 2 * p * r / (p + r) if (p + r) else 0.0
                out_d = dict(
                    tp=tp, fp=fp, fn=fn, gt=gt, preds=c["preds"],
                    precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4),
                    iou_ge_75_rate=round(c["iou_ge_75"] / tp, 4) if tp else 0.0,
                )
                if ious is not None:
                    out_d["mean_matched_iou"] = round(float(np.mean(ious)), 4) if ious else 0.0
                return out_d

            diag_doc = dict(
                status="PASS", cache_key=diag_key, model_id=mid, conf_threshold=vis_conf, iou_match_threshold=0.50,
                by_source={k: _summarize_counter(v, agg_ious_src[k]) for k, v in agg_source.items()},
                by_camera={k: _summarize_counter(v, agg_ious_cam[k]) for k, v in sorted(agg_cam.items())},
                by_group={k: _summarize_counter(v) for k, v in sorted(agg_grp.items())},
                by_size_bucket={
                    k: dict(
                        gt=v["gt"], tp=v["tp"], recall=round(v["tp"]/v["gt"], 4) if v["gt"] else 0.0,
                        mean_iou=round(float(np.mean(agg_bkt_iou[k])), 4) if agg_bkt_iou[k] else 0.0,
                    )
                    for k, v in sorted(agg_bkt.items())
                },
            )
            core.save(diag_file, diag_doc)
            per_image_preds_store[mid] = per_img_summary
            RUNS_VOL.commit()
            print(f"  [DIAG PASS] {mid} @conf={vis_conf}: CHIRLA mean_iou={diag_doc['by_source']['chirla']['mean_matched_iou']}, WiseNET mean_iou={diag_doc['by_source']['wisenet']['mean_matched_iou']}")
        else:
            print(f"  [CACHE HIT] {mid} error_diagnostics")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Render 7-panel qualitative comparison grids: [Original/GT | B-N | FT-N | B-M | FT-M | B-X | FT-X]
    # Pick diverse real cases including B-X right/FT-X wrong AND B-X wrong/FT-X right!
    samples_meta = {}
    with (dataset_root / "metadata/samples.jsonl").open(encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["split"] == "test":
                samples_meta[r["image"]] = r

    selected_cases = []
    used_imgs = set()

    def _add_case(tag, img_key):
        if img_key and img_key not in used_imgs and img_key in samples_meta:
            used_imgs.add(img_key)
            selected_cases.append((tag, samples_meta[img_key]))

    for src in ("chirla", "wisenet"):
        pool = [r for r in samples_meta.values() if r["source"] == src]
        small_c = sorted([r for r in pool if r.get("min_area", 1.0) < 0.01], key=lambda x: x["min_area"])
        crowd_c = sorted(pool, key=lambda x: (-x["bbox_count"], x["image"]))
        clip_c = sorted([r for r in pool if r.get("clipped")], key=lambda x: x["image"])
        if small_c: _add_case(f"{src}_small_far", small_c[0]["image"])
        if crowd_c: _add_case(f"{src}_crowded", crowd_c[0]["image"])
        if clip_c: _add_case(f"{src}_edge_clipped", clip_c[0]["image"])

    # Mine real B-X better than FT-X (CHIRLA regression case) and FT-X better than B-X (WiseNET improvement case)
    if "B-X" in per_image_preds_store and "FT-X" in per_image_preds_store:
        bx_map, ftx_map = per_image_preds_store["B-X"], per_image_preds_store["FT-X"]
        bx_wins = sorted(
            [k for k in samples_meta if samples_meta[k]["source"] == "chirla" and k in bx_map and k in ftx_map],
            key=lambda k: (-(bx_map[k]["mean_iou"] - ftx_map[k]["mean_iou"]), -(ftx_map[k]["fp"] - bx_map[k]["fp"]))
        )
        ftx_wins = sorted(
            [k for k in samples_meta if samples_meta[k]["source"] == "wisenet" and k in bx_map and k in ftx_map],
            key=lambda k: (-((ftx_map[k]["tp"] - bx_map[k]["tp"]) * 0.5 + (ftx_map[k]["mean_iou"] - bx_map[k]["mean_iou"])), k)
        )
        if bx_wins: _add_case("chirla_pretrained_better_than_ft", bx_wins[0])
        if ftx_wins: _add_case("wisenet_ft_better_than_pretrained", ftx_wins[0])

    # Run predict for all 6 models on the exact selected_cases if not already in memory
    vis_preds = {m["id"]: {} for m in phase04.SIX_MODELS}
    for spec in phase04.SIX_MODELS:
        mid = spec["id"]
        if mid in per_image_preds_store:
            for _, rec in selected_cases:
                vis_preds[mid][rec["image"]] = per_image_preds_store[mid][rec["image"]]["boxes"]
        else:
            m_obj = YOLO(ckpt_map[mid]["path"])
            for _, rec in selected_cases:
                res = m_obj.predict(str(dataset_root / rec["image"]), imgsz=640, conf=vis_conf, iou=0.7, classes=[0], half=False, device=0, verbose=False)[0]
                vis_preds[mid][rec["image"]] = (
                    [(float(a), float(b), float(c), float(d), float(cf)) for (a, b, c, d), cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
                    if res.boxes is not None and len(res.boxes) else []
                )
            del m_obj
            gc.collect()
            torch.cuda.empty_cache()

    def _draw_tile(img_bgr, boxes, color, title):
        c = img_bgr.copy()
        for b in boxes:
            x1, y1, x2, y2 = map(int, b[:4])
            cv2.rectangle(c, (x1, y1), (x2, y2), color, 2)
            if len(b) >= 5:
                cv2.putText(c, f"{b[4]:.2f}", (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        sc = 360 / c.shape[1]
        rs = cv2.resize(c, (360, max(1, int(c.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        hd = np.zeros((28, 360, 3), dtype=np.uint8)
        cv2.putText(hd, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
        return np.vstack([hd, rs])

    colors = {"B-N": (255, 180, 0), "FT-N": (255, 90, 0), "B-M": (0, 200, 255), "FT-M": (0, 120, 255), "B-X": (200, 80, 255), "FT-X": (80, 0, 255)}
    for idx, (tag, rec) in enumerate(selected_cases):
        img = cv2.imread(str(dataset_root / rec["image"]))
        gt = gt_by_image[rec["image"]]
        tiles = [_draw_tile(img, gt, (0, 220, 0), f"GT ({len(gt)}) | {tag[:24]}")]
        for spec in phase04.SIX_MODELS:
            mid = spec["id"]
            pb = vis_preds[mid][rec["image"]]
            tiles.append(_draw_tile(img, pb, colors[mid], f"{mid} ({len(pb)} det, c>={vis_conf})"))
        # 2 rows x 4 cols (blank legend tile in slot 8)
        blank = np.zeros_like(tiles[0])
        cv2.putText(blank, f"Image: {rec['image'].split('/')[-1]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(blank, f"Source: {rec['source']} / {rec['group']} / {rec['camera']}", (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(blank, f"VIS_CONF={vis_conf} (AP uses VAL_CONF=0.001)", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1)
        tiles.append(blank)
        grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
        cv2.imwrite(str(OUT_ROOT / "predictions" / f"{idx+1:02d}_{tag}.png"), grid)

    RUNS_VOL.commit()
    return dict(status="GPU_PHASE_DONE", gpu=gpu_name, cases_rendered=len(selected_cases))


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/runs": RUNS_VOL},
)
def build_phase04_artifacts():
    """CPU-only: aggregate all 6-model CSV/JSON tables, Pareto analysis, and 12 publication-grade PNG+SVG charts."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    core, _, phase04 = _import_helpers()
    RUNS_VOL.reload()

    env_info = core.read_json(OUT_ROOT / "environment.json")
    eval_cfg = core.read_json(OUT_ROOT / "evaluation_config.json")
    dataset_info = core.read_json(OUT_ROOT / "dataset_info.json")
    specs_doc = core.read_json(OUT_ROOT / "model_specs.json")
    spec_by_id = {s["model_id"]: s for s in specs_doc["specs"]}

    completed_evals, completed_speeds = set(), set()
    six_rows, speed_rows, domain_rows, diag_all = [], [], [], {}

    for spec in phase04.SIX_MODELS:
        mid = spec["id"]
        mdir = OUT_ROOT / "evaluations" / mid
        ev = {}
        for sub_key in phase04.TEST_SUBSETS:
            p = mdir / f"{sub_key}.json"
            if p.is_file():
                d = core.read_json(p)
                if d.get("status") == "PASS":
                    ev[sub_key] = d
                    completed_evals.add((mid, sub_key))
        sp_p = mdir / "speed_benchmark.json"
        sp = core.read_json(sp_p) if sp_p.is_file() else {}
        if sp.get("status") == "PASS":
            completed_speeds.add(mid)
            speed_rows.append(sp)
        diag_p = mdir / "error_diagnostics.json"
        if diag_p.is_file():
            diag_all[mid] = core.read_json(diag_p)

        comb = ev.get("test_combined", {})
        ch = ev.get("test_chirla", {})
        wi = ev.get("test_wisenet", {})
        macro_map = round((ch["map50_95"] + wi["map50_95"]) / 2.0, 6) if ("map50_95" in ch and "map50_95" in wi) else None
        macro_map50 = round((ch["map50"] + wi["map50"]) / 2.0, 6) if ("map50" in ch and "map50" in wi) else None

        ms = spec_by_id.get(mid, {})
        six_rows.append(dict(
            model_id=mid, family=spec["family"], type=spec["type"],
            parameters=ms.get("parameters"), weights_mb=ms.get("weights_mb"), nc=ms.get("nc"),
            combined_map50=comb.get("map50"), combined_map50_95=comb.get("map50_95"),
            combined_precision=comb.get("precision"), combined_recall=comb.get("recall"), combined_f1=comb.get("f1"),
            chirla_map50=ch.get("map50"), chirla_map50_95=ch.get("map50_95"),
            chirla_precision=ch.get("precision"), chirla_recall=ch.get("recall"),
            wisenet_map50=wi.get("map50"), wisenet_map50_95=wi.get("map50_95"),
            wisenet_precision=wi.get("precision"), wisenet_recall=wi.get("recall"),
            macro_50_50_map50=macro_map50, macro_50_50_map50_95=macro_map,
            forward_mean_ms=sp.get("forward_mean_ms"), forward_fps=sp.get("forward_fps"),
            e2e_mean_ms=sp.get("e2e_mean_ms"), e2e_median_ms=sp.get("e2e_median_ms"),
            e2e_p95_ms=sp.get("e2e_p95_ms"), e2e_std_ms=sp.get("e2e_std_ms"),
            e2e_fps=sp.get("e2e_fps"),
            peak_vram_allocated_mb=sp.get("peak_vram_allocated_mb"),
            peak_vram_reserved_mb=sp.get("peak_vram_reserved_mb"),
        ))
        domain_rows.append(dict(
            model_id=mid, family=spec["family"], type=spec["type"],
            chirla_map50=ch.get("map50"), chirla_map50_95=ch.get("map50_95"),
            wisenet_map50=wi.get("map50"), wisenet_map50_95=wi.get("map50_95"),
            combined_map50_95=comb.get("map50_95"), macro_50_50_map50_95=macro_map,
        ))

    deltas = phase04.compute_six_model_deltas(six_rows)
    pareto_comb = phase04.compute_pareto_frontier(six_rows, ["combined_map50_95"], ["e2e_mean_ms"])
    pareto_macro = phase04.compute_pareto_frontier(six_rows, ["macro_50_50_map50_95"], ["e2e_mean_ms"])
    pareto_3d = phase04.compute_pareto_frontier(six_rows, ["macro_50_50_map50_95"], ["e2e_mean_ms", "peak_vram_allocated_mb"])

    p_comb_map = {r["model_id"]: r for r in pareto_comb}
    p_macro_map = {r["model_id"]: r for r in pareto_macro}
    p_3d_map = {r["model_id"]: r for r in pareto_3d}
    pareto_rows = [
        dict(
            model_id=r["model_id"], combined_map50_95=r["combined_map50_95"],
            macro_50_50_map50_95=r["macro_50_50_map50_95"], e2e_mean_ms=r["e2e_mean_ms"],
            e2e_fps=r["e2e_fps"], peak_vram_allocated_mb=r["peak_vram_allocated_mb"], weights_mb=r["weights_mb"],
            pareto_combined_vs_latency=p_comb_map[r["model_id"]]["is_pareto"],
            dominated_by_combined=",".join(p_comb_map[r["model_id"]]["dominated_by"]),
            pareto_macro_vs_latency=p_macro_map[r["model_id"]]["is_pareto"],
            dominated_by_macro=",".join(p_macro_map[r["model_id"]]["dominated_by"]),
            pareto_macro_latency_vram=p_3d_map[r["model_id"]]["is_pareto"],
        )
        for r in six_rows if r["model_id"] in p_comb_map
    ]

    # Save CSV/JSON tables
    pd.DataFrame(six_rows).to_csv(OUT_ROOT / "six_model_comparison.csv", index=False)
    core.save(OUT_ROOT / "six_model_comparison.json", dict(models=six_rows, deltas=deltas, pareto=pareto_rows, diagnostics=diag_all))
    pd.DataFrame(deltas).to_csv(OUT_ROOT / "before_after_comparison.csv", index=False)
    pd.DataFrame(domain_rows).to_csv(OUT_ROOT / "domain_comparison.csv", index=False)
    pd.DataFrame(speed_rows).to_csv(OUT_ROOT / "speed_benchmark.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(OUT_ROOT / "pareto_analysis.csv", index=False)
    pd.DataFrame(specs_doc["specs"]).to_csv(OUT_ROOT / "model_specs.csv", index=False)

    # Generate 11 quantitative charts (PNG + SVG) — Chart 12 is the 7-panel bbox comparisons in predictions/
    fig_dir = OUT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gpu_lbl = f"{env_info.get('gpu_name', 'NVIDIA L4')} | imgsz=640 | FP32"
    ids = [r["model_id"] for r in six_rows]
    x = np.arange(len(ids))
    bar_cols = ["#94A3B8" if r["type"] == "Pretrained" else "#2563EB" for r in six_rows]

    def _save_fig(name):
        plt.tight_layout()
        plt.savefig(fig_dir / f"{name}.png", dpi=180)
        plt.savefig(fig_dir / f"{name}.svg")
        plt.close()

    # 1. Combined mAP50-95
    plt.figure(figsize=(8, 4.6))
    vals = [r["combined_map50_95"] or 0 for r in six_rows]
    plt.bar(x, vals, color=bar_cols, width=0.58)
    for xi, v in zip(x, vals): plt.text(xi, v + 0.015, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    plt.xticks(x, ids); plt.ylim(0, 1.0); plt.ylabel("mAP@0.50:0.95")
    plt.title(f"1. Combined Test mAP50-95 (6 Models) — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("01_combined_map50_95")

    # 2. CHIRLA vs WiseNET mAP50-95
    plt.figure(figsize=(8.8, 4.8))
    vc = [r["chirla_map50_95"] or 0 for r in six_rows]
    vw = [r["wisenet_map50_95"] or 0 for r in six_rows]
    plt.bar(x - 0.19, vc, 0.36, label="CHIRLA Test (1.503 ảnh)", color="#2563EB")
    plt.bar(x + 0.19, vw, 0.36, label="WiseNET Test (489 ảnh)", color="#D97706")
    for xi, c1, w1 in zip(x, vc, vw):
        plt.text(xi - 0.19, c1 + 0.015, f"{c1:.3f}", ha="center", fontsize=8)
        plt.text(xi + 0.19, w1 + 0.015, f"{w1:.3f}", ha="center", fontsize=8)
    plt.xticks(x, ids); plt.ylim(0, 1.05); plt.ylabel("mAP@0.50:0.95"); plt.legend()
    plt.title(f"2. CHIRLA vs WiseNET Test mAP50-95 — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("02_chirla_vs_wisenet_map50_95")

    # 3. Macro 50/50 mAP50-95
    plt.figure(figsize=(8, 4.6))
    vm = [r["macro_50_50_map50_95"] or 0 for r in six_rows]
    plt.bar(x, vm, color=bar_cols, width=0.58)
    for xi, v in zip(x, vm): plt.text(xi, v + 0.015, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    plt.xticks(x, ids); plt.ylim(0, 0.85); plt.ylabel("Macro 50/50 mAP@0.50:0.95 (Bổ sung)")
    plt.title(f"3. Equal-Weight Source Macro 50/50 mAP50-95 — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("03_macro_50_50_map50_95")

    # 4. Precision / Recall
    plt.figure(figsize=(8.5, 4.6))
    vp = [r["combined_precision"] or 0 for r in six_rows]
    vr = [r["combined_recall"] or 0 for r in six_rows]
    plt.bar(x - 0.18, vp, 0.35, label="Precision", color="#1D4ED8")
    plt.bar(x + 0.18, vr, 0.35, label="Recall", color="#10B981")
    plt.xticks(x, ids); plt.ylim(0, 1.05); plt.ylabel("Score"); plt.legend()
    plt.title(f"4. Combined Test Precision & Recall — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("04_precision_recall")

    # 5. Before vs After deltas by family
    if deltas:
        fams = [d["family"] for d in deltas]
        xf = np.arange(len(fams))
        plt.figure(figsize=(8.8, 4.8))
        plt.bar(xf - 0.26, [d["combined_map50_95_delta_abs"] or 0 for d in deltas], 0.25, label="Combined Δ", color="#10B981")
        plt.bar(xf, [d["chirla_map50_95_delta_abs"] or 0 for d in deltas], 0.25, label="CHIRLA Δ", color="#2563EB")
        plt.bar(xf + 0.26, [d["wisenet_map50_95_delta_abs"] or 0 for d in deltas], 0.25, label="WiseNET Δ", color="#D97706")
        plt.axhline(0, color="#0F172A", linewidth=1)
        plt.xticks(xf, fams); plt.ylabel("Δ mAP@0.50:0.95 (After − Before)"); plt.legend()
        plt.title(f"5. Thay đổi mAP50-95 Trước → Sau Fine-tuning — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
        _save_fig("05_before_after_deltas")

    # 6. E2E FPS on L4
    plt.figure(figsize=(8, 4.6))
    vfps = [r["e2e_fps"] or 0 for r in six_rows]
    plt.bar(x, vfps, color=bar_cols, width=0.58)
    plt.axhline(25, color="#DC2626", linestyle="--", linewidth=1, label="25 FPS (1 luồng camera)")
    plt.axhline(30, color="#F59E0B", linestyle=":", linewidth=1.2, label="30 FPS (1 luồng camera)")
    for xi, v in zip(x, vfps): plt.text(xi, v + 1.5, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    plt.xticks(x, ids); plt.ylabel("E2E FPS (batch=1)"); plt.legend()
    plt.title(f"6. End-to-End FPS (Batch=1) — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("06_fps_l4")

    # 7. E2E Latency (ms)
    plt.figure(figsize=(8, 4.6))
    vlat = [r["e2e_mean_ms"] or 0 for r in six_rows]
    vp95 = [r["e2e_p95_ms"] or 0 for r in six_rows]
    plt.bar(x - 0.18, vlat, 0.35, label="E2E Mean (ms)", color="#DC2626")
    plt.bar(x + 0.18, vp95, 0.35, label="E2E P95 (ms)", color="#FB923C")
    plt.xticks(x, ids); plt.ylabel("Latency (ms/ảnh)"); plt.legend()
    plt.title(f"7. End-to-End Latency Mean & P95 (Batch=1) — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("07_e2e_latency_ms")

    # 8. Peak VRAM
    plt.figure(figsize=(8, 4.6))
    vv_a = [r["peak_vram_allocated_mb"] or 0 for r in six_rows]
    vv_r = [r["peak_vram_reserved_mb"] or 0 for r in six_rows]
    plt.bar(x - 0.18, vv_a, 0.35, label="Peak Allocated (MB)", color="#7C3AED")
    plt.bar(x + 0.18, vv_r, 0.35, label="Peak Reserved (MB)", color="#C4B5FD")
    plt.xticks(x, ids); plt.ylabel("GPU VRAM (MB)"); plt.legend()
    plt.title(f"8. Peak GPU VRAM (Batch=1) — {gpu_lbl}"); plt.grid(axis="y", alpha=0.3)
    _save_fig("08_peak_vram")

    # 9. Weights size
    plt.figure(figsize=(8, 4.5))
    vwmb = [r["weights_mb"] or 0 for r in six_rows]
    plt.bar(x, vwmb, color=bar_cols, width=0.58)
    for xi, v in zip(x, vwmb): plt.text(xi, v + 2.5, f"{v:.1f} MB", ha="center", fontsize=8.5, fontweight="bold")
    plt.xticks(x, ids); plt.ylabel("Weights Size (MB)")
    plt.title("9. Kích thước tệp trọng số (.pt) của 6 mô hình"); plt.grid(axis="y", alpha=0.3)
    _save_fig("09_weights_size")

    # 10. Accuracy vs Latency Scatter (Combined & Macro)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    for ax, yk, title, pmap in [
        (axes[0], "combined_map50_95", "10a. Combined mAP50-95 vs E2E Latency", p_comb_map),
        (axes[1], "macro_50_50_map50_95", "10b. Macro 50/50 mAP50-95 vs E2E Latency", p_macro_map),
    ]:
        for r in six_rows:
            col = "#2563EB" if r["type"] == "Fine-tuned" else "#64748B"
            mk = "D" if pmap.get(r["model_id"], {}).get("is_pareto") else "o"
            ax.scatter(r["e2e_mean_ms"], r[yk], s=130, color=col, marker=mk, zorder=3)
            ax.annotate(r["model_id"], (r["e2e_mean_ms"], r[yk]), xytext=(6, 5), textcoords="offset points", fontweight="bold")
        # Draw Pareto step line
        pf = sorted([r for r in six_rows if pmap.get(r["model_id"], {}).get("is_pareto")], key=lambda z: z["e2e_mean_ms"])
        if len(pf) >= 2:
            ax.plot([z["e2e_mean_ms"] for z in pf], [z[yk] for z in pf], linestyle="--", color="#DC2626", linewidth=1.6, label="Pareto Frontier")
            ax.legend()
        ax.set_xlabel("E2E Mean Latency (ms/ảnh, batch=1)"); ax.set_ylabel(yk); ax.set_title(title); ax.grid(alpha=0.3)
    fig.suptitle(f"Accuracy vs Latency & Pareto Frontier — {gpu_lbl}", fontweight="bold")
    _save_fig("10_11_accuracy_latency_pareto")

    status = phase04.determine_phase04_status(completed_evals, completed_speeds)
    manifest = dict(
        status=status,
        dataset_hash=dataset_info["dataset_hash"],
        gpu=env_info.get("gpu_name"),
        ultralytics=env_info.get("ultralytics"),
        completed_evals=sorted([f"{m}::{s}" for m, s in completed_evals]),
        completed_speeds=sorted(completed_speeds),
    )
    core.save(OUT_ROOT / "run_manifest.json", manifest)

    # Compact summary report on Modal Volume (full 20-section Vietnamese report written in docs/reports/)
    lines = [
        "# PHASE 04 — FINAL 6-MODEL EVALUATION SUMMARY (MODAL NVIDIA L4)",
        "",
        f"- **Status**: `{status}` | **GPU**: `{env_info.get('gpu_name')}` | **Dataset hash**: `{dataset_info['dataset_hash']}`",
        "",
        "| Model | Type | mAP50 | mAP50-95 | CHIRLA | WiseNET | Macro 50/50 | P / R | E2E ms | E2E FPS | VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in six_rows:
        lines.append(
            f"| {r['model_id']} | {r['type']} | {r['combined_map50']:.4f} | {r['combined_map50_95']:.4f} | "
            f"{r['chirla_map50_95']:.4f} | {r['wisenet_map50_95']:.4f} | {r['macro_50_50_map50_95']:.4f} | "
            f"{r['combined_precision']:.4f}/{r['combined_recall']:.4f} | {r['e2e_mean_ms']:.2f} | "
            f"{r['e2e_fps']:.1f} | {r['peak_vram_allocated_mb']:.1f} |"
        )
    (OUT_ROOT / "FINAL_EVALUATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    RUNS_VOL.commit()
    return dict(status=status, six_rows=six_rows, deltas=deltas, pareto=pareto_rows)


@app.function(
    image=image,
    cpu=1,
    memory=1024,
    timeout=4 * 3600,
)
def run_phase04_cloud(resume: bool = True):
    """Cloud orchestrator: runs GPU L4 6-model eval then CPU report/charts, safe against client disconnect."""
    print(f"[CLOUD] Launching Phase 04 on {GPU_TYPE} (resume={resume})...", flush=True)
    res = run_six_model_eval_on_l4.remote(resume=resume)
    print("[CLOUD] GPU phase done:", res, flush=True)
    out = build_phase04_artifacts.remote()
    print(f"[CLOUD DONE] PHASE 04 STATUS={out['status']}", flush=True)
    return out


@app.local_entrypoint()
def main(step: str = "all", resume: bool = True):
    """CLI entrypoint: --step eval | report | all | cloud."""
    if step == "cloud":
        call = run_phase04_cloud.spawn(resume=resume)
        print(f"[SPAWNED PHASE 04 ON MODAL CLOUD] FunctionCall ID: {call.object_id}", flush=True)
        return
    if step in ("eval", "all"):
        print(f">>> Launching Phase 04 6-model evaluation & speed benchmark on Modal {GPU_TYPE}...", flush=True)
        res = run_six_model_eval_on_l4.remote(resume=resume)
        print("[GPU STEP]", res, flush=True)
    if step in ("report", "all"):
        out = build_phase04_artifacts.remote()
        print(f"\n[PHASE 04 STATUS]: {out['status']}", flush=True)
        for r in out["six_rows"]:
            print(
                f"  {r['model_id']:4s} | Comb={r['combined_map50_95']:.4f} | CH={r['chirla_map50_95']:.4f} | "
                f"WI={r['wisenet_map50_95']:.4f} | Mac={r['macro_50_50_map50_95']:.4f} | "
                f"E2E={r['e2e_mean_ms']:.2f}ms ({r['e2e_fps']:.1f} FPS) | VRAM={r['peak_vram_allocated_mb']:.1f}MB",
                flush=True,
            )
