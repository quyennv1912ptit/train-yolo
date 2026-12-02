"""Render demo MP4 videos on Modal NVIDIA L4 using the 4 Phase 05 TensorRT engines.

Draws:
- GREEN (0, 220, 0): Ground Truth (GT)
- RED   (0, 0, 255): TensorRT Model Prediction (person + confidence)

Selects top 2 CHIRLA Test camera sequences and top 2 WiseNET Test camera sequences
ordered by frame_index, renders individual MP4s for each of the 4 engines plus
2x2 comparison MP4s, and saves to /runs/phase05_quantization/demo_videos/.
"""
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")
OUT_ROOT = Path("/runs/phase05_quantization")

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

app = modal.App("chirla-wisenet-v2-phase05-demo-videos")

FOUR_ENGINES = (
    ("FT-M", "trt_fp16", "FT-M FP16", "engines/FT-M/model_fp16.engine"),
    ("FT-M", "trt_int8", "FT-M INT8", "engines/FT-M/model_int8.engine"),
    ("FT-X", "trt_fp16", "FT-X FP16", "engines/FT-X/model_fp16.engine"),
    ("FT-X", "trt_int8", "FT-X INT8", "engines/FT-X/model_int8.engine"),
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL},
)
def render_demo_videos(n_per_source: int = 2, max_frames_per_video: int = 180, conf_thresh: float = 0.25):
    import csv
    import gc
    import json
    from collections import defaultdict

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    DATA_VOL.reload()
    RUNS_VOL.reload()

    prep = json.loads(Path("/data/prepared/prepared_manifest.json").read_text(encoding="utf-8"))
    ds_root = Path(prep["dataset_info"]["root"])
    out_dir = OUT_ROOT / "demo_videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group TEST images by (source, group, camera) and sort by frame_index
    by_seq = defaultdict(list)
    with (ds_root / "metadata/dataset_manifest.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                grp = r.get("group") or r.get("recording_group") or "grp"
                cam = r.get("camera") or "cam"
                by_seq[(r["source"], grp, cam)].append(r)

    selected_seqs = []
    for src in ("chirla", "wisenet"):
        cands = [(k, v) for k, v in by_seq.items() if k[0] == src]
        # Pick sequences with rich frame count
        cands.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        for k, rows in cands[:n_per_source]:
            rows_sorted = sorted(rows, key=lambda r: int(r.get("frame_index", 0)) if str(r.get("frame_index", "")).isdigit() else r["image"])
            selected_seqs.append((k, rows_sorted[:max_frames_per_video]))

    def _read_gt(row):
        lb_p = ds_root / row["label"]
        w, h = int(row["width"]), int(row["height"])
        boxes = []
        if lb_p.is_file():
            for ln in lb_p.read_text(encoding="utf-8").splitlines():
                sp = ln.split()
                if len(sp) == 5 and sp[0] == "0":
                    xc, yc, bw, bh = map(float, sp[1:])
                    boxes.append((int((xc - bw / 2) * w), int((yc - bh / 2) * h), int((xc + bw / 2) * w), int((yc + bh / 2) * h)))
        return boxes

    def _draw_frame(img_bgr, gt_boxes, pred_boxes, title_text):
        vis = img_bgr.copy()
        # GREEN = Ground Truth
        for (x1, y1, x2, y2) in gt_boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
        # RED = Model Prediction
        for (x1, y1, x2, y2, cf) in pred_boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{cf:.2f}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1, cv2.LINE_AA)
        # Top HUD banner
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (20, 20, 20), -1)
        cv2.putText(vis, f"{title_text} | GT(Green): {len(gt_boxes)} | Pred(Red): {len(pred_boxes)}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    # Preload frames + GT for each selected sequence
    seq_cache = []
    for (src, grp, cam), rows in selected_seqs:
        frames, gts = [], []
        for r in rows:
            im = cv2.imread(str(ds_root / r["image"]))
            if im is not None:
                frames.append(im)
                gts.append(_read_gt(r))
        seq_cache.append(((src, grp, cam), frames, gts))
        print(f"[SEQ] {src}/{grp}/{cam}: {len(frames)} frames ({frames[0].shape[1]}x{frames[0].shape[0]})")

    # Run all 4 TensorRT engines and collect predictions
    preds_by_model = {}  # (mid, prec) -> list over seqs -> list over frames -> list of (x1,y1,x2,y2,conf)
    for mid, prec, label, rel_eng in FOUR_ENGINES:
        eng_p = OUT_ROOT / rel_eng
        print(f"[INFER] Loading {label} ({eng_p})...")
        model = YOLO(str(eng_p), task="detect")
        seq_preds = []
        for (src, grp, cam), frames, _ in seq_cache:
            f_preds = []
            for im in frames:
                res = model.predict(im, imgsz=640, conf=conf_thresh, iou=0.7, classes=[0], device=0, verbose=False)[0]
                boxes = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.detach().cpu().numpy()
                    confs = res.boxes.conf.detach().cpu().numpy()
                    for b, cf in zip(xyxy, confs):
                        boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(cf)))
                f_preds.append(boxes)
            seq_preds.append(f_preds)
        preds_by_model[(mid, prec)] = seq_preds
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Write 16 individual MP4s + 4 side-by-side 2x2 comparison MP4s
    saved_files = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps_out = 5.0  # Smooth readable playback for sampled surveillance frames

    for s_idx, ((src, grp, cam), frames, gts) in enumerate(seq_cache):
        h, w = frames[0].shape[:2]
        base_name = f"{src}_{grp}_{cam}"

        # Individual videos per model
        for mid, prec, label, _ in FOUR_ENGINES:
            mp4_p = out_dir / f"{base_name}__{mid}_{prec}.mp4"
            vw = cv2.VideoWriter(str(mp4_p), fourcc, fps_out, (w, h))
            for f_idx, (im, gt) in enumerate(zip(frames, gts)):
                pb = preds_by_model[(mid, prec)][s_idx][f_idx]
                vis = _draw_frame(im, gt, pb, f"{label} | {src}/{grp}/{cam} | F{f_idx+1}/{len(frames)}")
                vw.write(vis)
            vw.release()
            saved_files.append(mp4_p.name)

        # 2x2 comparison grid video (all 4 quantized models simultaneously)
        tw, th = 640, int(round(640 * h / w))
        grid_p = out_dir / f"{base_name}__ALL4_2x2.mp4"
        vw_g = cv2.VideoWriter(str(grid_p), fourcc, fps_out, (tw * 2, th * 2))
        for f_idx, (im, gt) in enumerate(zip(frames, gts)):
            panels = []
            for mid, prec, label, _ in FOUR_ENGINES:
                pb = preds_by_model[(mid, prec)][s_idx][f_idx]
                vis = _draw_frame(im, gt, pb, f"{label} | F{f_idx+1}/{len(frames)}")
                panels.append(cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA))
            top = np.hstack([panels[0], panels[1]])
            bot = np.hstack([panels[2], panels[3]])
            vw_g.write(np.vstack([top, bot]))
        vw_g.release()
        saved_files.append(grid_p.name)
        print(f"[SAVED] {base_name}: 4 individual + 1 2x2 grid MP4")

    RUNS_VOL.commit()
    return dict(status="PASS", total_videos=len(saved_files), files=saved_files)


@app.local_entrypoint()
def main():
    out = render_demo_videos.remote()
    print("[DEMO VIDEOS PASS]", out)
