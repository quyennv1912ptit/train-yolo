"""Phase 04 Final Evaluation helpers: 6-model comparison, Pareto frontier, IoU/size/camera diagnostics."""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from .core import Stop, fingerprint, read_json

SIX_MODELS = (
    dict(id='B-N', family='YOLOv8n', type='Pretrained', expected_nc=80, rel_path='weights_cache/yolov8n.pt'),
    dict(id='FT-N', family='YOLOv8n', type='Fine-tuned', expected_nc=1, rel_path='models/yolov8n/best.pt'),
    dict(id='B-M', family='YOLOv8m', type='Pretrained', expected_nc=80, rel_path='weights_cache/yolov8m.pt'),
    dict(id='FT-M', family='YOLOv8m', type='Fine-tuned', expected_nc=1, rel_path='models/yolov8m/best.pt'),
    dict(id='B-X', family='YOLOv8x', type='Pretrained', expected_nc=80, rel_path='weights_cache/yolov8x.pt'),
    dict(id='FT-X', family='YOLOv8x', type='Fine-tuned', expected_nc=1, rel_path='models/yolov8x/best.pt'),
)

TEST_SUBSETS = ('test_combined', 'test_chirla', 'test_wisenet')


def phase04_cache_key(dataset_hash, model_id, ckpt_sha256, task_name, eval_cfg, gpu_name, ultralytics_ver):
    return fingerprint(dict(
        phase='phase04',
        dataset_hash=dataset_hash,
        model_id=model_id,
        ckpt_sha256=ckpt_sha256,
        task_name=task_name,
        eval_cfg=eval_cfg,
        gpu_name=gpu_name,
        ultralytics_ver=ultralytics_ver,
    ))


def load_phase04_cache(path, expected_key):
    p = Path(path)
    if not p.is_file():
        return None
    data = read_json(p)
    if data.get('status') == 'PASS' and data.get('cache_key') == expected_key:
        return data
    return None


def compute_pareto_frontier(rows, maximize_keys, minimize_keys):
    """Strict Pareto dominance: A dominates B iff A >= B on all max, A <= B on all min, and strictly better on >= 1."""
    valid = [r for r in rows if all(r.get(k) is not None for k in (*maximize_keys, *minimize_keys))]
    result = []
    for r in valid:
        dominated_by = []
        for other in valid:
            if other['model_id'] == r['model_id']:
                continue
            ge_max = all(other[k] >= r[k] for k in maximize_keys)
            le_min = all(other[k] <= r[k] for k in minimize_keys)
            strict = any(other[k] > r[k] for k in maximize_keys) or any(other[k] < r[k] for k in minimize_keys)
            if ge_max and le_min and strict:
                dominated_by.append(other['model_id'])
        result.append(dict(
            model_id=r['model_id'],
            is_pareto=len(dominated_by) == 0,
            dominated_by=dominated_by,
        ))
    return result


def compute_six_model_deltas(six_summary_rows):
    """Compute exact absolute (pp) and relative (%) before/after deltas for n, m, x from Phase 04 L4 results."""
    by_id = {r['model_id']: r for r in six_summary_rows}
    pairs = [('YOLOv8n', 'B-N', 'FT-N'), ('YOLOv8m', 'B-M', 'FT-M'), ('YOLOv8x', 'B-X', 'FT-X')]
    metrics = (
        'combined_map50_95', 'combined_map50', 'chirla_map50_95', 'wisenet_map50_95',
        'macro_50_50_map50_95', 'combined_precision', 'combined_recall',
        'e2e_fps', 'e2e_mean_ms', 'peak_vram_allocated_mb',
    )
    out = []
    for family, b_id, ft_id in pairs:
        b, ft = by_id.get(b_id), by_id.get(ft_id)
        if not b or not ft:
            continue
        row = dict(family=family, baseline_id=b_id, finetuned_id=ft_id)
        for m in metrics:
            bv, fv = b.get(m), ft.get(m)
            row[f'{m}_before'] = bv
            row[f'{m}_after'] = fv
            if bv is not None and fv is not None:
                row[f'{m}_delta_abs'] = round(fv - bv, 6)
                row[f'{m}_delta_rel_pct'] = round((fv - bv) * 100.0 / bv, 2) if bv != 0 else None
            else:
                row[f'{m}_delta_abs'] = None
                row[f'{m}_delta_rel_pct'] = None
        out.append(row)
    return out


def box_iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def size_bucket(box_xyxy, img_w, img_h):
    area = max(0.0, box_xyxy[2] - box_xyxy[0]) * max(0.0, box_xyxy[3] - box_xyxy[1])
    norm = area / max(1.0, float(img_w * img_h))
    return 'small' if norm < 0.01 else 'medium' if norm < 0.10 else 'large'


def match_detections_for_diagnostics(gt_boxes, pred_boxes_with_conf, img_w, img_h, iou_thresh=0.50):
    """Greedy IoU matching sorted by confidence; returns TP, FP, FN, matched IoUs, and size-bucket recall counts."""
    preds = sorted(pred_boxes_with_conf, key=lambda x: -x[4])
    matched_gt = set()
    matched_ious = []
    tp = 0
    fp = 0
    bucket_gt = Counter(size_bucket(g, img_w, img_h) for g in gt_boxes)
    bucket_tp = Counter()
    bucket_ious = defaultdict(list)

    for p in preds:
        best_iou, best_gi = 0.0, -1
        for gi, g in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou_xyxy(p[:4], g)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_gi)
            tp += 1
            matched_ious.append(best_iou)
            bk = size_bucket(gt_boxes[best_gi], img_w, img_h)
            bucket_tp[bk] += 1
            bucket_ious[bk].append(best_iou)
        else:
            fp += 1

    fn = len(gt_boxes) - tp
    return dict(
        tp=tp, fp=fp, fn=fn,
        gt=len(gt_boxes), preds=len(preds),
        matched_ious=matched_ious,
        iou_ge_75=sum(1 for v in matched_ious if v >= 0.75),
        bucket_gt=dict(bucket_gt),
        bucket_tp=dict(bucket_tp),
        bucket_ious={k: v for k, v in bucket_ious.items()},
    )


def determine_phase04_status(completed_evals, completed_speeds, blocked_reason=None):
    if blocked_reason:
        return 'BLOCKED'
    expected_ids = {m['id'] for m in SIX_MODELS}
    expected_evals = {(mid, sub) for mid in expected_ids for sub in TEST_SUBSETS}
    if expected_evals <= set(completed_evals) and expected_ids <= set(completed_speeds):
        return 'PASS'
    if completed_evals or completed_speeds:
        return 'PARTIAL'
    return 'BLOCKED'
