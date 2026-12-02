"""Phase 05 TensorRT Quantization helpers — Official Scope: 2 models (FT-M, FT-X) x 2 precisions (FP16, INT8) = 4 engines, compared against 6 Phase 04 FP32 models (10 configurations total)."""
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .core import Stop, atomic, digest, fingerprint, read_json, save

PHASE05_MODELS = (
    dict(id='FT-M', family='YOLOv8m', type='Fine-tuned', expected_nc=1, rel_path='models/yolov8m/best.pt'),
    dict(id='FT-X', family='YOLOv8x', type='Fine-tuned', expected_nc=1, rel_path='models/yolov8x/best.pt'),
)
ALLOWED_MODEL_IDS = tuple(m['id'] for m in PHASE05_MODELS)

# Official Phase 05 quantization precisions ONLY (no TensorRT FP32, no B-X)
TRT_PRECISIONS = ('trt_fp16', 'trt_int8')
PHASE04_FP32_MODELS = ('B-N', 'FT-N', 'B-M', 'FT-M', 'B-X', 'FT-X')
EVAL_SUBSETS_VAL = ('val_combined', 'val_chirla', 'val_wisenet')
EVAL_SUBSETS_TEST = ('test_combined', 'test_chirla', 'test_wisenet')

DEFAULT_EVAL_CFG = dict(
    scope='2models_4engines_10configs',
    imgsz=640,
    batch_eval=1,
    seed=42,
    conf=0.001,
    iou=0.7,
    classes=[0],
    single_cls=False,
    tta=False,
)


def variant_id(model_id, precision):
    return f'{model_id}::{precision}'


def engine_rel_path(model_id, precision):
    if model_id not in ALLOWED_MODEL_IDS:
        raise ValueError(f'Model ngoài phạm vi Phase 05 (chỉ cho phép {ALLOWED_MODEL_IDS}): {model_id}')
    if precision not in TRT_PRECISIONS:
        raise ValueError(f'Precision ngoài phạm vi Phase 05 (chỉ cho phép {TRT_PRECISIONS}): {precision}')
    suffix = {'trt_fp16': 'model_fp16.engine', 'trt_int8': 'model_int8.engine'}[precision]
    return f'engines/{model_id}/{suffix}'


def onnx_rel_path(model_id):
    if model_id not in ALLOWED_MODEL_IDS:
        raise ValueError(f'Model ngoài phạm vi Phase 05: {model_id}')
    return f'engines/{model_id}/model.onnx'


def phase05_cache_key(dataset_hash, model_id, ckpt_sha256, precision, task_name, cfg, gpu_name, trt_ver, ultralytics_ver):
    return fingerprint(dict(
        phase='phase05_4engines',
        dataset_hash=dataset_hash,
        model_id=model_id,
        ckpt_sha256=ckpt_sha256,
        precision=precision,
        task_name=task_name,
        cfg=cfg,
        gpu_name=gpu_name,
        trt_ver=trt_ver,
        ultralytics_ver=ultralytics_ver,
    ))


def load_phase05_cache(path, expected_key):
    p = Path(path)
    if not p.is_file():
        return None
    data = read_json(p)
    if data.get('status') == 'PASS' and data.get('cache_key') == expected_key:
        return data
    return None


def _rank_str(seed, val):
    return hashlib.sha256(f'{seed}:p05cal:{val}'.encode('utf-8')).hexdigest()


def build_calibration_manifest(
    dataset_root,
    out_dir,
    dataset_hash,
    *,
    per_source_target=400,
    seed=42,
    compute_checksums=True,
):
    """Build deterministic stratified TRAIN-only INT8 calibration set (400 CHIRLA + 400 WiseNET = 800)."""
    root = Path(dataset_root).resolve()
    manifest_csv = root / 'metadata/dataset_manifest.csv'
    if not manifest_csv.is_file():
        raise Stop('BLOCKED', f'Thiếu dataset_manifest.csv tại {manifest_csv}')

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_by_src = defaultdict(list)
    non_train_images = set()
    with manifest_csv.open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if r.get('split') == 'train':
                train_by_src[r['source']].append(r)
            else:
                non_train_images.add(r['image'])

    if not train_by_src['chirla'] or not train_by_src['wisenet']:
        raise Stop('BLOCKED', 'Thiếu ảnh TRAIN của CHIRLA hoặc WiseNET để tạo calibration set.')

    selected = []
    seen_imgs = set()
    for src in ('chirla', 'wisenet'):
        rows = train_by_src[src]
        buckets = defaultdict(list)
        for r in rows:
            grp = r.get('group') or r.get('recording_group') or 'unknown_group'
            cam = r.get('camera') or 'unknown_camera'
            buckets[(grp, cam)].append(r)
        for k in buckets:
            buckets[k].sort(key=lambda r: _rank_str(seed, r['image']))

        bucket_keys = sorted(buckets.keys())
        target = min(int(per_source_target), len(rows))
        picked_src = []
        cursor = {k: 0 for k in bucket_keys}
        while len(picked_src) < target:
            progressed = False
            for k in bucket_keys:
                if len(picked_src) >= target:
                    break
                idx = cursor[k]
                if idx < len(buckets[k]):
                    row = buckets[k][idx]
                    cursor[k] = idx + 1
                    if row['image'] not in seen_imgs:
                        seen_imgs.add(row['image'])
                        picked_src.append(row)
                        progressed = True
            if not progressed:
                break
        selected.extend(picked_src)

    leaked = [r['image'] for r in selected if r['image'] in non_train_images or r.get('split') != 'train']
    if leaked:
        raise Stop('BLOCKED', f'Phát hiện rò rỉ ảnh ngoài TRAIN vào calibration set: {leaked[:3]}')

    entries = []
    abs_paths = []
    by_source = Counter()
    by_camera = Counter()
    by_group = Counter()
    for r in selected:
        im_path = (root / r['image']).resolve()
        if not im_path.is_file():
            raise Stop('BLOCKED', f'Ảnh calibration không tồn tại: {im_path}')
        grp = r.get('group') or r.get('recording_group') or 'unknown_group'
        cam = r.get('camera') or 'unknown_camera'
        by_source[r['source']] += 1
        by_camera[f"{r['source']}/{cam}"] += 1
        by_group[f"{r['source']}/{grp}"] += 1
        sha = digest(im_path) if compute_checksums else None
        abs_paths.append(im_path.as_posix())
        entries.append(dict(
            image=r['image'],
            abs_path=im_path.as_posix(),
            split='train',
            source=r['source'],
            camera=cam,
            group=grp,
            width=int(r['width']) if r.get('width') else None,
            height=int(r['height']) if r.get('height') else None,
            sha256=sha,
        ))

    cal_txt = (out / 'calibration_images.txt').resolve()
    atomic(cal_txt, ('\n'.join(abs_paths) + '\n').encode('utf-8'))

    cal_yaml = (out / 'calibration_config.yaml').resolve()
    yaml_obj = {'path': str(out.resolve()), 'train': str(cal_txt), 'val': str(cal_txt), 'names': {0: 'person'}}
    atomic(cal_yaml, yaml.safe_dump(yaml_obj, sort_keys=False).encode('utf-8'))

    cal_cfg_hash = fingerprint(dict(
        dataset_hash=dataset_hash, seed=int(seed),
        per_source_target=int(per_source_target), images=[e['image'] for e in entries],
    ))
    manifest = dict(
        status='PASS',
        dataset_hash=dataset_hash,
        seed=int(seed),
        source_split='train_only',
        per_source_target=int(per_source_target),
        total_images=len(entries),
        by_source=dict(sorted(by_source.items())),
        by_camera=dict(sorted(by_camera.items())),
        by_group=dict(sorted(by_group.items())),
        calibration_txt=str(cal_txt),
        calibration_yaml=str(cal_yaml),
        calibration_txt_sha256=digest(cal_txt),
        calibration_config_hash=cal_cfg_hash,
        images=entries,
    )
    save(out / 'calibration_manifest.json', manifest)

    lines = ['level,key,count']
    for k, v in sorted(by_source.items()):
        lines.append(f'source,{k},{v}')
    for k, v in sorted(by_camera.items()):
        lines.append(f'camera,{k},{v}')
    for k, v in sorted(by_group.items()):
        lines.append(f'group,{k},{v}')
    atomic(out / 'calibration_summary.csv', ('\n'.join(lines) + '\n').encode('utf-8'))
    return manifest


def compute_speedup_metrics(ten_config_rows):
    """Compare FT-M/FT-X TensorRT FP16 & INT8 against Phase 04 PyTorch FP32 baselines and FP16 vs INT8."""
    by_key = {(r['model_id'], r['precision']): r for r in ten_config_rows}
    out = []

    def _ratio(ref, cand, key):
        if not ref or not cand or not ref.get(key) or not cand.get(key):
            return None
        return round(ref[key] / cand[key], 4)

    def _pct_change(ref, cand, key):
        if not ref or not cand or ref.get(key) in (None, 0) or cand.get(key) is None:
            return None
        return round((cand[key] - ref[key]) * 100.0 / ref[key], 2)

    def _diff(ref, cand, key):
        if not ref or not cand or ref.get(key) is None or cand.get(key) is None:
            return None
        return round(cand[key] - ref[key], 6)

    for m in PHASE05_MODELS:
        mid = m['id']
        pt = by_key.get((mid, 'pytorch_fp32'))
        t16 = by_key.get((mid, 'trt_fp16'))
        t8 = by_key.get((mid, 'trt_int8'))
        for label, ref, cand in (
            ('pt_fp32_to_trt_fp16', pt, t16),
            ('pt_fp32_to_trt_int8', pt, t8),
            ('trt_fp16_to_trt_int8', t16, t8),
        ):
            if not ref or not cand:
                continue
            out.append(dict(
                model_id=mid,
                comparison=label,
                ref_precision=ref['precision'],
                cand_precision=cand['precision'],
                e2e_speedup=_ratio(ref, cand, 'e2e_mean_ms'),
                forward_speedup=_ratio(ref, cand, 'forward_mean_ms'),
                e2e_latency_change_pct=_pct_change(ref, cand, 'e2e_mean_ms'),
                e2e_fps_change_pct=_pct_change(ref, cand, 'e2e_fps'),
                size_change_pct=_pct_change(ref, cand, 'artifact_mb'),
                vram_change_pct=_pct_change(ref, cand, 'peak_vram_allocated_mb'),
                combined_map50_95_delta_abs=_diff(ref, cand, 'combined_map50_95'),
                chirla_map50_95_delta_abs=_diff(ref, cand, 'chirla_map50_95'),
                wisenet_map50_95_delta_abs=_diff(ref, cand, 'wisenet_map50_95'),
                macro_50_50_delta_abs=_diff(ref, cand, 'macro_50_50_map50_95'),
            ))
    return out


def compute_variant_pareto(rows, maximize_keys, minimize_keys, id_key='variant_id'):
    """Strict Pareto dominance across the 10 configurations (6 FP32 + 2 FP16 + 2 INT8)."""
    valid = [r for r in rows if all(r.get(k) is not None for k in (*maximize_keys, *minimize_keys))]
    out = []
    for r in valid:
        dom_by = []
        for o in valid:
            if o[id_key] == r[id_key]:
                continue
            ge_max = all(o[k] >= r[k] for k in maximize_keys)
            le_min = all(o[k] <= r[k] for k in minimize_keys)
            strict = any(o[k] > r[k] for k in maximize_keys) or any(o[k] < r[k] for k in minimize_keys)
            if ge_max and le_min and strict:
                dom_by.append(o[id_key])
        out.append(dict(variant_id=r[id_key], is_pareto=(len(dom_by) == 0), dominated_by=dom_by))
    return out


def determine_phase05_status(
    exported_engines,
    completed_val_evals,
    completed_test_evals,
    completed_benchmarks,
    *,
    blocked_reason=None,
    failed_tasks=None,
):
    """Official 4-engine acceptance gate: FT-M & FT-X x {trt_fp16, trt_int8}."""
    if blocked_reason:
        return 'BLOCKED'
    exp_engines = {(m['id'], p) for m in PHASE05_MODELS for p in TRT_PRECISIONS}
    exp_val = {(m['id'], p, s) for m in PHASE05_MODELS for p in TRT_PRECISIONS for s in EVAL_SUBSETS_VAL}
    exp_test = {(m['id'], p, s) for m in PHASE05_MODELS for p in TRT_PRECISIONS for s in EVAL_SUBSETS_TEST}

    if (
        exp_engines <= set(exported_engines)
        and exp_val <= set(completed_val_evals)
        and exp_test <= set(completed_test_evals)
        and exp_engines <= set(completed_benchmarks)
        and not failed_tasks
    ):
        return 'PASS'
    if exported_engines or completed_val_evals or completed_test_evals or completed_benchmarks:
        return 'PARTIAL'
    if failed_tasks:
        return 'FAILED'
    return 'BLOCKED'


def update_cloud_status(status_path, *, run_id, state, current_task, completed_tasks, failed_tasks=None, extra=None):
    payload = dict(
        run_id=run_id,
        state=state,
        current_task=current_task,
        completed_tasks=list(completed_tasks),
        failed_tasks=list(failed_tasks or []),
    )
    if extra:
        payload.update(extra)
    save(Path(status_path), payload)
    return payload
