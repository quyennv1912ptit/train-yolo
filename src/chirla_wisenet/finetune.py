"""Two-stage YOLOv8n/m/x fine-tuning, Drive checkpoint/resume, multi-domain selection, and reporting helpers."""
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .core import Stop, atomic, digest, fingerprint, read_json, save

FINETUNE_MODELS = ('yolov8n', 'yolov8m', 'yolov8x')
DEFAULT_PHYSICAL_BATCH = {'yolov8n': 16, 'yolov8m': 8, 'yolov8x': 4}

# Verified COCO Pretrained Baseline V1 reference (Colab Tesla T4, FP32, imgsz=640, dataset_hash=e035c889...)
BASELINE_V1_REFERENCE = {
    'dataset_hash': 'e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704',
    'val': {
        'yolov8n': {'combined': 0.6290, 'chirla': 0.7007, 'wisenet': 0.3762, 'macro_50_50': 0.5384},
        'yolov8m': {'combined': 0.7427, 'chirla': 0.8342, 'wisenet': 0.4134, 'macro_50_50': 0.6238},
        'yolov8x': {'combined': 0.7771, 'chirla': 0.8755, 'wisenet': 0.4238, 'macro_50_50': 0.6496},
    },
    'test': {
        'yolov8n': {'combined': 0.5659, 'chirla': 0.6524, 'wisenet': 0.3959, 'macro_50_50': 0.5242, 'map50': 0.8781, 'precision': 0.9059, 'recall': 0.7548, 'e2e_ms': 11.005, 'e2e_fps': 90.87, 'peak_vram_mb': 56.81},
        'yolov8m': {'combined': 0.7144, 'chirla': 0.8518, 'wisenet': 0.3985, 'macro_50_50': 0.6251, 'map50': 0.9395, 'precision': 0.9049, 'recall': 0.8939, 'e2e_ms': 20.933, 'e2e_fps': 47.77, 'peak_vram_mb': 269.37},
        'yolov8x': {'combined': 0.7585, 'chirla': 0.9002, 'wisenet': 0.4031, 'macro_50_50': 0.6517, 'map50': 0.9527, 'precision': 0.9431, 'recall': 0.8874, 'e2e_ms': 54.042, 'e2e_fps': 18.50, 'peak_vram_mb': 642.12},
    },
}


def build_train_manifests(dataset_root, out_dir, val_combined_txt, balanced_wisenet_ratio=0.40, seed=42):
    """Build natural and optional domain-balanced (60/40) train .txt + .yaml using train split ONLY."""
    if not (0.0 < balanced_wisenet_ratio < 0.8):
        raise Stop('BLOCKED', f'balanced_wisenet_ratio không hợp lệ: {balanced_wisenet_ratio}')
    root = Path(dataset_root).resolve()
    subset_dir = Path(out_dir) / 'subsets'
    subset_dir.mkdir(parents=True, exist_ok=True)

    train_by_src = defaultdict(list)
    non_train_paths = set()
    with (root / 'metadata/dataset_manifest.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            im_abs = (root / r['image']).as_posix()
            if r['split'] == 'train':
                train_by_src[r['source']].append(im_abs)
            else:
                non_train_paths.add(im_abs)

    chirla_tr = sorted(train_by_src['chirla'])
    wise_tr = sorted(train_by_src['wisenet'])
    if not chirla_tr or not wise_tr:
        raise Stop('BLOCKED', f'Thiếu ảnh train CHIRLA ({len(chirla_tr)}) hoặc WiseNET ({len(wise_tr)})')
    if (set(chirla_tr) | set(wise_tr)) & non_train_paths:
        raise Stop('BLOCKED', 'Phát hiện rò rỉ đường dẫn val/test vào danh sách train!')

    # 1. Natural distribution
    nat_list = chirla_tr + wise_tr
    nat_txt = (subset_dir / 'train_natural.txt').resolve()
    atomic(nat_txt, ('\n'.join(nat_list) + '\n').encode('utf-8'))
    nat_yaml = (subset_dir / 'train_natural.yaml').resolve()
    atomic(nat_yaml, yaml.safe_dump({
        'path': str(subset_dir.resolve()),
        'train': str(nat_txt),
        'val': str(Path(val_combined_txt).resolve()),
        'names': {0: 'person'},
    }, sort_keys=False).encode('utf-8'))

    # 2. Controlled domain-balanced list (train WiseNET deterministic oversampling ONLY; never touches val/test)
    def _rank(val):
        return hashlib.sha256(f'{seed}:bal:{val}'.encode()).hexdigest()

    target_wise = max(len(wise_tr), round(len(chirla_tr) * balanced_wisenet_ratio / (1.0 - balanced_wisenet_ratio)))
    full_reps, rem = divmod(target_wise, len(wise_tr))
    wise_ordered = sorted(wise_tr, key=_rank)
    wise_bal = wise_tr * full_reps + wise_ordered[:rem]
    bal_list = sorted(chirla_tr + wise_bal, key=lambda x: _rank(f'{x}'))  # deterministic order
    # Preserve exact multiplicity when sorting
    bal_list = []
    for idx_w, p in enumerate(wise_bal):
        bal_list.append((_rank(f'w:{idx_w}:{p}'), p))
    for idx_c, p in enumerate(chirla_tr):
        bal_list.append((_rank(f'c:{idx_c}:{p}'), p))
    bal_list = [p for _, p in sorted(bal_list)]

    bal_txt = (subset_dir / 'train_balanced.txt').resolve()
    atomic(bal_txt, ('\n'.join(bal_list) + '\n').encode('utf-8'))
    bal_yaml = (subset_dir / 'train_balanced.yaml').resolve()
    atomic(bal_yaml, yaml.safe_dump({
        'path': str(subset_dir.resolve()),
        'train': str(bal_txt),
        'val': str(Path(val_combined_txt).resolve()),
        'names': {0: 'person'},
    }, sort_keys=False).encode('utf-8'))

    return dict(
        natural=dict(
            txt=str(nat_txt), yaml=str(nat_yaml), txt_sha256=digest(nat_txt),
            chirla_entries=len(chirla_tr), wisenet_entries=len(wise_tr), total_entries=len(nat_list),
            wisenet_share=round(len(wise_tr) / len(nat_list), 4),
        ),
        balanced=dict(
            txt=str(bal_txt), yaml=str(bal_yaml), txt_sha256=digest(bal_txt),
            chirla_entries=len(chirla_tr), wisenet_entries=len(wise_bal), total_entries=len(bal_list),
            wisenet_share=round(len(wise_bal) / len(bal_list), 4),
            wisenet_repeat_factor=round(len(wise_bal) / len(wise_tr), 3),
        ),
    )


def build_stage_train_args(
    stage, data_yaml, project_dir, run_name, *,
    imgsz=640, batch=16, nbs=32, seed=42, device=0, workers=2,
    amp=True, cos_lr=True, optimizer='AdamW', weight_decay=5e-4,
    stage_a_epochs=3, stage_a_lr=2e-4, stage_a_freeze=10,
    stage_b_epochs=45, stage_b_lr=5e-5, stage_b_freeze=0,
    patience=12, save_period=5, cache=False,
):
    """Build Ultralytics-compatible train() kwargs for Stage A (conservative) or Stage B (full fine-tune)."""
    if optimizer == 'auto':
        raise Stop('BLOCKED', 'Không được dùng optimizer="auto" vì Ultralytics sẽ tự ghi đè lr0/momentum.')
    if stage not in ('stage_a', 'stage_b'):
        raise ValueError(f'Unknown stage: {stage}')

    common = dict(
        data=str(data_yaml),
        project=str(project_dir),
        name=str(run_name),
        exist_ok=True,
        imgsz=int(imgsz),
        batch=int(batch),
        nbs=int(nbs),
        device=device,
        workers=int(workers),
        seed=int(seed),
        deterministic=True,
        optimizer=optimizer,
        weight_decay=float(weight_decay),
        cos_lr=bool(cos_lr),
        amp=bool(amp),
        single_cls=False,  # dataset already has 1 class (0: person)
        cache=cache,
        val=True,
        save=True,
        plots=True,
        verbose=True,
        # CCTV / indoor person detection safe augmentations (no flipud, no shear/perspective/rotation)
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
    )
    if stage == 'stage_a':
        common.update(
            epochs=int(stage_a_epochs),
            lr0=float(stage_a_lr),
            lrf=0.1,
            warmup_epochs=1.0,
            freeze=int(stage_a_freeze),
            patience=0,  # run full conservative adaptation epochs
            save_period=-1,
            mosaic=0.0,
            close_mosaic=0,
            hsv_h=0.01,
            hsv_s=0.4,
            hsv_v=0.3,
            translate=0.05,
            scale=0.25,
        )
    else:
        common.update(
            epochs=int(stage_b_epochs),
            lr0=float(stage_b_lr),
            lrf=0.05,
            warmup_epochs=3.0,
            freeze=int(stage_b_freeze),
            patience=int(patience),
            save_period=int(save_period),
            mosaic=0.2,
            close_mosaic=min(10, max(1, int(stage_b_epochs) // 4)),
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.35,
            translate=0.08,
            scale=0.35,
        )
    return common


def effective_accumulation(batch, nbs=32):
    """Mirror Ultralytics internal gradient accumulation rule: max(round(nbs / batch), 1)."""
    return max(round(nbs / max(1, int(batch))), 1)


def atomic_sync_file(src, dst):
    """Copy a file to Google Drive / durable storage safely using .tmp + SHA-256 verify + os.replace."""
    src_p, dst_p = Path(src), Path(dst)
    if not src_p.is_file():
        return None
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    src_sha = digest(src_p)
    if dst_p.is_file() and dst_p.stat().st_size == src_p.stat().st_size and digest(dst_p) == src_sha:
        return src_sha
    tmp = dst_p.with_name(dst_p.name + '.sync_tmp')
    try:
        shutil.copy2(src_p, tmp)
        if tmp.stat().st_size != src_p.stat().st_size or digest(tmp) != src_sha:
            raise Stop('ARTIFACT_INVALID', f'Đồng bộ file thất bại (hash không khớp): {src_p} -> {dst_p}')
        os.replace(tmp, dst_p)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return src_sha


def verify_resume_compatibility(meta_path, expected_model, expected_dataset_hash, expected_stage):
    """Verify saved stage_meta.json matches model, dataset_hash, and stage before allowing resume."""
    p = Path(meta_path)
    if not p.is_file():
        return None
    meta = read_json(p)
    if (
        meta.get('model') != expected_model
        or meta.get('dataset_hash') != expected_dataset_hash
        or meta.get('stage') != expected_stage
    ):
        raise Stop(
            'BLOCKED',
            f'Checkpoint không tương thích tại {p}: '
            f'saved=({meta.get("model")}, {meta.get("stage")}, {str(meta.get("dataset_hash"))[:12]}), '
            f'expected=({expected_model}, {expected_stage}, {str(expected_dataset_hash)[:12]})',
        )
    return meta


def select_best_checkpoint_by_val(candidate_evals, baseline_chirla_val=None, chirla_drop_warn=0.03):
    """Select best checkpoint strictly from validation scores using pre-registered 0.5*Macro + 0.5*Combined."""
    if not candidate_evals:
        raise Stop('BLOCKED', 'Không có checkpoint ứng viên nào được đánh giá trên validation.')
    scored = []
    for item in candidate_evals:
        comb = item.get('val_combined_map50_95')
        ch = item.get('val_chirla_map50_95')
        wi = item.get('val_wisenet_map50_95')
        if comb is None or ch is None or wi is None:
            continue
        macro = (ch + wi) / 2.0
        score = 0.5 * macro + 0.5 * comb
        chirla_drop = (baseline_chirla_val - ch) if baseline_chirla_val is not None else None
        warn = bool(chirla_drop is not None and chirla_drop > chirla_drop_warn)
        scored.append(item | dict(
            val_macro_50_50_map50_95=round(macro, 6),
            selection_score=round(score, 6),
            chirla_val_drop=round(chirla_drop, 6) if chirla_drop is not None else None,
            chirla_drop_warning=warn,
        ))
    if not scored:
        raise Stop('BLOCKED', 'Không có checkpoint ứng viên nào có đủ metric val combined/chirla/wisenet.')
    scored.sort(key=lambda r: (-r['selection_score'], -r['val_wisenet_map50_95'], r['checkpoint_name']))
    return scored[0], scored


def compute_before_after_comparison(ft_test_rows, baseline_test_ref=None):
    """Compute exact absolute (pp) and relative (%) improvements of fine-tuned vs COCO baseline."""
    ref = baseline_test_ref or BASELINE_V1_REFERENCE['test']
    by_key = {(r['model'], r['source']): r for r in ft_test_rows}
    summary_rows = []
    domain_rows = []
    for m in FINETUNE_MODELS:
        rc = by_key.get((m, 'combined'))
        rch = by_key.get((m, 'chirla'))
        rwi = by_key.get((m, 'wisenet'))
        if not rc:
            continue
        b = ref.get(m, {})
        b_comb = b.get('combined')
        a_comb = rc.get('map50_95')
        d_abs = round(a_comb - b_comb, 6) if (a_comb is not None and b_comb is not None) else None
        d_rel = round((a_comb - b_comb) * 100.0 / b_comb, 2) if (d_abs is not None and b_comb) else None

        a_macro = round((rch['map50_95'] + rwi['map50_95']) / 2.0, 6) if (rch and rwi) else None
        b_macro = b.get('macro_50_50')
        d_macro = round(a_macro - b_macro, 6) if (a_macro is not None and b_macro is not None) else None

        summary_rows.append(dict(
            model=m.upper(),
            baseline_map50_95=b_comb,
            finetuned_map50_95=a_comb,
            delta_abs=d_abs,
            delta_rel_pct=d_rel,
            baseline_macro_50_50=b_macro,
            finetuned_macro_50_50=a_macro,
            delta_macro_abs=d_macro,
            baseline_precision=b.get('precision'),
            finetuned_precision=rc.get('precision'),
            baseline_recall=b.get('recall'),
            finetuned_recall=rc.get('recall'),
            finetuned_map50=rc.get('map50'),
        ))
        if rch and rwi:
            b_ch, b_wi = b.get('chirla'), b.get('wisenet')
            a_ch, a_wi = rch.get('map50_95'), rwi.get('map50_95')
            domain_rows.append(dict(
                model=m.upper(),
                chirla_before=b_ch,
                chirla_after=a_ch,
                chirla_delta_abs=round(a_ch - b_ch, 6) if (a_ch is not None and b_ch is not None) else None,
                chirla_delta_rel_pct=round((a_ch - b_ch) * 100.0 / b_ch, 2) if (a_ch is not None and b_ch) else None,
                wisenet_before=b_wi,
                wisenet_after=a_wi,
                wisenet_delta_abs=round(a_wi - b_wi, 6) if (a_wi is not None and b_wi is not None) else None,
                wisenet_delta_rel_pct=round((a_wi - b_wi) * 100.0 / b_wi, 2) if (a_wi is not None and b_wi) else None,
            ))
    return summary_rows, domain_rows


def determine_finetune_status(target_models, completed_models, blocked_reason=None):
    if blocked_reason:
        return 'BLOCKED'
    if set(target_models) <= set(completed_models) and set(FINETUNE_MODELS) <= set(completed_models):
        return 'PASS'
    if completed_models:
        return 'PARTIAL'
    return 'BLOCKED'


def format_finetune_report_markdown(
    dataset_info, env_info, config_summary, model_summaries, before_after_rows, domain_rows, overall_status
):
    """Generate FINETUNE_REPORT.md in Vietnamese strictly from measured fine-tuning outputs."""
    def fmt(v, nd=4):
        if v is None:
            return 'N/A'
        return f'{v:.{nd}f}' if isinstance(v, float) else str(v)

    lines = [
        '# BÁO CÁO FINE-TUNING YOLOv8n / YOLOv8m / YOLOv8x TRÊN CHIRLA + WISENET V2',
        '',
        f'- **Trạng thái tổng thể**: `{overall_status}`',
        f'- **Dataset hash**: `{dataset_info.get("dataset_hash")}`',
        f'- **GPU**: `{env_info.get("gpu_name")}` (VRAM: `{env_info.get("gpu_vram_gb")} GB`, CUDA: `{env_info.get("cuda_version")}`)',
        f'- **Phần mềm**: Python `{env_info.get("python")}`, PyTorch `{env_info.get("torch")}`, Ultralytics `{env_info.get("ultralytics")}`',
        '',
        '## 1. Chiến lược Fine-tuning 2 giai đoạn & cấu hình khởi điểm',
        '',
        '- **Khởi tạo**: Official COCO pretrained weights (`yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt`); chuyển detection head từ 80 lớp COCO sang 1 lớp `0: person` (lưu ý: head 1 lớp không còn giữ khả năng nhận diện 79 lớp còn lại).',
        f'- **Giai đoạn A (Conservative adaptation)**: `freeze={config_summary["stage_a_freeze"]}`, `epochs={config_summary["stage_a_epochs"]}`, `optimizer={config_summary["optimizer"]}`, `lr0={config_summary["stage_a_lr"]}`, `mosaic=0.0`, `amp={config_summary["amp"]}`.',
        f'- **Giai đoạn B (Controlled full fine-tuning)**: khởi tạo từ checkpoint tốt của Stage A (optimizer & cosine LR mới, không gọi là resume liên tục cùng optimizer), `freeze={config_summary["stage_b_freeze"]}`, `max_epochs={config_summary["stage_b_max_epochs"]}`, `lr0={config_summary["stage_b_lr"]}`, `weight_decay={config_summary["weight_decay"]}`, `patience={config_summary["patience"]}`, `mosaic=0.2` (tắt ở cuối), `nbs={config_summary["nbs"]}`.',
        f'- **Phân bố dữ liệu train**: `{"Balanced 60/40" if config_summary["use_domain_balancing"] else "Natural (80.6% CHIRLA / 19.4% WiseNET)"}`.',
        '- **Quy tắc chọn checkpoint**: `0.5 * Macro_50_50_val_mAP50_95 + 0.5 * Combined_val_mAP50_95` trên tập validation; tuyệt đối không dùng tập test để chỉnh siêu tham số.',
        '',
        '## 2. So sánh trước và sau Fine-tuning (Test Combined)',
        '',
        '| Model | Baseline mAP50-95 | Fine-tuned mAP50-95 | Delta (pp) | Delta (%) | Baseline Macro 50/50 | FT Macro 50/50 | FT mAP50 | FT P / R |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in before_after_rows:
        lines.append(
            f"| {r['model']} | {fmt(r['baseline_map50_95'])} | {fmt(r['finetuned_map50_95'])} | "
            f"{fmt(r['delta_abs'])} | {fmt(r['delta_rel_pct'], 2)}% | {fmt(r['baseline_macro_50_50'])} | "
            f"{fmt(r['finetuned_macro_50_50'])} | {fmt(r['finetuned_map50'])} | "
            f"{fmt(r['finetuned_precision'])} / {fmt(r['finetuned_recall'])} |"
        )

    lines += [
        '',
        '## 3. So sánh theo từng Domain (CHIRLA vs WiseNET — Test mAP50-95)',
        '',
        '| Model | CHIRLA Before | CHIRLA After | CHIRLA Delta | WiseNET Before | WiseNET After | WiseNET Delta | WiseNET Rel (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in domain_rows:
        lines.append(
            f"| {r['model']} | {fmt(r['chirla_before'])} | {fmt(r['chirla_after'])} | {fmt(r['chirla_delta_abs'])} | "
            f"{fmt(r['wisenet_before'])} | {fmt(r['wisenet_after'])} | {fmt(r['wisenet_delta_abs'])} | {fmt(r['wisenet_delta_rel_pct'], 2)}% |"
        )

    lines += [
        '',
        '## 4. Chi tiết huấn luyện và checkpoint đã chọn',
        '',
        '| Model | Stage hoàn tất | Physical Batch / Accum | Stage B Epochs | Best Val Score | Test mAP50-95 | Duration (min) | Selected Checkpoint |',
        '|---|---|---|---:|---:|---:|---:|---|',
    ]
    for s in model_summaries:
        lines.append(
            f"| {s['model'].upper()} | {s.get('stage_completed')} | {s.get('physical_batch')} / {s.get('accumulate')}x | "
            f"{s.get('stage_b_epochs_ran')} | {fmt(s.get('best_val_selection_score'))} | {fmt(s.get('test_combined_map50_95'))} | "
            f"{fmt(s.get('duration_minutes'), 1)} | `{s.get('selected_checkpoint')}` |"
        )

    lines += [
        '',
        '## 5. Lưu ý về Catastrophic Forgetting và giới hạn',
        '',
        '- Các hyperparameter trên là cấu hình khởi điểm có cơ sở khoa học, không tuyên bố là tối ưu tuyệt đối nếu chưa thử nghiệm mở rộng.',
        '- Dataset CHIRLA + WiseNET V2 chỉ chứa **positive images** (`negative = 0`), chưa đo tỷ lệ false positive trên cảnh hoàn toàn trống.',
        '- Không khẳng định loại bỏ hoàn toàn catastrophic forgetting nếu chưa đánh giá trên tập person validation ngoài miền độc lập (ví dụ COCO person val).',
    ]
    return '\n'.join(lines) + '\n'
