"""YOLOv8n/m/x COCO pretrained baseline helpers (read-only on locked Dataset V2)."""
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import yaml

from .core import Stop, atomic, digest, fingerprint, read_json, save

MODELS = ('yolov8n.pt', 'yolov8m.pt', 'yolov8x.pt')
SUBSETS = (
    ('val', 'combined'),
    ('val', 'chirla'),
    ('val', 'wisenet'),
    ('test', 'combined'),
    ('test', 'chirla'),
    ('test', 'wisenet'),
)


def _is_dataset_root(path: Path) -> bool:
    return (
        (path / 'data.yaml').is_file()
        and (path / 'images').is_dir()
        and (path / 'labels').is_dir()
        and (path / 'metadata').is_dir()
    )


def _lock_path(root: Path):
    for rel in ('metadata/dataset_lock.json', 'metadata/lock.json'):
        p = root / rel
        if p.is_file():
            return p
    return None


def discover_locked_dataset(input_root, explicit_root=None, expected_hash=None):
    """Find a locked Dataset V2 root under Kaggle Input; never fall back to unlocked candidates or demos."""
    if explicit_root:
        root = Path(explicit_root)
        if not _is_dataset_root(root):
            raise Stop('BLOCKED', f'DATASET_ROOT không hợp lệ (thiếu data.yaml/images/labels/metadata): {root}')
        lp = _lock_path(root)
        if lp is None:
            raise Stop('BLOCKED', f'DATASET_ROOT chưa được khóa (thiếu metadata/dataset_lock.json): {root}')
        return _inspect_locked_root(root, lp, expected_hash)

    base = Path(input_root)
    if not base.is_dir():
        raise Stop('BLOCKED', f'Không tìm thấy thư mục Kaggle Input: {base}. Hãy gắn Output của Notebook 01 qua Add Input.')

    prune = {'images', 'labels', 'previews', 'shards', '.git', '__pycache__'}
    found_locked = []
    found_unlocked = []
    frontier = [base]
    for depth in range(8):
        nxt = []
        for cur in frontier:
            if _is_dataset_root(cur):
                lp = _lock_path(cur)
                if lp is not None:
                    found_locked.append((cur, lp))
                else:
                    found_unlocked.append(cur)
                continue
            if depth < 7:
                try:
                    children = sorted(cur.iterdir())
                except OSError:
                    continue
                for child in children:
                    if child.is_dir() and not child.is_symlink() and child.name not in prune:
                        nxt.append(child)
        frontier = nxt

    if not found_locked:
        hint = (
            f' Tìm thấy {len(found_unlocked)} thư mục candidate chưa khóa ({[str(p) for p in found_unlocked[:3]]}) — '
            'không sử dụng candidate chưa có dataset_lock.json.'
            if found_unlocked else ''
        )
        raise Stop(
            'BLOCKED',
            'Không tìm thấy Dataset V2 đã khóa dưới /kaggle/input/. '
            'Hãy dùng Add Input -> Notebook Outputs -> chọn Output của Notebook 01 V2 (hoặc đặt DATASET_ROOT).'
            + hint,
        )

    # Prefer schema=2 (V2 locked) over legacy v1 lock.json when both are mounted
    parsed = []
    for root, lp in found_locked:
        lock = read_json(lp)
        schema = lock.get('schema', 1)
        parsed.append((root, lp, lock, schema))

    if expected_hash:
        matched = [item for item in parsed if item[2].get('dataset_hash') == expected_hash]
        if len(matched) == 1:
            return _inspect_locked_root(matched[0][0], matched[0][1], expected_hash)
        if not matched:
            raise Stop('BLOCKED', f'Không tìm thấy dataset khớp EXPECTED_DATASET_HASH={expected_hash}.')
        parsed = matched

    v2_only = [item for item in parsed if item[3] >= 2]
    candidates = v2_only if v2_only else parsed
    if len(candidates) > 1:
        paths = ', '.join(f"{r} (hash={lk.get('dataset_hash', 'N/A')[:12]})" for r, _, lk, _ in candidates)
        raise Stop(
            'BLOCKED',
            f'Phát hiện nhiều dataset đã khóa hợp lệ: {paths}. '
            'Hãy đặt biến DATASET_ROOT rõ ràng để tránh chọn nhầm phiên bản.',
        )

    root, lp, _, _ = candidates[0]
    return _inspect_locked_root(root, lp, expected_hash)


def _inspect_locked_root(root: Path, lock_file: Path, expected_hash=None):
    lock = read_json(lock_file)
    dataset_hash = lock.get('dataset_hash')
    if not dataset_hash:
        raise Stop('BLOCKED', f'dataset_lock.json thiếu dataset_hash: {lock_file}')
    if expected_hash and dataset_hash != expected_hash:
        raise Stop('BLOCKED', f'dataset_hash không khớp: thực tế={dataset_hash}, kỳ vọng={expected_hash}')
    data_yaml = yaml.safe_load((root / 'data.yaml').read_text(encoding='utf-8'))
    names = data_yaml.get('names') if isinstance(data_yaml, dict) else None
    if names not in ({0: 'person'}, ['person']):
        raise Stop('BLOCKED', f'data.yaml không khớp bài toán 1 lớp 0: person (thực tế: {names})')
    manifest_csv = root / 'metadata/dataset_manifest.csv'
    if not manifest_csv.is_file():
        raise Stop('BLOCKED', f'Thiếu metadata/dataset_manifest.csv trong {root}')
    qa_status = read_json(root / 'metadata/qa_status.json') if (root / 'metadata/qa_status.json').is_file() else {}
    build_meta = read_json(root / 'metadata/build.json') if (root / 'metadata/build.json').is_file() else {}
    return dict(
        root=str(root),
        lock_file=str(lock_file),
        schema=lock.get('schema', 1),
        dataset_hash=dataset_hash,
        candidate_id=lock.get('candidate_id'),
        run_key=lock.get('run_key'),
        visual_review_status=lock.get('visual_review_status') or qa_status.get('visual', 'UNKNOWN'),
        structural_qa=qa_status.get('structural', 'UNKNOWN'),
        names={0: 'person'},
        build_code_id=build_meta.get('code_id'),
    )


def validate_dataset_samples(dataset_root, sample_check_limit=24):
    """Verify val/test are non-empty, images readable, and YOLO labels valid class 0 only."""
    import cv2

    root = Path(dataset_root)
    manifest_path = root / 'metadata/dataset_manifest.csv'
    rows = []
    with manifest_path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            rows.append(row)

    counts = Counter((r['source'], r['split']) for r in rows)
    split_totals = Counter(r['split'] for r in rows)
    if split_totals['val'] == 0 or split_totals['test'] == 0:
        raise Stop('BLOCKED', f'Tập val hoặc test rỗng: val={split_totals["val"]}, test={split_totals["test"]}')

    # Verify every val/test image & label file exists on disk
    eval_rows = [r for r in rows if r['split'] in ('val', 'test')]
    for r in eval_rows:
        im_p = root / r['image']
        lb_p = root / r['label']
        if not im_p.is_file() or not lb_p.is_file():
            raise Stop('BLOCKED', f'Thiếu ảnh hoặc nhãn trên đĩa: {r["image"]} / {r["label"]}')

    # Decode & parse a deterministic stratified sample across sources and val/test
    step = max(1, len(eval_rows) // max(1, sample_check_limit))
    checked = eval_rows[::step][:sample_check_limit]
    for r in checked:
        im_p = root / r['image']
        lb_p = root / r['label']
        img = cv2.imread(str(im_p))
        if img is None or img.size == 0:
            raise Stop('BLOCKED', f'Không đọc được ảnh: {im_p}')
        lines = [ln.strip() for ln in lb_p.read_text(encoding='utf-8').splitlines() if ln.strip()]
        if not lines:
            raise Stop('BLOCKED', f'Nhãn YOLO rỗng trong positive-only dataset: {lb_p}')
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5 or parts[0] != '0':
                raise Stop('BLOCKED', f'Nhãn YOLO không hợp lệ hoặc khác class 0 tại {lb_p}: {ln}')
            vals = [float(x) for x in parts[1:]]
            if not all(math.isfinite(v) for v in vals) or not (0.0 <= vals[0] <= 1.0 and 0.0 <= vals[1] <= 1.0 and vals[2] > 0 and vals[3] > 0):
                raise Stop('BLOCKED', f'Tọa độ bbox ngoài [0,1] tại {lb_p}: {ln}')

    return dict(
        total_images=len(rows),
        total_boxes=sum(int(r['bbox_count']) for r in rows),
        by_split=dict(split_totals),
        by_source_split={f'{s}/{sp}': n for (s, sp), n in sorted(counts.items())},
        checked_samples=len(checked),
    )


def build_subset_manifests(dataset_root, out_dir):
    """Build read-only-safe .txt image lists and temporary YOLO YAML files under out_dir/subsets/."""
    root = Path(dataset_root).resolve()
    subset_dir = Path(out_dir) / 'subsets'
    subset_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with (root / 'metadata/dataset_manifest.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            rows.append(row)

    grouped = defaultdict(list)
    box_totals = Counter()
    for r in rows:
        sp = r['split']
        src = r['source']
        if sp not in ('val', 'test'):
            continue
        im_abs = (root / r['image']).as_posix()
        grouped[sp, 'combined'].append(im_abs)
        grouped[sp, src].append(im_abs)
        box_totals[sp, 'combined'] += int(r['bbox_count'])
        box_totals[sp, src] += int(r['bbox_count'])

    # Strict disjointness & exact partition check
    for sp in ('val', 'test'):
        c_set = set(grouped[sp, 'chirla'])
        w_set = set(grouped[sp, 'wisenet'])
        all_set = set(grouped[sp, 'combined'])
        if c_set & w_set:
            raise Stop('BLOCKED', f'CHIRLA và WiseNET giao nhau trong split {sp}: {len(c_set & w_set)} ảnh')
        if c_set | w_set != all_set:
            raise Stop('BLOCKED', f'Hợp CHIRLA + WiseNET không khớp split {sp} tổng hợp')
        if not c_set or not w_set:
            raise Stop('BLOCKED', f'Thiếu nguồn CHIRLA hoặc WiseNET trong split {sp}')

    specs = {}
    for sp, src in SUBSETS:
        key = f'{sp}_{src}'
        img_list = sorted(grouped[sp, src])
        txt_path = (subset_dir / f'{key}.txt').resolve()
        atomic(txt_path, ('\n'.join(img_list) + '\n').encode('utf-8'))
        yaml_path = (subset_dir / f'{key}.yaml').resolve()
        doc = {
            'path': str(subset_dir.resolve()),
            'train': str(txt_path),
            'val': str(txt_path),
            'test': str(txt_path),
            'names': {0: 'person'},
        }
        atomic(yaml_path, yaml.safe_dump(doc, sort_keys=False).encode('utf-8'))
        specs[key] = dict(
            split=sp,
            source=src,
            images=len(img_list),
            gt_boxes=box_totals[sp, src],
            txt=str(txt_path),
            yaml=str(yaml_path),
            txt_sha256=digest(txt_path),
        )
    return specs


def select_speed_benchmark_images(dataset_root, out_dir, target_count=200, seed=42):
    """Deterministically select a fixed representative list of test images for fair speed benchmarking."""
    root = Path(dataset_root).resolve()
    subset_dir = Path(out_dir) / 'subsets'
    subset_dir.mkdir(parents=True, exist_ok=True)
    by_src = defaultdict(list)
    with (root / 'metadata/dataset_manifest.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if r['split'] == 'test':
                by_src[r['source']].append((root / r['image']).as_posix())

    def _rank(v):
        return hashlib.sha256(f'{seed}:{v}'.encode()).hexdigest()

    total_test = sum(len(v) for v in by_src.values())
    n = min(target_count, total_test)
    picked = []
    for src in sorted(by_src):
        pool = sorted(by_src[src], key=_rank)
        share = max(1, round(n * len(pool) / total_test)) if total_test else 0
        picked.extend(pool[:share])
    # Trim or top up deterministically to exact n
    picked_set = set(picked)
    if len(picked) > n:
        picked = sorted(picked, key=_rank)[:n]
    elif len(picked) < n:
        rest = sorted([p for v in by_src.values() for p in v if p not in picked_set], key=_rank)
        picked.extend(rest[:n - len(picked)])
    picked = sorted(picked)
    txt = subset_dir / f'speed_benchmark_{len(picked)}.txt'
    atomic(txt, ('\n'.join(picked) + '\n').encode('utf-8'))
    return picked, str(txt), digest(txt)


def eval_cache_key(dataset_hash, model_name, model_sha256, subset_key, subset_sha256, eval_cfg, env_versions):
    return fingerprint(dict(
        dataset_hash=dataset_hash,
        model_name=model_name,
        model_sha256=model_sha256,
        subset_key=subset_key,
        subset_sha256=subset_sha256,
        eval_cfg=eval_cfg,
        env_versions=env_versions,
    ))


def load_cached_result(result_path, expected_key):
    p = Path(result_path)
    if not p.is_file():
        return None
    data = read_json(p)
    if data.get('cache_key') == expected_key and data.get('status') == 'PASS':
        return data
    return None


def compute_macro_50_50(rows):
    """Compute supplemental equal-weight 50/50 macro averages across CHIRLA and WiseNET per (model, split)."""
    index = {(r['model'], r['split'], r['source']): r for r in rows}
    macros = []
    for model in sorted({r['model'] for r in rows}):
        for sp in ('val', 'test'):
            c = index.get((model, sp, 'chirla'))
            w = index.get((model, sp, 'wisenet'))
            if not c or not w:
                continue
            def avg(field):
                a, b = c.get(field), w.get(field)
                return round((a + b) / 2.0, 6) if a is not None and b is not None else None
            macros.append(dict(
                model=model,
                split=sp,
                source='macro_50_50_supplemental',
                images=c['images'] + w['images'],
                gt_boxes=c['gt_boxes'] + w['gt_boxes'],
                precision=avg('precision'),
                recall=avg('recall'),
                f1=avg('f1'),
                map50=avg('map50'),
                map50_95=avg('map50_95'),
                note='Trung bình 50/50 bổ sung giữa CHIRLA và WiseNET (không thay thế Combined micro mAP)',
            ))
    return macros


def compute_f1(precision, recall):
    if precision is None or recall is None:
        return None
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0 else 0.0


def determine_overall_status(models, subsets, completed_pairs, speed_completed, blocked_reason=None):
    if blocked_reason:
        return 'BLOCKED'
    expected_pairs = {(m, f'{sp}_{src}') for m in models for sp, src in subsets}
    if expected_pairs <= set(completed_pairs) and set(models) <= set(speed_completed):
        return 'PASS'
    return 'PARTIAL'


def package_locked_dataset_zip(dataset_root, zip_path, manifest_path, reserve_bytes=1_000_000_000):
    """Stream-package a locked V2 dataset into a single ZIP64 archive without intermediate copies."""
    root = Path(dataset_root).resolve()
    lp = _lock_path(root)
    if not _is_dataset_root(root) or lp is None:
        raise Stop('BLOCKED', f'Không thể đóng gói dataset chưa khóa hoặc thiếu cấu trúc: {root}')
    info = _inspect_locked_root(root, lp)
    sample_audit = validate_dataset_samples(root, sample_check_limit=24)

    # Collect strictly required dataset files (no AVIs, no WiseNET data.zip, no candidate/audit caches)
    members = []
    for top_file in ('data.yaml', 'DATASET_REPORT.md'):
        p = root / top_file
        if p.is_file():
            members.append((p, f'dataset/{top_file}'))
    for sub in ('images/train', 'images/val', 'images/test', 'labels/train', 'labels/val', 'labels/test', 'metadata'):
        sub_dir = root / sub
        if not sub_dir.is_dir():
            raise Stop('BLOCKED', f'Thiếu thư mục bắt buộc trong dataset: {sub_dir}')
        for p in sorted(sub_dir.rglob('*')):
            if p.is_file():
                if p.suffix.lower() in ('.avi', '.zip', '.mp4', '.mkv'):
                    continue
                rel = p.relative_to(root).as_posix()
                members.append((p, f'dataset/{rel}'))

    total_bytes = sum(p.stat().st_size for p, _ in members)
    zip_dest = Path(zip_path)
    zip_dest.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(zip_dest.parent).free
    if free_bytes < total_bytes + reserve_bytes:
        raise Stop(
            'BLOCKED',
            f'Không đủ dung lượng ổ đĩa để tạo ZIP: cần ~{(total_bytes + reserve_bytes)/(1024**3):.2f} GB, '
            f'còn trống {free_bytes/(1024**3):.2f} GB.',
        )

    pending = zip_dest.with_name(zip_dest.name + '.part')
    stored_exts = {'.jpg', '.jpeg', '.png', '.webp'}
    try:
        with zipfile.ZipFile(pending, 'w', allowZip64=True) as zf:
            for src_path, arcname in members:
                comp = zipfile.ZIP_STORED if src_path.suffix.lower() in stored_exts else zipfile.ZIP_DEFLATED
                zf.write(src_path, arcname=arcname, compress_type=comp)
        # Verify archive readability and member count
        with zipfile.ZipFile(pending, 'r') as zf:
            names = zf.namelist()
            if len(names) != len(members):
                raise Stop('BLOCKED', f'Số file trong ZIP ({len(names)}) không khớp dự kiến ({len(members)})')
        os.replace(pending, zip_dest)
    finally:
        if pending.exists():
            pending.unlink(missing_ok=True)

    zip_sha = digest(zip_dest, 'sha256')
    zip_size = zip_dest.stat().st_size
    img_counts = {
        sp: sum(1 for _, arc in members if arc.startswith(f'dataset/images/{sp}/'))
        for sp in ('train', 'val', 'test')
    }
    lbl_counts = {
        sp: sum(1 for _, arc in members if arc.startswith(f'dataset/labels/{sp}/'))
        for sp in ('train', 'val', 'test')
    }
    pkg_manifest = dict(
        schema=1,
        zip_name=zip_dest.name,
        zip_size_bytes=zip_size,
        zip_size_gb=round(zip_size / (1024 ** 3), 3),
        zip_sha256=zip_sha,
        archive_prefix='dataset',
        total_files=len(members),
        dataset_hash=info['dataset_hash'],
        candidate_id=info.get('candidate_id'),
        run_key=info.get('run_key'),
        visual_review_status=info.get('visual_review_status'),
        image_counts=img_counts,
        label_counts=lbl_counts,
        verified_counts=sample_audit,
    )
    save(Path(manifest_path), pkg_manifest)
    return pkg_manifest


def safe_extract_dataset_zip(
    zip_path, extract_dir, package_manifest_path=None, expected_dataset_hash=None, reserve_bytes=1_000_000_000
):
    """Verify ZIP integrity + Zip-Slip safety + disk space, then extract and validate Dataset V2."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise Stop('BLOCKED', f'Không tìm thấy file ZIP: {zp}')

    if package_manifest_path and Path(package_manifest_path).is_file():
        pkg_meta = read_json(Path(package_manifest_path))
        expected_zip_sha = pkg_meta.get('zip_sha256')
        if expected_zip_sha:
            actual_zip_sha = digest(zp, 'sha256')
            if actual_zip_sha != expected_zip_sha:
                raise Stop(
                    'BLOCKED',
                    f'SHA-256 của ZIP không khớp package_manifest.json! thực tế={actual_zip_sha}, kỳ vọng={expected_zip_sha}',
                )
        if not expected_dataset_hash and pkg_meta.get('dataset_hash'):
            expected_dataset_hash = pkg_meta['dataset_hash']

    dest = Path(extract_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zp, 'r') as zf:
        infos = zf.infolist()
        total_uncompressed = 0
        for item in infos:
            # Reject symlinks (Unix mode 0o120000)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise Stop('BLOCKED', f'ZIP chứa symlink không an toàn: {item.filename}')
            p = PurePosixPath(item.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in item.filename or ':' in item.filename:
                raise Stop('BLOCKED', f'ZIP chứa đường dẫn nguy hiểm (Zip Slip): {item.filename}')
            target = (dest / Path(*p.parts)).resolve()
            if not target.is_relative_to(dest):
                raise Stop('BLOCKED', f'Đường dẫn giải nén vượt ngoài thư mục đích: {item.filename}')
            total_uncompressed += item.file_size

        free_bytes = shutil.disk_usage(dest).free
        if free_bytes < total_uncompressed + reserve_bytes:
            raise Stop(
                'BLOCKED',
                f'Không đủ dung lượng đĩa Colab để giải nén: cần ~{(total_uncompressed + reserve_bytes)/(1024**3):.2f} GB, '
                f'còn trống {free_bytes/(1024**3):.2f} GB.',
            )

        for item in infos:
            zf.extract(item, path=dest)

    info = discover_locked_dataset(dest, expected_hash=expected_dataset_hash)
    sample_audit = validate_dataset_samples(info['root'], sample_check_limit=24)
    info['verified_counts'] = sample_audit
    return info


def write_colab_data_yaml(dataset_root, out_yaml_path):
    """Write a runtime YOLO data.yaml pointing to the extracted dataset without modifying dataset_root."""
    root = Path(dataset_root).resolve()
    doc = {
        'path': str(root),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {0: 'person'},
    }
    target = Path(out_yaml_path)
    atomic(target, yaml.safe_dump(doc, sort_keys=False).encode('utf-8'))
    return str(target.resolve())


def format_report_markdown(
    dataset_info, env_info, eval_cfg, model_specs, eval_rows, macro_rows, speed_rows,
    overall_status, sanity_summary, vis_conf=0.25,
):
    """Generate BASELINE_REPORT.md in academic Vietnamese strictly from measured results."""
    def fmt(v, nd=4):
        if v is None:
            return 'N/A'
        return f'{v:.{nd}f}' if isinstance(v, float) else str(v)

    by_key = {(r['model'], r['split'], r['source']): r for r in eval_rows}
    macro_key = {(r['model'], r['split']): r for r in macro_rows}
    speed_key = {r['model']: r for r in speed_rows}
    spec_key = {r['model']: r for r in model_specs}

    lines = [
        '# BÁO CÁO BASELINE COCO PRETRAINED — YOLOv8n / YOLOv8m / YOLOv8x',
        '',
        f'- **Trạng thái tổng thể**: `{overall_status}`',
        f'- **Dataset**: `{dataset_info["root"]}`',
        f'- **Dataset hash**: `{dataset_info["dataset_hash"]}`',
        f'- **Visual review của dataset**: `{dataset_info.get("visual_review_status", "UNKNOWN")}`',
        '',
        '## 1. Mục tiêu baseline',
        '',
        'Đánh giá hiệu năng nền (zero-shot COCO pretrained, không fine-tune) của ba mô hình `yolov8n.pt`, `yolov8m.pt`, `yolov8x.pt` cho bài toán phát hiện người một lớp (`0: person`) trên bộ dữ liệu CHIRLA + WiseNET V2, làm mốc so sánh cho giai đoạn fine-tuning và lượng tử hóa tiếp theo.',
        '',
        '## 2. Dataset và Dataset Hash',
        '',
        f'- Đường dẫn mount: `{dataset_info["root"]}`',
        f'- `dataset_hash`: `{dataset_info["dataset_hash"]}`',
        f'- `candidate_id`: `{dataset_info.get("candidate_id")}`',
        f'- `run_key`: `{dataset_info.get("run_key")}`',
        '- Quy mô: chỉ chứa **positive images** (`negative = 0`), giữ nguyên độ phân giải gốc, class duy nhất `0: person`.',
        '',
        '## 3. Môi trường Kaggle & 4. Phiên bản thư viện',
        '',
        f'- GPU: `{env_info.get("gpu_name", "N/A")}` (VRAM: `{env_info.get("gpu_vram_gb", "N/A")} GB`, số GPU: `{env_info.get("gpu_count", 0)}`, CUDA: `{env_info.get("cuda_version", "N/A")}`)',
        f'- Python: `{env_info.get("python")}` | PyTorch: `{env_info.get("torch")}` | Ultralytics: `{env_info.get("ultralytics")}` | OpenCV: `{env_info.get("cv2")}` | NumPy: `{env_info.get("numpy")}`',
        f'- Platform: `{env_info.get("platform")}`',
        '',
        '## 5. Cấu hình mô hình',
        '',
        '| Model | Checkpoint | Parameters | Weights (MB) | GFLOPs | Input | Precision | GPU |',
        '|---|---|---:|---:|---:|---:|---|---|',
    ]
    for m in MODELS:
        s = spec_key.get(m, {})
        lines.append(
            f"| {m.replace('.pt','').upper()} | `{m}` | {fmt(s.get('parameters'), 0)} | {fmt(s.get('weights_mb'), 2)} | "
            f"{fmt(s.get('gflops'), 2)} | {s.get('imgsz', eval_cfg['imgsz'])} | {s.get('precision', 'FP32')} | {s.get('gpu', 'N/A')} |"
        )

    lines += [
        '',
        '## 6. Evaluation Protocol & Kiểm tra class `0: person`',
        '',
        f"- `imgsz={eval_cfg['imgsz']}`, `device={eval_cfg['device']}`, `seed={eval_cfg['seed']}`, `conf={eval_cfg['val_conf']}`, `iou={eval_cfg['val_iou']}`, `classes=[0]`, `single_cls=False`, `augment={eval_cfg['use_tta']}`, `half={eval_cfg['use_fp16']}` (FP32).",
        '- Không bật `single_cls=True` để tránh ép 79 lớp không phải người của COCO thành `person`.',
        f"- Kết quả sanity check class person: `{json.dumps(sanity_summary, ensure_ascii=False)}`.",
        f'- Lưu ý visualization: ảnh minh họa dùng ngưỡng hiển thị `VIS_CONF={vis_conf}`, khác với `VAL_CONF={eval_cfg["val_conf"]}` dùng để tính AP.',
        '',
        '## 7. Kết quả Validation',
        '',
        '| Model | Subset | Images | GT Boxes | Precision | Recall | F1 | mAP50 | mAP50-95 | Pre/Inf/Post (ms) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for m in MODELS:
        for src in ('combined', 'chirla', 'wisenet'):
            r = by_key.get((m, 'val', src))
            if r:
                spd = f"{fmt(r.get('preprocess_ms'),2)}/{fmt(r.get('inference_ms'),2)}/{fmt(r.get('postprocess_ms'),2)}"
                lines.append(
                    f"| {m} | val/{src} | {r['images']} | {r['gt_boxes']} | {fmt(r.get('precision'))} | "
                    f"{fmt(r.get('recall'))} | {fmt(r.get('f1'))} | {fmt(r.get('map50'))} | {fmt(r.get('map50_95'))} | {spd} |"
                )
        mc = macro_key.get((m, 'val'))
        if mc:
            lines.append(
                f"| {m} | val/macro_50_50 (bổ sung) | {mc['images']} | {mc['gt_boxes']} | {fmt(mc.get('precision'))} | "
                f"{fmt(mc.get('recall'))} | {fmt(mc.get('f1'))} | {fmt(mc.get('map50'))} | {fmt(mc.get('map50_95'))} | — |"
            )

    lines += [
        '',
        '## 8. Kết quả Test (Chính thức)',
        '',
        '| Model | Parameters | mAP50 | mAP50-95 | Precision | Recall | E2E Latency (ms) | E2E FPS | Peak VRAM (MB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for m in MODELS:
        r = by_key.get((m, 'test', 'combined'), {})
        sp = speed_key.get(m, {})
        s = spec_key.get(m, {})
        lines.append(
            f"| {m.replace('.pt','').upper()} | {fmt(s.get('parameters'), 0)} | {fmt(r.get('map50'))} | "
            f"{fmt(r.get('map50_95'))} | {fmt(r.get('precision'))} | {fmt(r.get('recall'))} | "
            f"{fmt(sp.get('e2e_mean_ms'), 2)} | {fmt(sp.get('e2e_fps'), 2)} | {fmt(sp.get('peak_vram_mb'), 1)} |"
        )

    lines += [
        '',
        '## 9. So sánh CHIRLA vs WiseNET (Test)',
        '',
        '| Model | CHIRLA mAP50-95 | WiseNET mAP50-95 | Combined mAP50-95 (Micro) | Macro 50/50 (Bổ sung) |',
        '|---|---:|---:|---:|---:|',
    ]
    for m in MODELS:
        rc = by_key.get((m, 'test', 'chirla'), {})
        rw = by_key.get((m, 'test', 'wisenet'), {})
        ra = by_key.get((m, 'test', 'combined'), {})
        rm = macro_key.get((m, 'test'), {})
        lines.append(
            f"| {m.replace('.pt','').upper()} | {fmt(rc.get('map50_95'))} | {fmt(rw.get('map50_95'))} | "
            f"{fmt(ra.get('map50_95'))} | {fmt(rm.get('map50_95'))} |"
        )

    lines += [
        '',
        '## 10. So sánh tốc độ Inference và Peak VRAM (Batch=1, FP32, imgsz=640)',
        '',
        '| Model | Forward Mean (ms) | Forward FPS | E2E Mean (ms) | E2E Median (ms) | E2E P95 (ms) | E2E FPS | Peak VRAM (MB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for m in MODELS:
        sp = speed_key.get(m, {})
        lines.append(
            f"| {m.replace('.pt','').upper()} | {fmt(sp.get('forward_mean_ms'), 2)} | {fmt(sp.get('forward_fps'), 2)} | "
            f"{fmt(sp.get('e2e_mean_ms'), 2)} | {fmt(sp.get('e2e_median_ms'), 2)} | {fmt(sp.get('e2e_p95_ms'), 2)} | "
            f"{fmt(sp.get('e2e_fps'), 2)} | {fmt(sp.get('peak_vram_mb'), 1)} |"
        )

    lines += [
        '',
        '*Ghi chú*: Số liệu tốc độ đo riêng trên một GPU Kaggle T4 ở FP32 batch=1; không suy diễn cho GPU/thiết bị biên khác. Forward FPS thuần không phải E2E FPS toàn pipeline.',
        '',
        '## 11. Phân tích Accuracy / Latency Trade-off',
        '',
        'Xem biểu đồ `figures/06_accuracy_vs_latency_scatter.png` và các bảng mục 8–10 để đối chiếu đánh đổi giữa `mAP50-95` (Combined, CHIRLA, WiseNET) và độ trễ `E2E Mean (ms)` trên cùng phần cứng T4.',
        '',
        '## 12. Các trường hợp mô hình nhận diện tốt và kém',
        '',
        'Xem ảnh đối chiếu trực quan (Ground Truth vs YOLOv8n vs YOLOv8m vs YOLOv8x tại `VIS_CONF=0.25`) trong thư mục `predictions/`, bao gồm các trường hợp người nhỏ, đông người, dự đoán thiếu (FN) và dự đoán thừa (FP).',
        '',
        '## 13. Hạn chế của dữ liệu và thực nghiệm baseline',
        '',
        '- Dataset CHIRLA + WiseNET V2 **chỉ chứa positive images** (`negative = 0`), nên chưa đánh giá đầy đủ tỷ lệ false positive trên khung hình hoàn toàn trống.',
        '- CHIRLA có bước khởi tạo nhãn bằng YOLOv8x trước khi chỉnh tay, tiềm ẩn thiên lệch nhẹ có lợi cho họ YOLOv8 trên tập CHIRLA.',
        '- WiseNET thiếu `SmartCamera_6` và CHIRLA test thiếu `camera_6`/`camera_7`.',
        f'- Trạng thái kiểm tra trực quan thủ công của dataset: `{dataset_info.get("visual_review_status", "UNKNOWN")}`.',
        '',
        '## 14. Kết luận trước khi fine-tune',
        '',
        'Các chỉ số trong bảng mục 7–10 thiết lập mốc COCO pretrained chính thức (đã khóa theo `dataset_hash` và cấu hình đánh giá cố định) để đo mức cải thiện thực tế sau fine-tuning ở giai đoạn Notebook 03 mà không thay đổi tập test hay giao thức đánh giá.',
        '',
        '## 15. Tài liệu tham khảo',
        '',
        '- Domínguez-Dáger et al. (2025). *CHIRLA*. https://arxiv.org/abs/2502.06681',
        '- Marroquin, Dubois, & Nicolle (2019). *WiseNET*. https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/',
        '- Ultralytics YOLOv8 Documentation. https://docs.ultralytics.com/',
    ]
    return '\n'.join(lines) + '\n'
