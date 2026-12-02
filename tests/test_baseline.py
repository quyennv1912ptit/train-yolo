import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import nbformat
import numpy as np
import pytest
import yaml

from chirla_wisenet.baseline import (
    MODELS,
    SUBSETS,
    build_subset_manifests,
    compute_f1,
    compute_macro_50_50,
    determine_overall_status,
    discover_locked_dataset,
    eval_cache_key,
    format_report_markdown,
    load_cached_result,
    package_locked_dataset_zip,
    safe_extract_dataset_zip,
    select_speed_benchmark_images,
    validate_dataset_samples,
    write_colab_data_yaml,
)
from chirla_wisenet.core import Stop, fingerprint, save, tree_hashes

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_locked_dataset(base: Path, schema=2):
    ds = base / 'dataset'
    for sp in ('train', 'val', 'test'):
        (ds / 'images' / sp).mkdir(parents=True, exist_ok=True)
        (ds / 'labels' / sp).mkdir(parents=True, exist_ok=True)
    (ds / 'metadata').mkdir(parents=True, exist_ok=True)
    (ds / 'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n', encoding='utf-8')

    manifest_rows = []
    samples_lines = []
    idx = 0
    for sp in ('train', 'val', 'test'):
        for src in ('chirla', 'wisenet'):
            for j in range(3):
                idx += 1
                stem = f'{src}_{sp}_{j:02d}'
                im_rel = f'images/{sp}/{stem}.jpg'
                lb_rel = f'labels/{sp}/{stem}.txt'
                img = np.full((64, 96, 3), (idx * 17) % 255, dtype=np.uint8)
                cv2.imwrite(str(ds / im_rel), img)
                (ds / lb_rel).write_text('0 0.5 0.5 0.2 0.4\n', encoding='utf-8')
                row = dict(
                    source=src, split=sp, group=f'g_{src}_{sp}', camera='cam1',
                    timestamp='', video=f'{src}.avi', annotation=f'{src}.json',
                    annotation_sha256='sha', frame_index=j * 5, annotation_frame=j * 5,
                    image=im_rel, label=lb_rel, width=96, height=64, bbox_count=1,
                    provenance='fixture', quality='fixture', pixels_sha256=f'px{idx}',
                    jpeg_sha256=f'jp{idx}', label_sha256=f'lb{idx}', phash='0'*16,
                )
                manifest_rows.append(row)
                samples_lines.append(json.dumps(row | {'min_area': 0.08}))

    fields = list(manifest_rows[0].keys())
    with (ds / 'metadata/dataset_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(manifest_rows)
    (ds / 'metadata/samples.jsonl').write_text('\n'.join(samples_lines) + '\n', encoding='utf-8')
    save(ds / 'metadata/qa_status.json', dict(structural='PASS', visual='SKIPPED_BY_USER'))
    save(ds / 'metadata/build.json', dict(code_id='fixture_code'))
    files = tree_hashes(ds)
    lock_name = 'metadata/dataset_lock.json' if schema >= 2 else 'metadata/lock.json'
    save(ds / lock_name, dict(
        schema=schema, run_key='rk', candidate_id='cid',
        visual_review_status='SKIPPED_BY_USER', files=files, dataset_hash=fingerprint(files),
    ))
    return ds


def test_notebook_02_valid_and_bundle_matches_source():
    nb_path = ROOT / 'notebooks/02_COCO_Baseline.ipynb'
    book = nbformat.read(nb_path, as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == 'code':
            compile(cell.source, cell.id, 'exec')
            assert cell.outputs == [] and cell.execution_count is None
    scope = {}
    exec(book.cells[2].source.split('pkg_root =')[0], scope)
    with zipfile.ZipFile(io.BytesIO(scope['payload'])) as z:
        for filename in z.namelist():
            assert z.read(filename).decode('utf-8') == (ROOT / filename).read_text(encoding='utf-8')


def test_discover_prefers_v2_and_blocks_unlocked_or_ambiguous(tmp_path):
    # Unlocked candidate alone must be BLOCKED
    cand = tmp_path / 'run1' / 'candidate'
    for d in ('images/val', 'labels/val', 'metadata'):
        (cand / d).mkdir(parents=True)
    (cand / 'data.yaml').write_text('names:\n  0: person\n', encoding='utf-8')
    with pytest.raises(Stop) as err:
        discover_locked_dataset(tmp_path)
    assert err.value.code == 'BLOCKED'

    # V1 + V2 mounted together -> prefers V2 (schema=2) cleanly
    _make_synthetic_locked_dataset(tmp_path / 'v1_out', schema=1)
    v2 = _make_synthetic_locked_dataset(tmp_path / 'v2_out', schema=2)
    info = discover_locked_dataset(tmp_path)
    assert Path(info['root']) == v2 and info['schema'] == 2

    # Two V2 datasets -> BLOCKED (must specify DATASET_ROOT explicitly)
    _make_synthetic_locked_dataset(tmp_path / 'v2_other', schema=2)
    with pytest.raises(Stop) as err2:
        discover_locked_dataset(tmp_path)
    assert err2.value.code == 'BLOCKED' and 'DATASET_ROOT' in str(err2.value)

    # Explicit DATASET_ROOT succeeds
    info_explicit = discover_locked_dataset(tmp_path, explicit_root=v2)
    assert Path(info_explicit['root']) == v2


def test_validate_subsets_speed_cache_and_report(tmp_path):
    ds = _make_synthetic_locked_dataset(tmp_path / 'in', schema=2)
    out = tmp_path / 'out'
    out.mkdir()

    audit = validate_dataset_samples(ds)
    assert audit['total_images'] == 18 and audit['by_split'] == {'train': 6, 'val': 6, 'test': 6}

    specs = build_subset_manifests(ds, out)
    assert set(specs) == {f'{sp}_{src}' for sp, src in SUBSETS}
    assert specs['val_chirla']['images'] == 3 and specs['val_wisenet']['images'] == 3
    assert specs['val_combined']['images'] == 6 and specs['test_combined']['images'] == 6
    # Temporary YAML must live under out/subsets and never mutate ds
    val_yaml = yaml.safe_load(Path(specs['val_chirla']['yaml']).read_text(encoding='utf-8'))
    assert val_yaml['names'] == {0: 'person'} and Path(val_yaml['val']).is_file()

    # Fixed speed benchmark selection is deterministic
    p1, _, h1 = select_speed_benchmark_images(ds, out, target_count=4, seed=42)
    p2, _, h2 = select_speed_benchmark_images(ds, out, target_count=4, seed=42)
    assert p1 == p2 and h1 == h2 and len(p1) == 4

    # Strict cache key invalidates on config change
    k1 = eval_cache_key('dh', 'yolov8n.pt', 'msha', 'test_combined', 'tsha', {'imgsz': 640}, {'torch': '2'})
    k2 = eval_cache_key('dh', 'yolov8n.pt', 'msha', 'test_combined', 'tsha', {'imgsz': 640, 'half': True}, {'torch': '2'})
    assert k1 != k2
    res_p = out / 'r.json'
    save(res_p, dict(status='PASS', cache_key=k1, map50_95=0.5))
    assert load_cached_result(res_p, k1)['map50_95'] == 0.5
    assert load_cached_result(res_p, k2) is None

    # Macro 50/50 + status + report generation
    eval_rows = []
    for m in MODELS:
        for sp, src in SUBSETS:
            eval_rows.append(dict(
                model=m, split=sp, source=src, images=3, gt_boxes=3,
                precision=0.8, recall=0.7, f1=compute_f1(0.8, 0.7),
                map50=0.75, map50_95=0.55 if src == 'chirla' else 0.45,
                preprocess_ms=0.5, inference_ms=5.0, postprocess_ms=1.0,
            ))
    macros = compute_macro_50_50(eval_rows)
    assert len(macros) == 6
    assert all(abs(r['map50_95'] - 0.50) < 1e-6 for r in macros)
    assert determine_overall_status(MODELS, SUBSETS, {(m, f'{sp}_{s}') for m in MODELS for sp, s in SUBSETS}, set(MODELS)) == 'PASS'
    assert determine_overall_status(MODELS, SUBSETS, {('yolov8n.pt', 'val_combined')}, {'yolov8n.pt'}) == 'PARTIAL'
    assert determine_overall_status(MODELS, SUBSETS, set(), set(), blocked_reason='no gpu') == 'BLOCKED'

    md = format_report_markdown(
        dataset_info=dict(root=str(ds), dataset_hash='abc', visual_review_status='SKIPPED_BY_USER'),
        env_info=dict(gpu_name='Tesla T4', gpu_vram_gb=15.0, gpu_count=1, cuda_version='12.1',
                      python='3.12', torch='2.5', ultralytics='8.3', cv2='4.12', numpy='2.2', platform='Linux'),
        eval_cfg=dict(imgsz=640, device=0, seed=42, val_conf=0.001, val_iou=0.7, use_tta=False, use_fp16=False),
        model_specs=[dict(model=m, parameters=100, weights_mb=6.0, gflops=8.0, imgsz=640, precision='FP32', gpu='Tesla T4') for m in MODELS],
        eval_rows=eval_rows,
        macro_rows=macros,
        speed_rows=[dict(model=m, forward_mean_ms=4.0, forward_fps=250.0, e2e_mean_ms=8.0, e2e_median_ms=7.9, e2e_p95_ms=9.0, e2e_fps=125.0, peak_vram_mb=512.0) for m in MODELS],
        overall_status='PASS',
        sanity_summary={'yolov8n.pt': {'filtered_non_person_boxes': 0}},
    )
    assert 'positive images' in md and 'SKIPPED_BY_USER' in md and 'Macro 50/50' in md


def test_colab_transfer_notebooks_valid_and_bundles_match():
    for rel in ('notebooks/01A_Package_Dataset_For_Colab.ipynb', 'notebooks/02_COCO_Baseline_Colab.ipynb'):
        book = nbformat.read(ROOT / rel, as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == 'code':
                compile(cell.source, cell.id, 'exec')
                assert cell.outputs == [] and cell.execution_count is None
        scope = {}
        exec(book.cells[2].source.split('pkg_root =')[0], scope)
        with zipfile.ZipFile(io.BytesIO(scope['payload'])) as z:
            for filename in z.namelist():
                assert z.read(filename).decode('utf-8') == (ROOT / filename).read_text(encoding='utf-8')
    # Notebook B must not reference /kaggle/input or /kaggle/working as execution paths
    nb_b = nbformat.read(ROOT / 'notebooks/02_COCO_Baseline_Colab.ipynb', as_version=4)
    full_code_b = '\n'.join(c.source for c in nb_b.cells if c.cell_type == 'code')
    assert '/kaggle/input' not in full_code_b and '/kaggle/working' not in full_code_b


def test_zip_package_extract_integrity_and_zip_slip_rejection(tmp_path):
    ds = _make_synthetic_locked_dataset(tmp_path / 'src_in', schema=2)
    # Place an unwanted AVI to verify it is excluded from the ZIP
    (ds / 'images/train/unwanted.avi').write_bytes(b'fake-avi')
    zip_out = tmp_path / 'pkg' / 'CHIRLA_WiseNET_V2_Colab.zip'
    man_out = tmp_path / 'pkg' / 'package_manifest.json'

    pkg = package_locked_dataset_zip(ds, zip_out, man_out, reserve_bytes=0)
    assert zip_out.is_file() and man_out.is_file()
    assert pkg['image_counts'] == {'train': 6, 'val': 6, 'test': 6}
    assert pkg['label_counts'] == {'train': 6, 'val': 6, 'test': 6}
    with zipfile.ZipFile(zip_out, 'r') as zf:
        names = zf.namelist()
        assert not any(n.endswith('.avi') for n in names)
        assert 'dataset/data.yaml' in names and 'dataset/metadata/dataset_lock.json' in names

    # Safe extract + SHA-256 verify + Colab data.yaml
    extracted = tmp_path / 'colab_extract'
    info = safe_extract_dataset_zip(zip_out, extracted, man_out, reserve_bytes=0)
    assert info['dataset_hash'] == pkg['dataset_hash']
    assert info['verified_counts']['total_images'] == 18
    colab_yaml = write_colab_data_yaml(info['root'], tmp_path / 'out' / 'data_colab.yaml')
    parsed_y = yaml.safe_load(Path(colab_yaml).read_text(encoding='utf-8'))
    assert Path(parsed_y['path']) == Path(info['root']).resolve() and parsed_y['names'] == {0: 'person'}

    # Tampered SHA-256 in package_manifest must BLOCK extraction
    bad_man = tmp_path / 'pkg' / 'bad_manifest.json'
    save(bad_man, pkg | {'zip_sha256': '0' * 64})
    with pytest.raises(Stop) as err_sha:
        safe_extract_dataset_zip(zip_out, tmp_path / 'bad_ext', bad_man, reserve_bytes=0)
    assert err_sha.value.code == 'BLOCKED'

    # Zip Slip path traversal must BLOCK extraction
    evil_zip = tmp_path / 'evil.zip'
    with zipfile.ZipFile(evil_zip, 'w') as zf:
        zf.writestr('../escape.txt', 'malicious')
    with pytest.raises(Stop) as err_slip:
        safe_extract_dataset_zip(evil_zip, tmp_path / 'evil_ext', reserve_bytes=0)
    assert err_slip.value.code == 'BLOCKED'
