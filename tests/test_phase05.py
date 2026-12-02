"""Unit tests for Phase 05 — Official 2-Model (FT-M, FT-X), 4-Engine (FP16/INT8), 10-Configuration Scope."""
import csv
from pathlib import Path

import nbformat
import pytest
import yaml

from chirla_wisenet.core import save
from chirla_wisenet.phase05 import (
    ALLOWED_MODEL_IDS,
    DEFAULT_EVAL_CFG,
    EVAL_SUBSETS_TEST,
    EVAL_SUBSETS_VAL,
    PHASE04_FP32_MODELS,
    PHASE05_MODELS,
    TRT_PRECISIONS,
    build_calibration_manifest,
    compute_speedup_metrics,
    compute_variant_pareto,
    determine_phase05_status,
    engine_rel_path,
    load_phase05_cache,
    onnx_rel_path,
    phase05_cache_key,
    update_cloud_status,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_mock_dataset(tmp_path):
    ds = tmp_path / 'dataset'
    (ds / 'metadata').mkdir(parents=True)
    rows = []
    for split, n_per_src in (('train', 12), ('val', 4), ('test', 4)):
        for src in ('chirla', 'wisenet'):
            for i in range(n_per_src):
                rel_im = f'images/{split}/{src}_{i:03d}.jpg'
                p = ds / rel_im
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(f'fake-jpeg-{split}-{src}-{i}'.encode('utf-8'))
                rows.append(dict(
                    image=rel_im, label=f'labels/{split}/{src}_{i:03d}.txt',
                    split=split, source=src, camera=f'cam_{i % 3}', group=f'grp_{i % 2}',
                    width=640, height=480,
                ))
    with (ds / 'metadata/dataset_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return ds


def test_calibration_manifest_train_only_stratified_deterministic(tmp_path):
    ds = _make_mock_dataset(tmp_path)
    m1 = build_calibration_manifest(ds, tmp_path / 'cal1', 'hash_v2', per_source_target=8, seed=42)
    m2 = build_calibration_manifest(ds, tmp_path / 'cal2', 'hash_v2', per_source_target=8, seed=42)
    assert m1['total_images'] == 16
    assert m1['by_source'] == {'chirla': 8, 'wisenet': 8}
    assert m1['source_split'] == 'train_only'
    assert m1['calibration_config_hash'] == m2['calibration_config_hash']
    assert all(e['split'] == 'train' and '/train/' in e['image'] for e in m1['images'])
    cal_yaml = yaml.safe_load(Path(m1['calibration_yaml']).read_text(encoding='utf-8'))
    assert cal_yaml['names'] == {0: 'person'}


def test_official_scope_2_models_4_engines_rejects_bx_and_trt_fp32():
    assert ALLOWED_MODEL_IDS == ('FT-M', 'FT-X')
    assert TRT_PRECISIONS == ('trt_fp16', 'trt_int8')
    assert len(PHASE04_FP32_MODELS) == 6
    paths = [engine_rel_path(m['id'], p) for m in PHASE05_MODELS for p in TRT_PRECISIONS]
    assert len(paths) == 4 and len(set(paths)) == 4
    assert onnx_rel_path('FT-X') == 'engines/FT-X/model.onnx'
    with pytest.raises(ValueError):
        engine_rel_path('B-X', 'trt_fp16')
    with pytest.raises(ValueError):
        engine_rel_path('FT-X', 'trt_fp32')
    with pytest.raises(ValueError):
        engine_rel_path('FT-N', 'trt_int8')
    assert DEFAULT_EVAL_CFG['classes'] == [0] and DEFAULT_EVAL_CFG['single_cls'] is False


def test_speedups_and_10_config_pareto_dominance():
    rows = [
        dict(variant_id='FT-X::pytorch_fp32', model_id='FT-X', precision='pytorch_fp32', e2e_mean_ms=18.0, forward_mean_ms=14.0, e2e_fps=55.56, artifact_mb=130.0, peak_vram_allocated_mb=660.0, combined_map50_95=0.737, chirla_map50_95=0.800, wisenet_map50_95=0.518, macro_50_50_map50_95=0.659),
        dict(variant_id='FT-X::trt_fp16', model_id='FT-X', precision='trt_fp16', e2e_mean_ms=6.0, forward_mean_ms=4.0, e2e_fps=166.67, artifact_mb=68.0, peak_vram_allocated_mb=300.0, combined_map50_95=0.737, chirla_map50_95=0.800, wisenet_map50_95=0.518, macro_50_50_map50_95=0.659),
        dict(variant_id='FT-X::trt_int8', model_id='FT-X', precision='trt_int8', e2e_mean_ms=4.5, forward_mean_ms=2.5, e2e_fps=222.22, artifact_mb=38.0, peak_vram_allocated_mb=220.0, combined_map50_95=0.728, chirla_map50_95=0.790, wisenet_map50_95=0.508, macro_50_50_map50_95=0.649),
    ]
    sp = {r['comparison']: r for r in compute_speedup_metrics(rows)}
    assert sp['pt_fp32_to_trt_fp16']['e2e_speedup'] == 3.0
    assert sp['pt_fp32_to_trt_int8']['e2e_speedup'] == 4.0

    par = {r['variant_id']: r for r in compute_variant_pareto(rows, ('macro_50_50_map50_95',), ('e2e_mean_ms',))}
    assert par['FT-X::pytorch_fp32']['is_pareto'] is False
    assert par['FT-X::trt_fp16']['is_pareto'] is True
    assert par['FT-X::trt_int8']['is_pareto'] is True


def test_4_engine_status_gates_and_cache(tmp_path):
    k = phase05_cache_key('ds_h', 'FT-M', 'sha1', 'trt_fp16', 'test_combined', DEFAULT_EVAL_CFG, 'NVIDIA L4', '11.5', '8.4')
    p = tmp_path / 'cache.json'
    update_cloud_status(p, run_id='r1', state='RUNNING_ON_CLOUD', current_task='export', completed_tasks=['t1'])
    assert load_phase05_cache(p, k) is None
    save(p, dict(status='PASS', cache_key=k, map50_95=0.72))
    assert load_phase05_cache(p, k)['map50_95'] == 0.72

    all_4 = [(m['id'], pr) for m in PHASE05_MODELS for pr in TRT_PRECISIONS]
    all_val = [(m['id'], pr, s) for m in PHASE05_MODELS for pr in TRT_PRECISIONS for s in EVAL_SUBSETS_VAL]
    all_test = [(m['id'], pr, s) for m in PHASE05_MODELS for pr in TRT_PRECISIONS for s in EVAL_SUBSETS_TEST]
    assert len(all_4) == 4
    assert determine_phase05_status(all_4, all_val, all_test, all_4) == 'PASS'
    assert determine_phase05_status(all_4[:-1], all_val, all_test, all_4) == 'PARTIAL'
    assert determine_phase05_status([], [], [], [], blocked_reason='blocked') == 'BLOCKED'


def test_modal_phase05_import_and_notebook05_valid():
    import importlib.util
    spec = importlib.util.spec_from_file_location('modal_phase05', ROOT / 'scripts/modal_phase05.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.APP_NAME == 'chirla-wisenet-v2-phase05-trt'

    nb_path = ROOT / 'notebooks/05_TensorRT_Quantization_Modal.ipynb'
    assert nb_path.is_file()
    book = nbformat.read(nb_path, as_version=4)
    nbformat.validate(book)
    for c in book.cells:
        if c.cell_type == 'code':
            compile(c.source, c.id, 'exec')
            assert c.outputs == [] and c.execution_count is None
