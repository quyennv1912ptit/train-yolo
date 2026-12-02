import io
import zipfile
from pathlib import Path

import nbformat
import pytest
import yaml

from chirla_wisenet.baseline import build_subset_manifests
from chirla_wisenet.core import Stop, save
from chirla_wisenet.finetune import (
    BASELINE_V1_REFERENCE,
    atomic_sync_file,
    build_stage_train_args,
    build_train_manifests,
    compute_before_after_comparison,
    determine_finetune_status,
    effective_accumulation,
    format_finetune_report_markdown,
    select_best_checkpoint_by_val,
    verify_resume_compatibility,
)
from tests.test_baseline import _make_synthetic_locked_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_03_valid_bundle_matches_and_no_kaggle_runtime_paths():
    nb_path = ROOT / 'notebooks/03_Finetune_YOLOv8_NMX_Colab.ipynb'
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
    full_code = '\n'.join(c.source for c in book.cells if c.cell_type == 'code')
    assert '/kaggle/input' not in full_code and '/kaggle/working' not in full_code


def test_train_manifests_natural_and_balanced_have_zero_val_test_leakage(tmp_path):
    ds = _make_synthetic_locked_dataset(tmp_path / 'in', schema=2)
    out = tmp_path / 'out'
    subsets = build_subset_manifests(ds, out)
    tr = build_train_manifests(ds, out, subsets['val_combined']['txt'], balanced_wisenet_ratio=0.40, seed=42)

    assert tr['natural']['total_entries'] == 6
    assert tr['natural']['chirla_entries'] == 3 and tr['natural']['wisenet_entries'] == 3
    # Balanced 60/40 with 3 CHIRLA and 3 WiseNET keeps at least original WiseNET count
    assert tr['balanced']['chirla_entries'] == 3 and tr['balanced']['wisenet_entries'] >= 3

    # Verify zero val/test paths inside train .txt files
    val_paths = set(Path(subsets['val_combined']['txt']).read_text(encoding='utf-8').splitlines())
    test_paths = set(Path(subsets['test_combined']['txt']).read_text(encoding='utf-8').splitlines())
    for key in ('natural', 'balanced'):
        tr_paths = set(Path(tr[key]['txt']).read_text(encoding='utf-8').splitlines())
        assert not (tr_paths & val_paths) and not (tr_paths & test_paths)
        y = yaml.safe_load(Path(tr[key]['yaml']).read_text(encoding='utf-8'))
        assert y['names'] == {0: 'person'} and Path(y['train']).is_file() and Path(y['val']).is_file()


def test_stage_args_adamw_freeze_unfreeze_and_accumulation():
    args_a = build_stage_train_args('stage_a', 'd.yaml', 'proj', 'run_a', batch=16, nbs=32)
    args_b = build_stage_train_args('stage_b', 'd.yaml', 'proj', 'run_b', batch=4, nbs=32)
    assert args_a['optimizer'] == 'AdamW' and args_a['freeze'] == 10 and args_a['mosaic'] == 0.0
    assert args_b['optimizer'] == 'AdamW' and args_b['freeze'] == 0 and args_b['mosaic'] == 0.2
    assert args_a['flipud'] == 0.0 and args_b['flipud'] == 0.0 and args_b['cos_lr'] is True
    assert effective_accumulation(16, 32) == 2 and effective_accumulation(8, 32) == 4 and effective_accumulation(4, 32) == 8

    with pytest.raises(Stop) as err:
        build_stage_train_args('stage_a', 'd.yaml', 'proj', 'run_a', optimizer='auto')
    assert err.value.code == 'BLOCKED'


def test_atomic_drive_sync_and_resume_compatibility(tmp_path):
    src = tmp_path / 'local/last.pt'
    dst = tmp_path / 'drive/last.pt'
    src.parent.mkdir(parents=True)
    src.write_bytes(b'checkpoint-bytes-v1')
    sha1 = atomic_sync_file(src, dst)
    assert dst.is_file() and atomic_sync_file(src, dst) == sha1

    meta_p = tmp_path / 'stage_meta.json'
    save(meta_p, dict(model='yolov8n', dataset_hash='hash_v2', stage='stage_b', status='RUNNING'))
    assert verify_resume_compatibility(meta_p, 'yolov8n', 'hash_v2', 'stage_b')['status'] == 'RUNNING'
    with pytest.raises(Stop) as err:
        verify_resume_compatibility(meta_p, 'yolov8m', 'hash_v2', 'stage_b')
    assert err.value.code == 'BLOCKED'
    with pytest.raises(Stop) as err2:
        verify_resume_compatibility(meta_p, 'yolov8n', 'wrong_hash', 'stage_b')
    assert err2.value.code == 'BLOCKED'


def test_checkpoint_selection_before_after_status_and_report():
    cands = [
        dict(checkpoint_name='best.pt', val_combined_map50_95=0.80, val_chirla_map50_95=0.86, val_wisenet_map50_95=0.55),
        dict(checkpoint_name='epoch20.pt', val_combined_map50_95=0.79, val_chirla_map50_95=0.84, val_wisenet_map50_95=0.66),
    ]
    # epoch20 has macro=0.75, score=0.77 > best.pt macro=0.705, score=0.7525
    winner, all_scored = select_best_checkpoint_by_val(cands, baseline_chirla_val=0.88, chirla_drop_warn=0.03)
    assert winner['checkpoint_name'] == 'epoch20.pt'
    assert winner['chirla_drop_warning'] is True  # 0.88 - 0.84 = 0.04 > 0.03
    assert len(all_scored) == 2

    ft_rows = []
    for m in ('yolov8n', 'yolov8m', 'yolov8x'):
        ft_rows += [
            dict(model=m, source='combined', map50_95=0.80, map50=0.95, precision=0.93, recall=0.90),
            dict(model=m, source='chirla', map50_95=0.88, map50=0.97, precision=0.95, recall=0.92),
            dict(model=m, source='wisenet', map50_95=0.65, map50=0.90, precision=0.88, recall=0.85),
        ]
    ba, dom = compute_before_after_comparison(ft_rows, BASELINE_V1_REFERENCE['test'])
    assert len(ba) == 3 and len(dom) == 3
    assert dom[0]['wisenet_delta_abs'] == pytest.approx(0.65 - 0.3959, abs=1e-4)

    assert determine_finetune_status(['yolov8n', 'yolov8m', 'yolov8x'], {'yolov8n', 'yolov8m', 'yolov8x'}) == 'PASS'
    assert determine_finetune_status(['yolov8n'], {'yolov8n'}) == 'PARTIAL'  # only 1 of 3 models done
    assert determine_finetune_status(['yolov8n'], set(), blocked_reason='no gpu') == 'BLOCKED'

    md = format_finetune_report_markdown(
        dataset_info=dict(dataset_hash='e035'),
        env_info=dict(gpu_name='Tesla T4', gpu_vram_gb=14.56, cuda_version='13.0', python='3.13', torch='2.14', ultralytics='8.4'),
        config_summary=dict(stage_a_freeze=10, stage_a_epochs=3, optimizer='AdamW', stage_a_lr=2e-4, amp=True,
                            stage_b_freeze=0, stage_b_max_epochs=45, stage_b_lr=5e-5, weight_decay=5e-4,
                            patience=12, nbs=32, use_domain_balancing=False),
        model_summaries=[dict(model='yolov8n', stage_completed='Stage A + Stage B', physical_batch=16, accumulate=2,
                              stage_b_epochs_ran=30, best_val_selection_score=0.77, test_combined_map50_95=0.80,
                              duration_minutes=25.0, selected_checkpoint='best.pt')],
        before_after_rows=ba,
        domain_rows=dom,
        overall_status='PASS',
    )
    assert 'CHIRLA Before' in md and 'WiseNET Before' in md and 'catastrophic forgetting' in md.lower()


def test_modal_finetune_script_compiles_and_uses_modal_v1_api():
    p = ROOT / 'scripts/modal_finetune_yolov8.py'
    src = p.read_text(encoding='utf-8')
    compile(src, str(p), 'exec')
    assert 'modal.App(' in src and 'add_local_dir(' in src and 'modal.Volume.from_name(' in src
    assert 'optimizer="AdamW"' in src and 'classes=[0]' in src and 'single_cls=False' in src
    assert '/kaggle/input' not in src and '/kaggle/working' not in src
