from pathlib import Path
import nbformat
import pytest

from chirla_wisenet.core import save
from chirla_wisenet.phase04 import (
    SIX_MODELS,
    TEST_SUBSETS,
    compute_pareto_frontier,
    compute_six_model_deltas,
    determine_phase04_status,
    load_phase04_cache,
    match_detections_for_diagnostics,
    phase04_cache_key,
)

ROOT = Path(__file__).resolve().parents[1]


def test_pareto_dominance_combined_and_macro():
    rows = [
        dict(model_id='B-N', combined_map50_95=0.56, macro_50_50_map50_95=0.52, e2e_mean_ms=5.0, peak_vram_allocated_mb=60.0),
        dict(model_id='FT-N', combined_map50_95=0.63, macro_50_50_map50_95=0.59, e2e_mean_ms=5.1, peak_vram_allocated_mb=65.0),
        dict(model_id='B-M', combined_map50_95=0.71, macro_50_50_map50_95=0.62, e2e_mean_ms=12.0, peak_vram_allocated_mb=250.0),
        dict(model_id='FT-M', combined_map50_95=0.72, macro_50_50_map50_95=0.65, e2e_mean_ms=11.5, peak_vram_allocated_mb=240.0),
        dict(model_id='B-X', combined_map50_95=0.76, macro_50_50_map50_95=0.65, e2e_mean_ms=22.0, peak_vram_allocated_mb=640.0),
        dict(model_id='FT-X', combined_map50_95=0.74, macro_50_50_map50_95=0.66, e2e_mean_ms=21.5, peak_vram_allocated_mb=640.0),
    ]
    # FT-M strictly dominates B-M on both combined (0.72 > 0.71) and latency (11.5 < 12.0)
    p_comb = {r['model_id']: r for r in compute_pareto_frontier(rows, ['combined_map50_95'], ['e2e_mean_ms'])}
    assert p_comb['B-M']['is_pareto'] is False and 'FT-M' in p_comb['B-M']['dominated_by']
    assert p_comb['B-N']['is_pareto'] is True and p_comb['FT-M']['is_pareto'] is True and p_comb['B-X']['is_pareto'] is True

    # On Macro vs Latency, B-X (0.65, 22.0ms) is dominated by FT-M (0.65, 11.5ms) and FT-X (0.66, 21.5ms)
    p_mac = {r['model_id']: r for r in compute_pareto_frontier(rows, ['macro_50_50_map50_95'], ['e2e_mean_ms'])}
    assert p_mac['B-X']['is_pareto'] is False and 'FT-M' in p_mac['B-X']['dominated_by']
    assert p_mac['FT-X']['is_pareto'] is True


def test_deltas_diagnostics_cache_and_status(tmp_path):
    six = [
        dict(model_id='B-N', combined_map50_95=0.50, combined_map50=0.80, chirla_map50_95=0.60, wisenet_map50_95=0.40,
             macro_50_50_map50_95=0.50, combined_precision=0.90, combined_recall=0.75, e2e_fps=100.0, e2e_mean_ms=10.0, peak_vram_allocated_mb=60.0),
        dict(model_id='FT-N', combined_map50_95=0.60, combined_map50=0.85, chirla_map50_95=0.65, wisenet_map50_95=0.55,
             macro_50_50_map50_95=0.60, combined_precision=0.88, combined_recall=0.85, e2e_fps=95.0, e2e_mean_ms=10.5, peak_vram_allocated_mb=62.0),
    ]
    deltas = compute_six_model_deltas(six)
    assert len(deltas) == 1
    assert deltas[0]['wisenet_map50_95_delta_abs'] == pytest.approx(0.15, abs=1e-6)
    assert deltas[0]['wisenet_map50_95_delta_rel_pct'] == pytest.approx(37.5, abs=1e-2)

    # Greedy IoU matching & size buckets
    gt = [(10, 10, 20, 20), (100, 100, 300, 300)]  # small (100 / 1000000 = 0.0001) and medium (40000 / 1000000 = 0.04)
    preds = [(10, 10, 20, 20, 0.9), (105, 105, 295, 295, 0.8), (500, 500, 550, 550, 0.4)]
    d = match_detections_for_diagnostics(gt, preds, 1000, 1000, iou_thresh=0.50)
    assert d['tp'] == 2 and d['fp'] == 1 and d['fn'] == 0 and d['iou_ge_75'] == 2
    assert d['bucket_tp']['small'] == 1 and d['bucket_tp']['medium'] == 1

    # Strict cache invalidation on GPU change
    k_l4 = phase04_cache_key('dh', 'B-N', 'sha', 'test_combined', {'imgsz': 640}, 'NVIDIA L4', '8.4')
    k_t4 = phase04_cache_key('dh', 'B-N', 'sha', 'test_combined', {'imgsz': 640}, 'Tesla T4', '8.4')
    assert k_l4 != k_t4
    cp = tmp_path / 'c.json'
    save(cp, dict(status='PASS', cache_key=k_l4, map50_95=0.56))
    assert load_phase04_cache(cp, k_l4)['map50_95'] == 0.56
    assert load_phase04_cache(cp, k_t4) is None

    # Status logic
    all_ev = {(m['id'], s) for m in SIX_MODELS for s in TEST_SUBSETS}
    all_sp = {m['id'] for m in SIX_MODELS}
    assert determine_phase04_status(all_ev, all_sp) == 'PASS'
    assert determine_phase04_status({('B-N', 'test_combined')}, {'B-N'}) == 'PARTIAL'
    assert determine_phase04_status(set(), set(), blocked_reason='missing') == 'BLOCKED'


def test_modal_phase04_and_notebook_04_valid():
    script_p = ROOT / 'scripts/modal_phase04.py'
    src = script_p.read_text(encoding='utf-8')
    compile(src, str(script_p), 'exec')
    assert 'classes=[0]' in src and 'single_cls=False' in src and 'half=False' in src

    nb_p = ROOT / 'notebooks/04_Final_Evaluation.ipynb'
    book = nbformat.read(nb_p, as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == 'code':
            compile(cell.source, cell.id, 'exec')
            assert cell.outputs == [] and cell.execution_count is None
