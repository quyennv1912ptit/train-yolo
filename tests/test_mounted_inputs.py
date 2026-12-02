from pathlib import Path
from unittest.mock import patch

import pytest

from chirla_wisenet.builder import run
from chirla_wisenet.core import Stop, read_json
from chirla_wisenet.sources import discover_inputs, resolve_inputs

ROOT = Path(__file__).resolve().parents[1]


def make_mount(tmp):
    wise = tmp / 'notebooks' / 'owner' / '00-download-wisenet' / 'wisenet_v1' / 'data.zip'
    wise.parent.mkdir(parents=True)
    wise.touch()
    chirla = tmp / 'datasets' / 'owner' / 'chirla-yolov8-person-detection'
    (chirla / 'train' / 'images').mkdir(parents=True)
    (chirla / 'train' / 'labels').mkdir()
    return wise, chirla


def test_mounted_notebook_output_and_derived_rejection(tmp_path):
    wise, chirla = make_mount(tmp_path)
    layout = discover_inputs(tmp_path)
    assert layout['wisenet_archive'] == [wise]
    assert chirla in layout['yolo_layout']
    with pytest.raises(Stop) as blocked:
        resolve_inputs(layout)
    assert blocked.value.code == 'CHIRLA_DERIVED_INPUT'
    assert resolve_inputs(layout, allow_hf=True) == (None, wise)
    (chirla / 'CHIRLA' / 'videos').mkdir(parents=True)
    (chirla / 'CHIRLA' / 'annotations').mkdir()
    assert resolve_inputs(discover_inputs(tmp_path)) == (chirla / 'CHIRLA', wise)


def test_missing_and_ambiguous_wisenet(tmp_path):
    with pytest.raises(Stop) as blocked:
        resolve_inputs(discover_inputs(tmp_path))
    assert blocked.value.code == 'WISE_INPUT_REQUIRED'
    wise, _ = make_mount(tmp_path)
    (tmp_path / 'data.zip').touch()
    layout = discover_inputs(tmp_path)
    with pytest.raises(Stop) as blocked:
        resolve_inputs(layout, allow_hf=True)
    assert blocked.value.code == 'INPUT_AMBIGUOUS'
    assert resolve_inputs(layout, explicit_wise=wise, allow_hf=True) == (None, wise)


def test_builder_dry_inspection_persists_diagnostics_without_opening_sources(tmp_path):
    inp = tmp_path / 'input'
    wise, _ = make_mount(inp)
    work = tmp_path / 'output'
    with patch('chirla_wisenet.builder.requests.Session', side_effect=AssertionError('unexpected network')):
        result = run(dict(output=work, input_root=inp, terms_confirmed=True, input_check_only=True),
                     ROOT / 'config', 'fixture')
        assert result['code'] == 'INPUT_CHECK_ONLY'
        result = run(dict(output=work, input_root=inp, terms_confirmed=True), ROOT / 'config', 'fixture')
        assert result['code'] == 'CHIRLA_DERIVED_INPUT'
    diagnostic = read_json(work / 'input_discovery.json')
    assert diagnostic['found']['wisenet_archive'] == [str(wise)]
