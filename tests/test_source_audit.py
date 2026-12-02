from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest

from chirla_wisenet.annotations import parse
from chirla_wisenet.builder import selected_rows, timestamp_warnings
from chirla_wisenet.core import Stop, load_configs, read_json
from chirla_wisenet.review import auto_plan
from chirla_wisenet.source_audit import compare, coverage, inspect_video, regroup

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_configs(ROOT / 'config')['dataset'] | {'reserve_bytes': 0}


def video(name, split='train', source='wisenet'):
    return dict(video=name, source=source, split=split, group=f'g_{split}', camera='cam',
                annotation_sha256=name, inspection=dict(positives=4, metadata={'time_range': [
                    '2017-04-24T12:00:00', '2017-04-24T12:01:00']}))


def doc(indices):
    return dict(video='x.avi', resolution=[dict(width=96, height=64)], frames=[
        dict(frameNumber=i, deviceID='cam', detections=[{
            'class': 'person', 'imageAlgorithm': 'groundtruth', 'xywh': [8+i//4, 8, 22, 34]}]) for i in indices])


def test_original_decoding_overlay_and_bounds(tmp_path):
    path = tmp_path / 'x.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (96, 64))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.random.default_rng(i).integers(0, 256, (64, 96, 3), dtype=np.uint8))
    writer.release()

    class Adapter:
        @contextmanager
        def stage(self, *args):
            yield path

    check = inspect_video(Adapter(), video(path.name), doc(range(3, 19)), config(), tmp_path, tmp_path)
    assert check['state'] == 'BASE_AMBIGUOUS' and check['bases'] == [0, 1]
    assert [r['index'] for r in check['frames']] == [0, 5, 10, 15, 19]
    overlay = cv2.imread(str(tmp_path / next(iter(check['files']))))
    assert overlay.shape[1] == 1280 and check['rejections']['consecutive_equal_boxes'] > 0
    motion = check['alignment']
    assert motion['tested'] >= 3 and not motion['resolved']
    assert cv2.imread(str(tmp_path / motion['sheet'])).shape[1] == 640
    assert all(f['local_motion'] > 0 for f in check['frames'])
    incompatible = doc(range(4))
    incompatible['resolution'][0]['width'] = 192
    assert inspect_video(Adapter(), video(path.name), incompatible, config(), tmp_path, tmp_path)['state'] == 'EXCLUDED'


def test_timestamp_warning_not_confirmed_and_avi_hash_is():
    inventory = [video('a'), video('b', 'test')]
    checks = {v['video']: dict(video_sha256=v['video'], info={}, frames=[]) for v in inventory}
    warnings = timestamp_warnings(inventory)
    assert len(warnings) == 1 and warnings[0]['timezone_known'] is False
    risks = compare(inventory, checks, warnings, 5)
    assert len(risks) == 1 and not risks[0]['confirmed'] and regroup(risks) == []
    checks['b']['video_sha256'] = 'a'
    risks = compare(inventory, checks, warnings, 5)
    assert risks[0]['confirmed'][0]['kind'] == 'exact_avi'
    assert regroup(risks) == [['wisenet/g_test', 'wisenet/g_train']]


def test_auto_plan_restores_wise_base_zero_but_rejects_contradiction():
    inventory = [video('a'), video('b'), video('c')]
    structural = dict(state='STRUCTURAL_PASS', bases=[0], video_sha256='sha', files={'panel.jpg': 'sha'})
    checks = {'a': structural, 'b': structural | {'bases': [1]},
              'c': structural | {'state': 'BASE_AMBIGUOUS', 'bases': [0, 1]}}
    plan = auto_plan(inventory, checks)
    assert plan['a']['include'] and plan['a']['base'] == 0
    assert not plan['b']['include']
    assert plan['c']['include'] and plan['c']['base'] == 0 and plan['c']['restored_base']


def test_unknown_spacing_and_no_eval_fallback(tmp_path):
    v = video('x.avi')
    frames, _ = parse(doc(range(20)), 'wisenet', v['video'], 0)
    rule = dict(include=True, base=0, direct={}, conservative_unknown=True)
    info = dict(source_frames=20, width=96, height=64, fps=10)
    cfg = config()
    selected, rejected = selected_rows(frames, rule, v, info, 20, cfg)
    assert rejected['unknown_repeated_consecutive_bbox'] == 15
    assert all(b-a >= 10 for a, b in zip(selected, list(selected)[1:]))
    assert {row[2] for row in selected.values()} == {'propagation_unknown'}
    v = v | {'split': 'val'}
    cfg = cfg | {'quotas': {'wisenet': {'val': 20}}}
    excluded, _ = selected_rows(frames, rule, v, info, 20, cfg)
    assert not excluded
    selected, _ = selected_rows(frames, rule | {'sampled_eval': True}, v, info, 20, cfg)
    assert selected and {row[2] for row in selected.values()} == {'propagation_unknown'}

def test_pdman_static_boxes_do_not_shift_or_evict_direct_cadence():
    from chirla_wisenet.annotations import Frame

    box = ((8, 8, 22, 34),)
    rows = {i: Frame(i, box, False, False) for i in range(25)}
    rows[10] = Frame(10, ((8, 8, 8, 34),), False, False)
    rule = dict(base=0, published_pdman=True, sampled_eval=True)
    info = dict(source_frames=25, width=96, height=64, fps=25)
    selected, reasons = selected_rows(rows, rule, video('x.avi'), info, 100, config())
    assert list(selected) == [0, 5, 15, 20]
    assert {r[2] for r in selected.values()} == {'direct_by_published_cadence'}
    assert reasons['invalid_bbox'] == 1 and reasons['propagated_not_selected'] == 20
    assert not reasons['unknown_repeated_consecutive_bbox']


def test_dropped_group_cannot_be_hidden_by_pooled_count():
    a = video('a')
    b = video('b') | {'group': 'other', 'camera': 'cam2'}
    cfg = config() | {'quotas': {'wisenet': {'train': 1000}}}
    result = coverage([a, b], {'a': 900}, cfg)['wisenet/train']
    assert result['missing_groups'] == ['other'] and result['issues'] == ['lost recording groups: other']


def test_notebook_builder_gates_to_verified_lock(tmp_path, monkeypatch):
    from chirla_wisenet import builder
    from chirla_wisenet.core import save, verify_lock

    cfg = config() | dict(minimum_images_per_source_split=1, minimum_eval_images_per_group=1,
                          quotas={s: dict(train=2, val=2, test=2) for s in ('chirla', 'wisenet')})
    splits = {s: {sp: [f'g_{sp}'] for sp in ('train', 'val', 'test')} for s in cfg['quotas']}
    notices = dict(citation='fixture', license='fixture', project='fixture')
    configs = dict(dataset=cfg, sources={s: notices for s in splits}, splits=splits)
    monkeypatch.setattr(builder, 'load_configs', lambda _: configs)
    monkeypatch.setattr(builder, 'discover_inputs', lambda _: {})
    monkeypatch.setattr(builder, 'resolve_inputs', lambda *a, **k: (None, None))

    class Adapter:
        card = b'fixture'
        root = ''
        mode = 'fixture'
        zip = type('Zip', (), {'close': lambda self: None})()

        def __init__(self, source):
            self.videos = []
            for j, split in enumerate(splits[source]):
                name = f'{source}_{split}.avi'
                v = video(name, split, source) | {'annotation': f'{name}.json'}
                self.videos.append(v)
                writer = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*'MJPG'), 10, (96, 64))
                assert writer.isOpened()
                rng = np.random.default_rng(j + (10 if source == 'chirla' else 0))
                for _ in range(20):
                    writer.write(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8))
                writer.release()
                annotation = (doc(range(20)) | {'video': name}) if source == 'wisenet' else {
                    str(i): [{'BboxP': [10+j, 10, 25+j, 40]}] for i in range(1, 21)}
                save(tmp_path / v['annotation'], annotation)

        def inventory(self):
            return iter(self.videos)

        def small(self, *_):
            return b'fixture'

        @contextmanager
        def stage(self, name, *_):
            yield tmp_path / name

    adapters = {src: Adapter(src) for src in splits}
    monkeypatch.setattr(builder, 'ChirlaSource', lambda *_: adapters['chirla'])
    monkeypatch.setattr(builder, 'WiseSource', lambda *_: adapters['wisenet'])
    settings = dict(terms_confirmed=True, input_root=tmp_path, output=tmp_path / 'out', scratch=tmp_path / 'scratch')
    run_build = lambda: builder.run(settings, ROOT / 'config', 'fixture')
    assert run_build()['code'] == 'NEEDS_VISUAL_REVIEW'
    work = next((settings['output'] / 'runs').iterdir())
    visual = read_json(work / 'visual_review.request.json')
    visual.update(reviewer='fixture', reviewed_at='fixture', leakage_found=False, serious_signals_checked=True)
    settings['visual_review'] = tmp_path / 'visual_review.json'
    for decision in visual['groups'].values():
        decision.update(alignment=True, completeness=False)
    save(settings['visual_review'], visual)
    assert run_build()['code'] == 'BENCHMARK_QUALITY_BLOCKED'
    for decision in visual['groups'].values():
        decision['completeness'] = True
    def unexpected_stage(*args):
        raise AssertionError('Visual-only rerun opened source media')
    for a in adapters.values():
        monkeypatch.setattr(a, 'stage', unexpected_stage)
    # A new Kaggle working directory may reuse both the audit and candidate without opening AVIs.
    settings['previous_evidence'] = next((settings['output'] / 'evidence').iterdir())
    settings['resume_run'] = work
    settings['output'] = tmp_path / 'resumed'
    settings['visual_review'] = tmp_path / 'visual_review.json'
    save(settings['visual_review'], visual)
    result = run_build()
    assert result['status'] == 'PASS', result
    final = Path(result['dataset'])
    assert verify_lock(final)['dataset_hash'] == result['dataset_hash']
    assert (final / 'metadata/dataset_lock.json').is_file()
    manifest = (final / 'metadata/dataset_manifest.csv').read_text()
    assert 'direct_by_published_cadence' in manifest and 'wisenet,val,' in manifest
    assert (final / 'metadata/wisenet_before_after.csv').is_file()
    assert (final / 'metadata/coverage.json').exists()
    assert 'PASS: ready for training' in (final / 'DATASET_REPORT.md').read_text(encoding='utf-8')
    assert all((final / 'images' / split).is_dir() and (final / 'labels' / split).is_dir()
               for split in ('train', 'val', 'test'))


def test_skip_visual_review_builds_locked_dataset_in_one_run(tmp_path, monkeypatch):
    from chirla_wisenet import builder
    from chirla_wisenet.core import save, verify_lock

    cfg = config() | dict(minimum_images_per_source_split=1, minimum_eval_images_per_group=1,
                          quotas={s: dict(train=2, val=2, test=2) for s in ('chirla', 'wisenet')})
    splits = {s: {sp: [f'g_{sp}'] for sp in ('train', 'val', 'test')} for s in cfg['quotas']}
    notices = dict(citation='fixture', license='fixture', project='fixture')
    configs = dict(dataset=cfg, sources={s: notices for s in splits}, splits=splits)
    monkeypatch.setattr(builder, 'load_configs', lambda _: configs)
    monkeypatch.setattr(builder, 'discover_inputs', lambda _: {})
    monkeypatch.setattr(builder, 'resolve_inputs', lambda *a, **k: (None, None))

    class Adapter:
        card = b'fixture'
        root = ''
        mode = 'fixture'
        zip = type('Zip', (), {'close': lambda self: None})()

        def __init__(self, source):
            self.videos = []
            for j, split in enumerate(splits[source]):
                name = f'{source}_{split}.avi'
                v = video(name, split, source) | {'annotation': f'{name}.json'}
                self.videos.append(v)
                writer = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*'MJPG'), 10, (96, 64))
                assert writer.isOpened()
                rng = np.random.default_rng(j + (20 if source == 'chirla' else 0))
                for _ in range(20):
                    writer.write(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8))
                writer.release()
                annotation = (doc(range(20)) | {'video': name}) if source == 'wisenet' else {
                    str(i): [{'BboxP': [10+j, 10, 25+j, 40]}] for i in range(1, 21)}
                save(tmp_path / v['annotation'], annotation)

        def inventory(self):
            return iter(self.videos)

        def small(self, *_):
            return b'fixture'

        @contextmanager
        def stage(self, name, *_):
            yield tmp_path / name

    adapters = {src: Adapter(src) for src in splits}
    monkeypatch.setattr(builder, 'ChirlaSource', lambda *_: adapters['chirla'])
    monkeypatch.setattr(builder, 'WiseSource', lambda *_: adapters['wisenet'])
    settings = dict(terms_confirmed=True, skip_visual_review=True, input_root=tmp_path,
                    output=tmp_path / 'out', scratch=tmp_path / 'scratch')
    result = builder.run(settings, ROOT / 'config', 'fixture')
    assert result['status'] == 'PASS', result
    final = Path(result['dataset'])
    lock = verify_lock(final)
    assert lock['dataset_hash'] == result['dataset_hash']
    assert lock['visual_review_status'] == 'SKIPPED_BY_USER' and lock['visual_review_hash'] is None
    assert read_json(final / 'metadata/qa_status.json')['visual'] == 'SKIPPED_BY_USER'
    report_text = (final / 'DATASET_REPORT.md').read_text(encoding='utf-8')
    assert 'SKIPPED_BY_USER' in report_text and 'APPROVED by recorded reviewer' not in report_text


def test_eval_group_minimum_blocks_even_when_source_total_is_large():
    inventory = [video('a', 'test'), video('b', 'test') | {'group': 'set_11'}]
    cfg = config() | {'quotas': {'wisenet': {'test': 1000}}}
    out = coverage(inventory, {'a': 500, 'b': 1}, cfg)['wisenet/test']
    assert out['images'] == 501 and out['issues'] == ['eval groups below 20 images: set_11']
