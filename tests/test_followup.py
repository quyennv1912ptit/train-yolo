from pathlib import Path

import pytest

from chirla_wisenet.annotations import Frame
from chirla_wisenet.builder import run
from chirla_wisenet.core import Stop, fingerprint, read_json, save
from chirla_wisenet.eval_audit import stratified_indices, summarize_eval_review
from chirla_wisenet.followup import availability, classify, exclusion, load_previous, wisenet_comparison

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('confirmed,warnings,signals,motion,expected', [
    ([{'kind': 'exact_avi'}], [], [], {}, 'CONFIRMED_DUPLICATE'),
    ([], [{}], ['timestamp_overlap_same_camera'], {}, 'TIMESTAMP_ONLY_WARNING'),
    ([], [], ['representative_phash'], {'static': 2}, 'STATIC_SCENE_SIMILARITY'),
    ([], [], ['representative_phash'], {}, 'INSUFFICIENT_EVIDENCE'),
    ([], [], ['representative_phash'], {'dynamic': 2}, 'HIGH_RISK_REVIEW'),
    ([], [{}], ['representative_phash'], {'static': 2}, 'INSUFFICIENT_EVIDENCE'),
])
def test_risk_classes_do_not_promote_phash_to_proof(confirmed, warnings, signals, motion, expected):
    assert classify(dict(confirmed=confirmed, warnings=warnings, counts=dict.fromkeys(signals, 1),
                         motion_matches=motion)) == expected


def test_exclusions_never_claim_empty_scene():
    check = dict(info={'height': 20}, bases=[0], reason='No complete 0/1 index mapping or no valid positive bbox')
    assert exclusion(check, {'annotation_frames': 12, 'positives': 0}) == 'NO_ANNOTATED_PERSON_PRESENCE_UNKNOWN'
    assert exclusion(check, {'annotation_frames': 0}) == 'MISSING_FRAME_ANNOTATION'
    assert exclusion(check | {'reason': 'Decode ended before index 42'}, {}) == 'VIDEO_DECODE_FAILURE'
    assert exclusion(check | {'bases': []}, {'annotation_frames': 12}) == 'FRAME_MAPPING_FAILURE'
    assert exclusion(check, {'annotation_frames': 12, 'positives': 4}) == 'NO_VALID_POSITIVE_LABELS'


def test_private_saved_output_integrity(tmp_path):
    prior = tmp_path / 'evidence'
    inventory = [dict(source='wisenet', group='set_10', camera='cam', split='val', video='a',
                      inspection=dict(annotation_frames=10, positives=0))]
    save(prior / 'inventory.json', inventory)
    save(prior / 'inspection.json', {'inventory_hash': fingerprint(inventory)})
    save(prior / 'cross_split_timestamp_warnings.json', [])
    save(prior / 'source_audit.json', dict(evidence_id='fixture', risks=[], videos={
        'a': dict(state='EXCLUDED', info={'fps': 30}, bases=[0], reason='No valid bbox')}))
    (prior / 'SOURCE_AUDIT.md').write_text('# Fixture')
    assert load_previous(prior)[0] == inventory
    save(prior / 'inventory.json', [])
    with pytest.raises(Stop, match='hash mismatch'):
        load_previous(prior)


def test_eval_sampling_and_research_subset_never_authorize_main_eval(tmp_path):
    rows = {i: Frame(i, ((0, 0, 5, 5),) if i % 2 else ((0, 0, 5, 5), (5, 5, 10, 10)), False, False)
            for i in range(30)}
    selected = stratified_indices(rows, 20, 20, 'seed')
    assert selected == stratified_indices(dict(reversed(list(rows.items()))), 20, 20, 'seed')
    assert len(selected) == 12 and {s['temporal_third'] for s in selected} == {0, 1, 2}
    marker = tmp_path / 'bbox_study.json'
    def frame(i, px, split):
        return dict(id=i, split=split, group='group', camera='cam', pixels_sha256=px)
    samples = [frame('a', 'duplicate', 'val'), frame('b', 'duplicate', 'test'), frame('c', 'unique', 'test')]
    save(marker, dict(audit_id='fixture', design=dict(samples=samples)))
    review = dict(audit_id='fixture', reviewer='fixture', reviewed_at='fixture', frames={
        s['id']: dict(alignment='pass', completeness='pass', evidence='fixture') for s in samples})
    summarize_eval_review(marker, review)
    assert read_json(tmp_path / 'review_result.json')['canonical_eval_authorized'] is False
    assert [s['id'] for s in read_json(tmp_path / 'research_subset.json')['selected']] == ['c']


def test_wisenet_before_after_does_not_invent_legacy_direct_count(tmp_path):
    import csv
    import json

    video = dict(video='v.avi', source='wisenet', group='set_9', split='train', camera='cam')
    before = tmp_path / 'previous'
    save(before / 'videos.json', [video | dict(shard_selected=2, retained=1,
                                               rejections={'unknown_repeated_consecutive_bbox': 8})])
    save(before / 'inventory.json', [video | dict(annotation_sha256='sha', inspection={'annotation_frames': 10})])
    (before / 'samples.jsonl').write_text(json.dumps(video | {'bbox_count': 4}) + '\n')
    current = video | dict(annotated_frames=10, direct_candidates=2, shard_selected=2,
                           retained=2, bbox_count=8, annotation_sha256='sha')
    wisenet_comparison(tmp_path, [current], before)
    with (tmp_path / 'metadata/wisenet_before_after.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert {r['level'] for r in rows} == {'video', 'camera', 'recording_set', 'split'}
    assert all(r['before_direct_candidates'] == '' and r['after_direct_candidates'] == '2' for r in rows)
    assert all(r['before_selected'] == '1' and r['after_selected'] == '2' and r['before_boxes'] == '4' for r in rows)

    # Legacy baseline entry without shard_selected (e.g., excluded video) must not raise KeyError.
    excl = dict(video='e.avi', source='wisenet', group='set_9', split='train', camera='cam')
    save(before / 'videos.json', [
        video | dict(shard_selected=2, retained=1, rejections={'unknown_repeated_consecutive_bbox': 8}),
        excl | dict(retained=0, excluded_reason='No complete 0/1 index mapping or no valid positive bbox'),
    ])
    save(before / 'inventory.json', [
        video | dict(annotation_sha256='sha', inspection={'annotation_frames': 10}),
        excl | dict(annotation_sha256='sha2', inspection={'annotation_frames': 5}),
    ])
    current_excl = excl | dict(annotated_frames=5, direct_candidates=0, shard_selected=0,
                               retained=0, bbox_count=0, annotation_sha256='sha2',
                               excluded_reason='No valid positive bbox at the published frame cadence')
    wisenet_comparison(tmp_path, [current, current_excl], before)
    with (tmp_path / 'metadata/wisenet_before_after.csv').open(newline='', encoding='utf-8') as stream:
        rows2 = {(r['level'], r['key']): r for r in csv.DictReader(stream)}
    assert rows2['split', 'train']['after_direct_candidates'] == '2'
    assert rows2['video', 'e.avi']['before_rejected'] == '5'


def test_availability_reports_group_camera_and_shortfall():
    inventory = [dict(source='wisenet', group='set_9', split='train', camera='cam2', video='avi')]
    result = availability(inventory, {'avi': {'selected': 7}}, {'quotas': {'wisenet': {'train': 20}}})
    assert result['wisenet/train'] == {'selected': 7, 'target': 20, 'shortfall_from_selected': 13}
    assert result['wisenet/train/group/set_9']['selected'] == result['wisenet/train/camera/cam2']['selected'] == 7
