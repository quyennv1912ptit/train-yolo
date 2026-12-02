"""Portable evidence investigation; previous Output is diagnostic, not approval."""
from collections import Counter, defaultdict

from .core import Stop, atomic, fingerprint, read_json, save


def classify(risk):
    if risk['confirmed']:
        return 'CONFIRMED_DUPLICATE'
    signals = set(risk['counts']) - {'timestamp_overlap_same_camera'}
    if not signals and risk['warnings']:
        return 'TIMESTAMP_ONLY_WARNING'
    if signals & {'equal_positive_annotation_bytes', 'same_camera_and_filename_timestamp'}:
        return 'HIGH_RISK_REVIEW'
    matches = risk.get('motion_matches', {})
    if matches.get('dynamic', 0) >= 2:
        return 'HIGH_RISK_REVIEW'
    if signals == {'representative_phash'} and matches.get('static', 0) and not (
            matches.get('dynamic') or matches.get('unknown')) and not risk['warnings']:
        return 'STATIC_SCENE_SIMILARITY'
    return 'INSUFFICIENT_EVIDENCE'


def exclusion(record, inspection):
    if record.get('issue'):
        return record['issue']
    if not record.get('info') or record.get('reason', '').startswith(('Decode ended', 'Unexpected decoded', 'Could not reset')):
        return 'VIDEO_DECODE_FAILURE'
    if 'dimensions differ' in record.get('reason', ''):
        return 'FRAME_MAPPING_FAILURE'
    if not inspection.get('annotation_frames'):
        return 'MISSING_FRAME_ANNOTATION'
    if not record.get('bases'):
        return 'FRAME_MAPPING_FAILURE'
    if not inspection.get('positives') and not inspection.get('flagged'):
        return 'NO_ANNOTATED_PERSON_PRESENCE_UNKNOWN'
    return 'NO_VALID_POSITIVE_LABELS'


def load_previous(path):
    for name in ('SOURCE_AUDIT.md', 'inventory.json', 'inspection.json', 'source_audit.json',
                 'cross_split_timestamp_warnings.json'):
        if not (path / name).is_file():
            raise Stop('PREVIOUS_EVIDENCE_INVALID', f'Missing {name} in {path}')
    inventory = read_json(path / 'inventory.json')
    if fingerprint(inventory) != read_json(path / 'inspection.json')['inventory_hash']:
        raise Stop('PREVIOUS_EVIDENCE_INVALID', 'Previous inventory hash mismatch')
    audit = read_json(path / 'source_audit.json')
    warnings = read_json(path / 'cross_split_timestamp_warnings.json')
    saved_warnings = [warning for risk in audit['risks'] for warning in risk['warnings']]
    if sorted(map(fingerprint, warnings)) != sorted(map(fingerprint, saved_warnings)):
        raise Stop('PREVIOUS_EVIDENCE_INVALID', 'Timestamp warnings differ from the previous audit')
    if set(audit['videos']) != {v['video'] for v in inventory}:
        raise Stop('PREVIOUS_EVIDENCE_INVALID', 'Previous source audit does not cover the inventory')
    from .core import digest
    return inventory, audit, warnings, digest(path / 'SOURCE_AUDIT.md')


def summarize(output, inventory, checks, risks, *, prior=None):
    issues = Counter()
    exclusions, cases = [], []
    for v in inventory:
        check = checks[v['video']]
        if check['state'] == 'EXCLUDED':
            reason = exclusion(check, v['inspection'])
            issues[v['source'], v['group'], v['split'], reason] += 1
            exclusions.append(dict(video=v['video'], source=v['source'], group=v['group'], split=v['split'],
                                   camera=v['camera'], reason=reason, detail=check.get('reason'), clean_negative=False))
        if check['state'] == 'BASE_AMBIGUOUS' and not check.get('alignment', {}).get('resolved'):
            cases.append(dict(priority=3 if v['split'] != 'train' else 4, kind='BASE_AMBIGUOUS', name=v['video'],
                              image=check.get('alignment', {}).get('sheet') or next(iter(check['files']), None)))
    for r in risks:
        kind = classify(r)
        if kind in ('CONFIRMED_DUPLICATE', 'HIGH_RISK_REVIEW', 'INSUFFICIENT_EVIDENCE'):
            cases.append(dict(priority=('CONFIRMED_DUPLICATE', 'HIGH_RISK_REVIEW', 'INSUFFICIENT_EVIDENCE').index(kind),
                              kind=kind, name=r['id'] + ' ' + ' vs '.join('/'.join(g) for g in r['groups']),
                              image=r.get('comparison')))
    cases.sort(key=lambda c: (c['priority'], c['name']))
    data = dict(prior=prior, scope='diagnostic only; not source approval',
                risks=[dict(r, classification=classify(r)) for r in risks],
                exclusions=exclusions, queue=cases)
    save(output / 'followup.json', data)
    lines = ['# Source follow-up', '', f'**{len(cases)} cases in queue; showing at most 10.**',
             'The limit applies to display only; it never clears other cases.', '', '## Signal counts', '']
    lines += [f'- {name}: {count}' for name, count in sorted(Counter(classify(r) for r in risks).items())]
    lines += ['', '## Exclusion counts (never clean negatives)', '']
    lines += [f'- {"/".join(key)}: {value}' for key, value in sorted(issues.items())]
    lines += ['', '## Review first', '']
    for c in cases[:10]:
        image = f" [sheet]({c['image']})" if c['image'] and not prior else ''
        lines.append(f"- **{c['kind']}** `{c['name']}`{image}")
    lines += ['', 'Full evidence and remaining cases: `followup.json`.',
              'Low-motion context is local to examined frames, not proof of recording independence.',
              'Prior-only classifications lack motion evidence. No file here is an approval.']
    atomic(output / 'FOLLOWUP.md', ('\n'.join(lines) + '\n').encode())
    return data


def wisenet_comparison(root, videos, baseline):
    """Compare observed output only; unknown legacy metrics stay blank, not zero."""
    import csv
    import io

    current = {v['video']: v for v in videos if v['source'] == 'wisenet'}
    before = {}
    if baseline:
        prior = read_json(baseline / 'videos.json')
        inventory = {v['video']: v for v in read_json(baseline / 'inventory.json')}
        if {v['video'] for v in prior if v['source'] == 'wisenet'} != set(current):
            raise Stop('BASELINE_MISMATCH', 'Previous WiseNET videos do not match this build inventory')
        boxes = Counter()
        import json
        with (baseline / 'samples.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['source'] == 'wisenet':
                    boxes[row['video']] += row['bbox_count']
        for v in prior:
            if v['source'] != 'wisenet':
                continue
            name = v['video']
            old = inventory[name]
            if any(v[k] != current[name][k] for k in ('group', 'camera', 'split')) or (
                    old['annotation_sha256'] != current[name]['annotation_sha256']):
                raise Stop('BASELINE_MISMATCH', f'Previous source/split mismatch: {name}')
            before[name] = v | {'annotated_frames': old['inspection']['annotation_frames'], 'bbox_count': boxes[name]}

    def describe(v):
        reasons = {k: n for k, n in v.get('rejections', {}).items() if k not in ('no_annotation', 'VIDEO_DECODE', 'FRAME_ALIGNMENT') and n}
        dedup = v.get('same_split_dedup', v.get('shard_selected', v['retained']) - v['retained'])
        if dedup:
            reasons['same_split_dedup'] = dedup
        if v.get('excluded_reason'):
            reasons['excluded_video_frames: ' + v['excluded_reason']] = max(
                0, v['annotated_frames'] - v['retained'] - sum(reasons.values()))
        return dict(annotated=v['annotated_frames'], direct_candidates=v.get('direct_candidates'),
                    rejected=v['annotated_frames'] - v['retained'], selected=v['retained'], boxes=v['bbox_count']), reasons

    levels = defaultdict(list)
    for name, v in current.items():
        for level, key in [('video', name), ('camera', v['camera']), ('recording_set', v['group']), ('split', v['split'])]:
            levels[v['split'], level, key].append(name)
    metrics = ('annotated', 'direct_candidates', 'rejected', 'selected', 'boxes')
    fields = ['split', 'level', 'key'] + [f'{side}_{metric}' for side in ('before', 'after') for metric in (*metrics, 'reasons')]
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fields, lineterminator='\n')
    writer.writeheader()
    import json
    for (split, level, key), names in sorted(levels.items()):
        row = dict(split=split, level=level, key=key)
        for side, dataset in [('before', before), ('after', current)]:
            if not dataset:
                continue
            records = [describe(dataset[name]) for name in names]
            for metric in metrics:
                values = [r[0][metric] for r in records]
                if all(v is not None for v in values):
                    row[f'{side}_{metric}'] = sum(values)
            reasons = Counter()
            for _, detail in records:
                reasons.update(detail)
            row[f'{side}_reasons'] = json.dumps(reasons, sort_keys=True, ensure_ascii=False)
        writer.writerow(row)
    atomic(root / 'metadata/wisenet_before_after.csv', output.getvalue().encode('utf-8'))


def availability(inventory, estimates, cfg):
    totals = defaultdict(Counter)
    for v in inventory:
        key = f"{v['source']}/{v['split']}"
        for group in (key, f"{key}/group/{v['group']}", f"{key}/camera/{v['camera']}"):
            totals[group].update(estimates.get(v['video'], {}))
    for src, splits in cfg['quotas'].items():
        for split, target in splits.items():
            row = totals[f'{src}/{split}']
            row['target'] = target
            for metric in ('geometric_positive_upper_bound', 'selected', 'retained'):
                if metric in row:
                    row['shortfall_from_' + metric] = max(0, target - row[metric])
    return {key: dict(value) for key, value in sorted(totals.items())}
