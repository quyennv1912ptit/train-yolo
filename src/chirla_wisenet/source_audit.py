"""Bounded source screening; never a semantic bbox or chronology approval."""
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np
from tqdm.auto import tqdm

from .annotations import normalize, parse
from .core import Stop, atomic, digest, fingerprint, read_json, room, save, verify_files
from .qa import draw
from .video import capture, encode, phash, pixel_hash, sequential, video_info


def inspect_video(adapter, video, doc, cfg, scratch, output):
    name = video['video']
    rows, md = parse(doc, video['source'], name, 0)
    panel = f'alignment/{fingerprint(name)[:24]}.jpg'
    with adapter.stage(name, scratch, cfg['max_video_bytes'], cfg['reserve_bytes']) as path:
        record = dict(video_sha256=digest(path), bases=[], anchors=[], frames=[], files={},
                      rejections={}, info={}, state='EXCLUDED', reason='')
        try:
            with capture(path) as cap:
                _inspect_capture(cap, rows, md, cfg, record, output, panel, source=video['source'])
        except Stop as exc:
            if exc.code not in ('VIDEO_DECODE', 'FRAME_ALIGNMENT'):
                raise
            record.update(state='EXCLUDED', reason=str(exc),
                          issue='VIDEO_DECODE_FAILURE' if exc.code == 'VIDEO_DECODE' else 'FRAME_MAPPING_FAILURE')
    return record


def _inspect_capture(cap, rows, md, cfg, record, output, panel, *, source):
    info = video_info(cap, cfg['max_frame_pixels'])
    record['info'] = info
    w, h, n = (info[k] for k in ('width', 'height', 'source_frames'))
    if md.get('dimensions', [w, h]) != [w, h]:
        record.update(issue='FRAME_MAPPING_FAILURE', reason='Annotation/AVI dimensions differ')
    bases = [b for b in (0, 1) if rows and min(rows) >= b and max(rows) < n + b]
    normalized, rejected = {}, Counter()
    changes, direct_boxes = [], {}
    previous = None
    for a, row in sorted(rows.items()):
        if row.ignored or not row.boxes:
            rejected['ignored_or_empty'] += 1
            previous = None
            continue
        try:
            boxes, _ = normalize(row.boxes, w, h)
        except ValueError:
            rejected['invalid_bbox'] += 1
            previous = None
            continue
        if source == 'wisenet' and a % 5 == 0:
            direct_boxes[a] = boxes
        repeated = previous == (a - 1, boxes)
        if not cfg.get('auto_light') and len(bases) == 2 and previous and previous[0] == a - 1 and not repeated:
            changes.append(a)
        previous = (a, boxes)
        if repeated:
            rejected['consecutive_equal_boxes'] += 1
            continue
        normalized[a] = boxes
    nonrepeated = len(normalized)
    positive = sorted(direct_boxes if source == 'wisenet' and cfg.get('auto_light') else normalized)
    count = min(cfg['source_overlay_frames'], len(positive))
    anchors = [positive[(2*k+1)*len(positive)//(2*count)] for k in range(count)]
    if source == 'wisenet':
        normalized.update(direct_boxes)
    record.update(bases=bases, anchors=anchors, rejections=dict(rejected),
                  nonrepeated_valid_positives=nonrepeated,
                  valid_positive_count=nonrepeated + rejected['consecutive_equal_boxes'])
    if not record['reason'] and not (bases and anchors):
        record['reason'] = 'No complete 0/1 index mapping or no valid positive bbox'
    if source == 'wisenet':
        record['direct_candidates'] = len(direct_boxes)
        if not record['reason'] and not record['direct_candidates']:
            record['reason'] = 'No valid positive bbox at the published frame cadence'
    refs = {0, n//4, n//2, 3*n//4, n-1}
    panels = defaultdict(dict)
    by_index = defaultdict(list)
    for a in anchors:
        for b in bases:
            by_index[a-b].append((a, b))
    boundary = {i-b for i in (min(rows), max(rows)) for b in bases} if bases else set()
    change_count = min(36, len(changes))
    motion = [changes[(2*k+1)*len(changes)//(2*change_count)] for k in range(change_count)]
    motion_indices = {i for a in motion for i in (a-1, a)}
    motion_images, thumbnails = {}, {}
    neighbors = set() if cfg.get('auto_light') else {i for r in refs for i in (r-1, r, r+1) if 0 <= i < n}
    for idx, img in sequential(cap, sorted(refs | boundary | by_index.keys() | motion_indices | neighbors)):
        if idx in motion_indices or idx in neighbors:
            thumbnails[idx] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        for a in (idx, idx+1):
            if a in motion:
                labels = '\n'.join('0 ' + ' '.join(map(str, box)) for box in normalized[a])
                motion_images[a, idx] = tile(draw(img, labels), f'ann {a} | decoded {idx} | base {a-idx}')
        if img.shape[:2] != (h, w):
            raise Stop('FRAME_ALIGNMENT', 'Decoded frame dimensions differ from AVI metadata')
        if idx in refs:
            record['frames'].append(dict(index=idx, exact=pixel_hash(img), near=f'{phash(img):016x}'))
        for a, b in by_index.get(idx, ()):
            labels = '\n'.join('0 ' + ' '.join(map(str, box)) for box in normalized[a])
            panels[a][b] = (tile(img, f'raw {idx} | ann {a} | base {b}'),
                            tile(draw(img, labels), f'bbox | ann {a} | base {b}'))
    if panels:
        sheet = np.vstack([np.hstack([im for b in bases for im in panels[a][b]]) for a in anchors])
        data = encode(sheet, 89)
        room(output, len(data), cfg['reserve_bytes'])
        atomic(output / panel, data)
        record['files'][panel] = digest(output / panel)
    for frame in record['frames']:
        i = frame['index']
        scores = [motion_score(thumbnails[i], thumbnails[j]) for j in (i-1, i+1) if j in thumbnails and j in neighbors]
        if scores:
            frame['local_motion'] = round(max(scores), 5)
    if motion:
        scores = {a: motion_score(thumbnails[a-1], thumbnails[a]) for a in motion}
        strongest = sorted(sorted(motion, key=lambda a: (-scores[a], a))[:8])
        sheet = np.vstack([np.hstack([motion_images[a, a], motion_images[a, a-1]]) for a in strongest])
        name = panel.replace('alignment/', 'motion_alignment/')
        data = encode(sheet, 89)
        room(output, len(data), cfg['reserve_bytes'])
        atomic(output / name, data)
        record['files'][name] = digest(output / name)
        record['alignment'] = dict(resolved=False, sheet=name, tested=len(motion),
                                   anchors=[dict(annotation=a, changed_fraction=round(scores[a], 5)) for a in strongest],
                                   reason='Motion and changing boxes are not independent proof of index origin')
    if not record['reason']:
        record['state'] = 'STRUCTURAL_PASS' if len(bases) == 1 else 'BASE_AMBIGUOUS'


def motion_score(a, b):
    return float(np.mean(cv2.absdiff(a, b) >= 16))


def tile(img, title):
    h, w = img.shape[:2]
    scale = min(320/w, 180/h)
    canvas = np.zeros((204, 320, 3), dtype=np.uint8)
    x, y = max(1, int(w*scale)), max(1, int(h*scale))
    canvas[:y, :x] = cv2.resize(img, (x, y), interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, title, (5, 197), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
    return canvas


def inspect_all(adapters, inventory, cfg, scratch, output, load_doc):
    results = {}
    for video in tqdm(inventory, desc='Screen original AVIs and render alignment evidence'):
        name = video['video']
        marker = output / 'video_checks' / (fingerprint(name) + '.json')
        if marker.is_file():
            stored = read_json(marker)
            check = stored['record']
            if fingerprint(check) != stored['hash']:
                raise Stop('ARTIFACT_INVALID', f'Video audit cache changed: {name}')
            verify_files(output, check['files'])
        elif video['inspection'].get('excluded_reason'):
            check = dict(state='EXCLUDED', reason=video['inspection']['excluded_reason'],
                         issue='ANNOTATION_SCHEMA', video_sha256=None, bases=[], anchors=[], frames=[], files={},
                         info={}, rejections={})
            save(marker, {'record': check, 'hash': fingerprint(check)})
        else:
            doc, sha = load_doc(adapters[video['source']], video, cfg, scratch)
            if sha != video['annotation_sha256']:
                raise Stop('SOURCE_INTEGRITY', f'Annotation changed during audit: {name}')
            check = inspect_video(adapters[video['source']], video, doc, cfg, scratch, output)
            save(marker, {'record': check, 'hash': fingerprint(check)})
        results[name] = check
    return results


def compare(inventory, checks, warnings, distance):
    """Group cross-split signals; timestamp, metadata and pHash do not prove leakage."""
    risks = {}

    def identity(v):
        return v['source'], v['group'], v['split']

    def bucket(a, b):
        key = tuple(sorted((tuple(a), tuple(b))))
        return risks.setdefault(key, dict(id=fingerprint(key)[:16], groups=list(map(list, key)),
                                         warnings=[], confirmed=[], examples=[], counts={}))

    def add(risk, kind, example, confirmed=False):
        counts = risk['counts']
        counts[kind] = counts.get(kind, 0) + 1
        if counts[kind] <= 6:
            risk['confirmed' if confirmed else 'examples'].append(dict(kind=kind, **example))

    for warning in warnings:
        bucket(warning['first'], warning['second'])['warnings'].append(warning)
    for a, b in combinations(inventory, 2):
        if a['split'] == b['split']:
            continue
        va, vb = (checks[v['video']] for v in (a, b))
        paths = dict(videos=[a['video'], b['video']])
        same_camera = a['source'] == b['source'] and a['camera'] == b['camera'] and a['camera'] not in ('', 'unknown')
        risk = lambda: bucket(identity(a), identity(b))
        if va['video_sha256'] and va['video_sha256'] == vb['video_sha256']:
            add(risk(), 'exact_avi', paths, True)
        if a['annotation_sha256'] == b['annotation_sha256'] and all(v['inspection']['positives'] for v in (a, b)):
            add(risk(), 'equal_positive_annotation_bytes', paths)
        if same_camera and a.get('timestamp') and a['timestamp'] == b.get('timestamp'):
            add(risk(), 'same_camera_and_filename_timestamp', paths)
        best = None
        for fa in va['frames']:
            for fb in vb['frames']:
                d = (int(fa['near'], 16) ^ int(fb['near'], 16)).bit_count()
                match = dict(paths, indices=[fa['index'], fb['index']], distance=d)
                if fa['exact'] == fb['exact']:
                    add(risk(), 'exact_decoded_frame', match, True)
                elif d <= distance and (best is None or d < best['distance']):
                    best = match
        if best:
            add(risk(), 'representative_phash', best)
            counts = risk().setdefault('motion_matches', {})
            # Quantify the best match per AVI pair; not proof of an event or independence.
            fa, fb = [next(f for f in check['frames'] if f['index'] == i)
                      for check, i in zip((va, vb), best['indices'])]
            ma, mb = fa.get('local_motion'), fb.get('local_motion')
            kind = ('unknown' if ma is None or mb is None else 'dynamic' if min(ma, mb) >= .03
                    else 'static' if max(ma, mb) <= .003 else 'unknown')
            counts[kind] = counts.get(kind, 0) + 1
        key = tuple(sorted((identity(a), identity(b))))
        if same_camera and key in risks and risks[key]['warnings']:
            fields = ('width', 'height', 'fps', 'fourcc', 'source_frames')
            ma, mb = ([v['info'].get(k) for k in fields] for v in (va, vb))
            add(risks[key], 'timestamp_overlap_same_camera', dict(paths, camera=a['camera'],
                same_container_metadata=all(x is not None for x in ma) and ma == mb))
    return [risks[k] for k in sorted(risks)]


def regroup(risks):
    components = []
    for risk in risks:
        if not risk['confirmed']:
            continue
        groups = {tuple(g[:2]) for g in risk['groups']}
        for prior in [c for c in components if c & groups]:
            groups |= prior
            components.remove(prior)
        components.append(groups)
    return [sorted('/'.join(g) for g in c) for c in components]


def coverage(inventory, counts, cfg):
    """Audit retention by original group and camera, not just pooled row count."""
    result = {}
    for src, splits in cfg['quotas'].items():
        for split in splits:
            original = [v for v in inventory if v['source'] == src and v['split'] == split]
            kept = [v for v in original if counts.get(v['video'], 0) > 0]
            groups = {v['group'] for v in original}
            missing = sorted(groups - {v['group'] for v in kept})
            cameras = {v['camera'] for v in original} - {'unknown', ''}
            covered = cameras & {v['camera'] for v in kept}
            images = sum(counts[v['video']] for v in kept)
            issues = []
            if not images or images < cfg.get('minimum_images_per_source_split', 1):
                issues.append('insufficient images')
            if missing:
                issues.append('lost recording groups: ' + ', '.join(missing))
            if split != 'train':
                minimum = cfg.get('minimum_eval_images_per_group', 1)
                thin = sorted(g for g in groups - set(missing)
                              if sum(counts[v['video']] for v in kept if v['group'] == g) < minimum)
                if thin:
                    issues.append(f'eval groups below {minimum} images: ' + ', '.join(thin))
            if len(covered) < len(cameras)*cfg.get('minimum_camera_fraction_per_source_split', 0):
                issues.append('insufficient camera coverage')
            if len(kept) < len(original)*cfg.get('minimum_video_fraction_per_source_split', 0):
                issues.append('insufficient video retention')
            result[f'{src}/{split}'] = dict(images=images, videos=len(kept), missing_groups=missing,
                                            cameras=len(covered), original_cameras=len(cameras), issues=issues)
    return result


def write_summary(output, inventory, checks, risks, evidence_id):
    files = {name: sha for check in checks.values() for name, sha in check['files'].items()}
    files.update({r['comparison']: r['comparison_sha256'] for r in risks if 'comparison' in r})
    groups = regroup(risks)
    data = dict(evidence_id=evidence_id, videos=checks, risks=risks, suggested_group_components=groups,
                evidence_files=files)
    save(output / 'source_audit.json', data)
    lines = ['# Source audit', '', f'Evidence ID: `{evidence_id}`', '',
             'Structural pass verifies decode and geometric bounds only. Overlays are sampled: they do not certify coverage or direct annotation.',
             'WiseNET provenance is UNKNOWN unless independently evidenced. UNKNOWN is train-only, not a val/test fallback.',
             'Reported positives are before quota, spacing, provenance and exact duplicate filters.', '',
             '## Decisions at a glance', '']
    for src in sorted({v['source'] for v in inventory}):
        relevant = [v for v in inventory if v['source'] == src]
        counts = Counter(checks[v['video']]['state'] for v in relevant)
        lines.append(f'- {src}: {dict(counts)}')
        examples = {}
        for v in relevant:
            rec = checks[v['video']]
            if rec['files']:
                examples.setdefault((v['split'], rec['state']), next(iter(rec['files'])))
        for (split, state), link in sorted(examples.items()):
            lines.append(f'  - [{split} / {state} example]({link})')
    lines += ['', '## Cross-split signals', '',
              'Timestamps, pHash, camera and matching container metadata are warnings, not proof of a shared event.',
              'Five spaced raw frames/video are screened; static scenes, re-encodes and cross-camera recordings may evade or trigger the screen.']
    for r in risks:
        names = ' vs '.join('/'.join(g) for g in r['groups'])
        link = f" [frame comparison]({r['comparison']})" if 'comparison' in r else ''
        lines.append(f"- `{r['id']}` {names}: {'EXACT MATCH' if r['confirmed'] else 'REVIEW'}; "
                     f"time warnings={len(r['warnings'])}; {r['counts']}.{link}")
    for group in groups:
        lines.append(f"- Proposed constraint (not applied): keep {', '.join(group)} in one split.")
    lines += ['', '## Per-video checks', '', '| AVI | Group/split | Camera | State | Candidate bases | Positives* | Overlay | Reason |',
              '|---|---|---|---|---|---:|---|---|']
    for v in inventory:
        r = checks[v['video']]
        link = next(iter(r['files']), '')
        img = f'[view]({link})' if link else '—'
        lines.append(f"| `{v['video']}` | {v['group']}/{v['split']} | {v['camera']} | {r['state']} | "
                     f"{r['bases']} | {r.get('nonrepeated_valid_positives', 0)} | {img} | {r['reason']} |")
    atomic(output / 'SOURCE_AUDIT.md', ('\n'.join(lines) + '\n').encode())
    return data
