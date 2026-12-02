"""Seeded evaluation quality study; does not confer direct-label provenance."""
from collections import defaultdict
from random import Random

from tqdm.auto import tqdm

from .annotations import normalize, parse
from .core import Stop, atomic, digest, fingerprint, read_json, room, save, verify_files
from .qa import draw
from .video import capture, encode, pixel_hash, sequential


def stratified_indices(rows, width, height, seed, per_stratum=2):
    """Stratify by temporal thirds and bbox count; no resampling after review."""
    if not rows:
        return []
    strata = defaultdict(list)
    last = max(rows) + 1
    for idx, row in sorted(rows.items()):
        if not row.boxes or row.ignored:
            continue
        try:
            boxes, _ = normalize(row.boxes, width, height)
        except ValueError:
            continue
        strata[min(2, idx*3//last), min(len(boxes), 2)].append(idx)
    rng = Random(seed)
    return [dict(decoded_index=i, temporal_third=t, bbox_count_band='1' if count == 1 else '2+',
                 stratum_size=len(pool)) for (t, count), pool in sorted(strata.items())
            for i in sorted(rng.sample(pool, min(per_stratum, len(pool))))]


def make_eval_audit(adapters, inventory, plan, checks, cfg, scratch, output, get_doc, eid):
    """Optional, before eligibility: independent human raw/overlay audit, even if canonical eval is blocked."""
    rules = [(v, plan[v['video']]) for v in inventory if v['source'] == 'wisenet' and v['split'] != 'train'
             and plan[v['video']]['include']]
    key = fingerprint([eid, cfg['seed'], [(v['video'], r['base']) for v, r in rules]])
    dest = output / 'bbox_study' / key[:20]
    marker = dest / 'bbox_study.json'
    if marker.is_file():
        record = read_json(marker)
        if record['audit_id'] != fingerprint(record['design']):
            raise Stop('ARTIFACT_INVALID', 'BBox study manifest changed')
        verify_files(dest, record['design']['files'])
        return marker
    adapter = adapters['wisenet']
    samples, files = [], {}
    for v, rule in tqdm(rules, desc='Randomized WiseNET bbox study'):
        name = v['video']
        doc, sha = get_doc(adapter, v, cfg, scratch)
        if sha != v['annotation_sha256']:
            raise Stop('SOURCE_INTEGRITY', f'Annotation changed: {name}')
        rows, _ = parse(doc, 'wisenet', name, rule['base'])
        info = checks[name]['info']
        w, h = info['width'], info['height']
        chosen = stratified_indices(rows, w, h, f"{cfg['seed']}:{name}")
        if not chosen:
            continue
        by_index = {item['decoded_index']: item for item in chosen}
        with adapter.stage(name, scratch, cfg['max_video_bytes'], cfg['reserve_bytes']) as path:
            if digest(path) != rule['video_sha256']:
                raise Stop('SOURCE_INTEGRITY', f'AVI changed: {name}')
            with capture(path) as cap:
                for idx, img in sequential(cap, sorted(by_index)):
                    sample_id = fingerprint([name, idx])[:20]
                    boxes, _ = normalize(rows[idx].boxes, w, h)
                    labels = '\n'.join('0 ' + ' '.join(map(str, box)) for box in boxes)
                    assets = {}
                    for kind, pixels in [('raw', img), ('overlay', draw(img, labels))]:
                        asset = f'{kind}/{sample_id}.jpg'
                        data = encode(pixels, 92)
                        room(output, len(data), cfg['reserve_bytes'])
                        atomic(dest / asset, data)
                        files[asset] = digest(dest / asset)
                        assets[kind] = asset
                    samples.append(by_index[idx] | assets | dict(id=sample_id, video=name, split=v['split'],
                        group=v['group'], camera=v['camera'], annotation_frame=idx+rule['base'], provenance='UNKNOWN',
                        width=w, height=h, normalized_boxes=boxes, annotation_sha256=sha,
                        video_sha256=rule['video_sha256'], pixels_sha256=pixel_hash(img)))
    design = dict(evidence_id=eid, seed=cfg['seed'], samples=samples, files=files,
                  scope='Positive-only quality study, not canonical evaluation; no direct provenance inferred')
    audit_id = fingerprint(design)
    save(dest / 'bbox_study.request.json', dict(audit_id=audit_id, reviewer='', reviewed_at='',
         frames={s['id']: dict(alignment=None, completeness=None, evidence='') for s in samples}))
    atomic(dest / 'README.md', b'# WiseNET positive-only bbox study\n\nRead raw images first: independently count visible target persons under the source policy. Then compare overlays for missing persons, false boxes and drift. Record pass, fail or uncertain separately for alignment and completeness; include evidence. Do not replace failed frames. This is not a direct-label mapping, a clean-negative audit, or a canonical eval export. Report by recording group and camera; correlated frames are not independent.\n')
    save(marker, dict(audit_id=audit_id, design=design))
    return marker


def summarize_eval_review(marker, review):
    record = read_json(marker)
    samples = record['design']['samples']
    if not (isinstance(review, dict) and review.get('audit_id') == record['audit_id'] and
            all(isinstance(review.get(k), str) and review[k].strip() for k in ('reviewer', 'reviewed_at')) and
            isinstance(review.get('frames'), dict) and set(review['frames']) == {s['id'] for s in samples}):
        raise Stop('BBOX_STUDY_REVIEW_REQUIRED', 'Submit a complete real review bound to the study audit_id')
    counts = defaultdict(lambda: defaultdict(int))
    for s in samples:
        result = review['frames'][s['id']]
        if not isinstance(result, dict) or not isinstance(result.get('evidence'), str) or not result['evidence'].strip() or any(
                result.get(k) not in ('pass', 'fail', 'uncertain') for k in ('alignment', 'completeness')):
            raise Stop('BBOX_STUDY_REVIEW_REQUIRED', f'Incomplete alignment/completeness decision for {s["id"]}')
        for key in (s['split'], f"{s['split']}/{s['group']}", f"{s['split']}/camera/{s['camera']}"):
            for field in ('alignment', 'completeness'):
                counts[key][f'{field}_{result[field]}'] += 1
    save(marker.parent / 'review_result.json', dict(audit_id=record['audit_id'], counts=counts, review=review,
         canonical_eval_authorized=False, provenance='UNKNOWN'))
    # A separate, descriptive subset only; do not write data.yaml or a canonical lock.
    passed = [s for s in samples if all(review['frames'][s['id']][k] == 'pass'
              for k in ('alignment', 'completeness'))]
    duplicates = defaultdict(set)
    for s in samples:
        duplicates[s['pixels_sha256']].add(s['split'])
    passed = [s for s in passed if len(duplicates[s['pixels_sha256']]) == 1]
    save(marker.parent / 'research_subset.json', dict(audit_id=record['audit_id'],
         review_hash=fingerprint(review), selected=passed, sampled=len(samples),
         limitations=['WiseNET positive-only and provenance UNKNOWN', 'Post-audit subset; selection bias',
                      'Exact duplicates checked within study only; not an independent benchmark',
                      'Do not use as canonical YOLO val/test or for model selection']))
