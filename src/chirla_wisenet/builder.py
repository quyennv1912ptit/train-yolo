import math
import platform
import shutil
import time
from collections import Counter
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path

import cv2
import requests
from tqdm.auto import tqdm

from .annotations import normalize, parse, quality
from .core import (Stop, atomic, digest, fingerprint, group_map, json_load, load_configs,
                   read_json, room, save, tree_hashes, verify_files, verify_lock)
from .followup import availability, classify, load_previous, wisenet_comparison
from .qa import assemble, audit, audit_yolo_yaml, make_group_previews, make_previews, report
from .review import auto_plan, candidate_review
from .sampling import allocate, choose
from .source_audit import compare, coverage, inspect_all, write_summary
from .sources import ChirlaSource, WiseSource, discover_inputs, resolve_inputs
from .video import capture, encode, inspect_seek, phash, pixel_hash, sequential, video_info


def environment():
    import numpy
    return dict(python=platform.python_version(), platform=platform.platform(), cv2=cv2.__version__,
                numpy=numpy.__version__, dependencies={name: metadata.version(name) for name in
                ('PyYAML', 'requests', 'tqdm')}, ffmpeg=next((line.strip() for line in
                cv2.getBuildInformation().splitlines() if 'FFMPEG:' in line), 'unknown'))


def selected_rows(rows, review, video, info, quota, cfg):
    usable, categories, reasons = {}, {}, Counter()
    if rows and max(rows) >= info['source_frames']:
        raise Stop('FRAME_ALIGNMENT', f"Annotation index outside AVI: {video['video']}")
    reasons['no_annotation'] = info['source_frames'] - len(rows)
    previous = None
    has_unknown = False
    pdman = video['source'] == 'wisenet' and review.get('published_pdman') is True
    for i, row in sorted(rows.items()):
        q = quality(row, review, video['source'])
        if q in ('ignore_or_invalid', 'empty_unverified') or (
                q == 'propagation_unknown' and video['split'] != 'train' and not review.get('sampled_eval')):
            reasons[q] += 1
            previous = None
            continue
        try:
            boxes, clipped = normalize(row.boxes, info['width'], info['height'])
        except ValueError:
            reasons['invalid_bbox'] += 1
            previous = None
            continue
        if pdman and i % 5 != 0:
            reasons['propagated_not_selected'] += 1
            continue
        if pdman:
            q = 'direct_by_published_cadence'
        repeated = previous == (i-1, boxes)
        previous = (i, boxes)
        if q == 'propagation_unknown' and review.get('conservative_unknown'):
            if repeated:
                reasons['unknown_repeated_consecutive_bbox'] += 1
                continue
            has_unknown = True
        usable[i] = (boxes, clipped, q, row.occluded)
        categories[i] = (min(len(boxes), 4), min(w*h for _, _, w, h in boxes) < .01, row.occluded)
    spacing = cfg['minimum_spacing_seconds']
    if has_unknown:
        spacing = max(spacing, cfg['unknown_train_spacing_seconds'])
    if pdman and video['split'] == 'train':
        spacing = 1 / cfg['wisenet_train_max_fps']
    target = choose(categories, quota, math.ceil(spacing*info['fps']),
                    cfg['seed'], video['split'] == 'train' and not pdman)
    reasons['not_sampled'] = len(usable) - len(target)
    return {i: usable[i] for i in target}, reasons


def process(adapter, video, doc, review, quota, cfg, scratch, shard):
    start = time.perf_counter()
    shard.mkdir(parents=True, exist_ok=True)
    args = scratch, cfg['max_video_bytes'], cfg['reserve_bytes']
    with adapter.stage(video['video'], *args) as path, capture(path) as cap:
        video_hash = digest(path)
        if review.get('video_sha256', video_hash) != video_hash:
            raise Stop('SOURCE_INTEGRITY', f"AVI changed since audit: {video['video']}")
        info = video_info(cap, cfg['max_frame_pixels'])
        rows, md = parse(doc, video['source'], video['video'], review['base'])
        if 'dimensions' in md and md['dimensions'] != [info['width'], info['height']]:
            raise Stop('FRAME_ALIGNMENT', f"Annotation and AVI dimensions differ: {video['video']}")
        selected, rejected = selected_rows(rows, review, video, info, quota, cfg)
        diagnostics = {'production': 'sequential_grab'} if review.get('sampled_eval') else inspect_seek(cap, list(selected))
        output, files, jpeg_bytes = [], {}, 0
        last_train, probe_hashes = None, []
        for i, img in sequential(cap, selected):
            if img.shape[:2] != (info['height'], info['width']):
                raise Stop('FRAME_ALIGNMENT', 'Decoded dimensions differ from inventory')
            boxes, clipped, q, occluded = selected[i]
            p = phash(img)
            pixels = pixel_hash(img)
            # Record all decoded sampled hashes, including train-thinned frames, for leakage QA.
            probe_hashes.append(pixels)
            if review.get('published_pdman') and video['split'] == 'train':
                gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
                if last_train and (p ^ last_train[0]).bit_count() <= 2 and boxes == last_train[1] and (
                        cv2.absdiff(gray, last_train[2]).mean() <= 1.0):
                    rejected['train_local_near_duplicate'] += 1
                    continue
                last_train = (p, boxes, gray)
            elif review.get('sampled_eval') and video['split'] == 'train':
                signature = (p, boxes)
                if last_train and (p ^ last_train[0]).bit_count() <= 2 and boxes == last_train[1]:
                    rejected['train_local_near_duplicate'] += 1
                    continue
                last_train = signature
            name = f"{fingerprint(video['video'])[:20]}_{i:08d}"
            im, lb = f'{name}.jpg', f'{name}.txt'
            data = encode(img, cfg['jpeg_quality'])
            room(shard, len(data), cfg['reserve_bytes'])
            jpeg_bytes += len(data)
            if jpeg_bytes > cfg['jpeg_limit_bytes']:
                raise Stop('RESOURCE_LIMIT', 'Remaining cumulative JPEG budget exceeded')
            atomic(shard / im, data)
            atomic(shard / lb, ''.join('0 ' + ' '.join(f'{x:.10f}' for x in box) + '\n' for box in boxes).encode())
            files[im], files[lb] = digest(shard / im), digest(shard / lb)
            output.append(dict(image=im, label=lb, frame_index=i, annotation_frame=i+review['base'],
                               width=info['width'], height=info['height'], bbox_count=len(boxes),
                               pixels_sha256=pixels, jpeg_sha256=files[im], phash=f'{p:016x}',
                               provenance='UNKNOWN' if q == 'propagation_unknown' else q,
                               min_area=min(w*h for _, _, w, h in boxes), clipped=clipped, occluded_flag=occluded,
                               quality=q))
    result = dict(rows=output, files=files, info=info | md, rejections=dict(rejected),
                  video_sha256=video_hash, jpeg_bytes=jpeg_bytes,
                  annotation_frames=len(rows), seek_probe=diagnostics, sampled_pixel_hashes=probe_hashes,
                  direct_candidates=(len(selected) + rejected['not_sampled'] if review.get('published_pdman') else None),
                  seconds=time.perf_counter()-start)
    result['digest'] = fingerprint(result)
    save(shard / 'shard.json', result)
    return result


def get_doc(adapter, video, cfg, scratch):
    with adapter.stage(video['annotation'], scratch, cfg['max_annotation_bytes'], cfg['reserve_bytes']) as p:
        try:
            return json_load(p.read_bytes()), digest(p)
        except (ValueError, UnicodeError):
            raise Stop('ANNOTATION_INVALID', f"Malformed annotation JSON: {video['annotation']}") from None


def inventory_evidence(doc, video):
    rows, md = parse(doc, video['source'], video['video'], 0)
    indices = sorted(rows)
    repeated = sum(rows[b].boxes == rows[a].boxes and bool(rows[a].boxes)
                   for a, b in zip(indices, indices[1:]) if b == a+1)
    return dict(metadata=md, annotation_frames=len(rows), first=indices[:10], last=indices[-10:],
                positives=sum(bool(r.boxes) for r in rows.values()),
                adjacent_equal_nonempty_boxes=repeated, flagged=sum(r.ignored for r in rows.values()))


def inspect_sources(adapters, cfg, groups, scratch, evidence):
    inventory = [v for a in adapters.values() for v in a.inventory()]
    discovered = {(v['source'], v['group']) for v in inventory}
    if discovered != set(groups):
        raise Stop('SPLIT_INVALID', f'Group mismatch: requested only={sorted(set(groups)-discovered)}; source only={sorted(discovered-set(groups))}')
    for v in tqdm(inventory, desc='Inspect annotations'):
        v['split'] = groups[v['source'], v['group']]
        v['annotation_sha256'] = None
        try:
            if v.get('annotation_missing'):
                raise Stop('ANNOTATION_INVALID', 'Missing original annotation member')
            doc, v['annotation_sha256'] = get_doc(adapters[v['source']], v, cfg, scratch)
            v['inspection'] = inventory_evidence(doc, v)
        except Stop as exc:
            if exc.code not in ('SOURCE_SCHEMA', 'ANNOTATION_INVALID'):
                raise
            v['inspection'] = dict(metadata={}, positives=0, annotation_frames=0, excluded_reason=str(exc))
        if v['source'] == 'wisenet':
            cameras = v['inspection']['metadata'].get('cameras', [])
            v['camera'] = cameras[0] if cameras else 'unknown'
    save(evidence / 'inventory.json', inventory)
    return inventory


def timestamp_warnings(inventory, checks=None):
    from datetime import datetime, timedelta
    from itertools import combinations
    spans = {}
    for v in inventory:
        times = v['inspection']['metadata'].get('time_range', [])
        basis = 'annotation_clock'
        if v['source'] == 'chirla' and v.get('timestamp'):
            stamp = v['timestamp']
            times = [stamp[:10] + 'T' + stamp[11:]] * 2
            basis = 'filename_clock_plus_avi_duration_estimate'
        if len(times) != 2:
            continue
        try:
            lo, hi = (datetime.fromisoformat(t) for t in times)
        except ValueError:
            continue
        aware = lo.utcoffset() is not None
        if aware != (hi.utcoffset() is not None):
            continue
        if basis.startswith('filename') and checks:
            hi += timedelta(seconds=checks[v['video']]['info'].get('duration_seconds', 0))
        key = (v['source'], v['group'], v['split'], aware, basis)
        start, end = spans.get(key, (lo, hi))
        spans[key] = (min(start, lo), max(end, hi))
    return [dict(first=list(a[:3]), second=list(b[:3]), clock=a[4], timezone_known=a[3],
                 intervals=[[x.isoformat() for x in spans[k]] for k in (a,b)])
            for a,b in combinations(sorted(spans),2) if a[0]==b[0] and a[2]!=b[2] and a[3:]==b[3:]
            and max(spans[a][0],spans[b][0]) <= min(spans[a][1],spans[b][1])]


def build_shards(adapters, cfg, inventory, review, work, scratch):
    included = [v for v in inventory if review['videos'][v['video']]['include']]
    budget = allocate(included, cfg['quotas'], cfg['seed'])
    results, remaining = {}, cfg['jpeg_limit_bytes']
    for v in tqdm(included, desc='Build/reuse video shards'):
        name = v['video']
        shard = work / 'shards' / fingerprint(name)
        marker = shard / 'shard.json'
        if marker.is_file():
            data = read_json(marker)
            if data['digest'] != fingerprint({k: val for k, val in data.items() if k != 'digest'}):
                raise Stop('ARTIFACT_INVALID', f'Corrupt shard marker: {name}')
            verify_files(shard, data['files'])
        else:
            doc, h = get_doc(adapters[v['source']], v, cfg, scratch)
            if h != v['annotation_sha256']:
                raise Stop('SOURCE_INTEGRITY', f'Annotation changed during build: {name}')
            try:
                data = process(adapters[v['source']], v, doc, review['videos'][name], budget[name],
                               cfg | {'jpeg_limit_bytes': remaining}, scratch, shard)
            except Stop as exc:
                if exc.code not in ('VIDEO_DECODE', 'FRAME_ALIGNMENT'):
                    raise
                if shard.is_dir():
                    shutil.rmtree(shard)
                print(f'EXCLUDED {name}: {exc}', flush=True)
                data = dict(rows=[], files={}, jpeg_bytes=0, rejections={exc.code: 1}, excluded_reason=str(exc),
                            video_sha256=review['videos'][name]['video_sha256'])
                data['digest'] = fingerprint(data)
                save(marker, data)
        remaining -= data['jpeg_bytes']
        if remaining < 0:
            raise Stop('RESOURCE_LIMIT', 'Cumulative JPEG budget exceeded')
        results[name] = data | {'shard': shard}
    return results


def write_manifest(root, samples):
    import csv
    import io
    fields = ('source', 'split', 'group', 'camera', 'timestamp', 'video', 'annotation', 'annotation_sha256',
              'frame_index', 'annotation_frame', 'image', 'label', 'width', 'height', 'bbox_count',
              'provenance', 'quality', 'pixels_sha256', 'jpeg_sha256', 'label_sha256', 'phash')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fields, extrasaction='ignore', lineterminator='\n')
    writer.writeheader()
    writer.writerows(samples)
    atomic(root / 'metadata/dataset_manifest.csv', stream.getvalue().encode('utf-8'))


def candidate(work, inventory, results, configs, source_review, evidence, provenance, baseline=None):
    import json
    root = work / 'candidate'
    checkpoint = work / 'candidate.json'
    if checkpoint.exists():
        manifest = read_json(checkpoint)
        if fingerprint(manifest['files']) != manifest['candidate_id']:
            raise Stop('ARTIFACT_INVALID', 'Corrupt candidate marker')
        verify_files(root, manifest['files'])
        paths = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        if paths != set(manifest['files']):
            raise Stop('ARTIFACT_INVALID', 'Unexpected files in cached candidate')
        manifest['blocked'] = read_json(root / 'metadata/qa_status.json')['blocked']
        return root, manifest
    if root.exists():
        shutil.rmtree(root)
    try:
        samples, near, rejections = assemble(root, inventory, results, configs['dataset'])
    except Stop as exc:
        if exc.code == 'LEAKAGE_STOP':
            raise Stop('LEAKAGE_REVIEW_REQUIRED', f'{exc} Keep both affected recording groups in one split; no change applied.') from exc
        raise
    counts = Counter(r['video'] for r in samples)
    box_counts = Counter()
    for r in samples:
        box_counts[r['video']] += r['bbox_count']
    retention = coverage(inventory, counts, configs['dataset'])
    actual = availability(inventory, {v['video']: {'retained': counts[v['video']]} for v in inventory}, configs['dataset'])
    blocked = [f'{key}: {", ".join(r["issues"])}' for key, r in retention.items() if r['issues']]
    stats = audit(root, samples)
    source_audit = read_json(evidence / 'source_audit.json')
    risks = [r for r in source_audit['risks'] if classify(r) == 'HIGH_RISK_REVIEW']
    videos = []
    for v in inventory:
        name = v['video']
        x = results.get(name, {})
        audit_rec = source_audit['videos'][name]
        direct_candidates = x.get('direct_candidates', audit_rec.get('direct_candidates'))
        if direct_candidates is None and v['source'] == 'wisenet' and audit_rec.get('info') and (
                audit_rec.get('valid_positive_count') == 0 or (
                    not v['inspection'].get('positives') and not v['inspection'].get('excluded_reason'))):
            direct_candidates = 0
        videos.append({k: v[k] for k in ('source', 'split', 'video', 'group', 'camera')} |
                      {k: x[k] for k in ('info', 'annotation_frames', 'rejections', 'seek_probe', 'seconds', 'video_sha256') if k in x} |
                      dict(annotated_frames=v['inspection']['annotation_frames'], direct_candidates=direct_candidates,
                            shard_selected=len(x.get('rows', [])), retained=counts[name], bbox_count=box_counts[name],
                            annotation_sha256=v['annotation_sha256'], same_split_dedup=len(x.get('rows', []))-counts[name],
                           excluded_reason=(None if counts[name] else x.get('excluded_reason') or
                                            source_review['videos'][name].get('reason') or 'No retained eligible frame'),
                           qa='PASS' if counts[name] else 'EXCLUDED'))
    for name in ('source_audit.json', 'cross_split_timestamp_warnings.json'):
        atomic(root / 'metadata' / name, (evidence / name).read_bytes())
    save(root / 'metadata/coverage.json', retention)
    save(root / 'metadata/availability.json', actual)
    save(root / 'metadata/source_build_plan.json', source_review['videos'])
    save(root / 'metadata/inventory.json', inventory)
    save(root / 'metadata/videos.json', videos)
    wisenet_comparison(root, videos, baseline)
    save(root / 'metadata/stats.json', stats)
    save(root / 'metadata/near_duplicates.json', near)
    save(root / 'metadata/build.json', provenance | {'configs': configs, 'rejections': rejections})
    write_manifest(root, samples)
    atomic(root / 'metadata/samples.jsonl', b''.join((json.dumps({k: r[k] for k in r if k != 'inspection'},
                  sort_keys=True, allow_nan=False)+'\n').encode() for r in samples))
    for name in ('WISE_LICENSE.txt', 'WISE_README.md', 'CHIRLA_CARD.md'):
        if (evidence / name).exists():
            atomic(root / 'metadata' / name, (evidence / name).read_bytes())
    atomic(root / 'data.yaml', b'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n')
    audit_yolo_yaml(root)
    make_previews(root, samples, configs['dataset']['seed'])
    restored = {name for name, rule in source_review['videos'].items() if rule.get('restored_base')}
    groups = make_group_previews(root, samples, configs['dataset']['seed'], restored=restored)
    save(root / 'metadata/qa_groups.json', groups)
    save(root / 'metadata/qa_status.json', dict(blocked=blocked, visual='NEEDS_VISUAL_REVIEW',
         structural='PASS', warning_groups=len(source_audit['risks']), excluded=sum(not v['retained'] for v in videos)))
    parts = sorted((root / 'previews').glob('*.jpg'))
    text = report(stats, rejections, videos, near, configs['sources'])
    text += '\n## Benchmark and training readiness\n\n'
    text += '- BLOCKED: ' + '; '.join(blocked) + '\n' if blocked else '- NEEDS_VISUAL_REVIEW: candidate is not a locked dataset.\n'
    text += ('\n## WiseNET PD-MAN\n\n'
             '- [Published protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/): zero-based frame numbers, '
             'direct cadence 0, 5, 10, …; intermediate labels are propagated and not exported. '
             'Cadence is documented provenance, not an independent verification of individual labels.\n'
             '- [Before/after by video, camera and recording set](metadata/wisenet_before_after.csv). '
             'Blank values mean unavailable/not measured. Rejected = annotated minus retained, including policy exclusions.\n'
             f'- Restored AVIs with retained frames: {sum(bool(counts[n]) for n in restored)}. '
             'Check each restored AVI in the group sheets for base-0 alignment.\n')
    text += '\n## Group sheets — inspect raw people first, then overlay\n'
    for group, sheet in groups.items():
        text += f"- [{group}]({sheet['sheet']}) — {len(sheet['images'])} sampled images\n"
    text += f"\n- Source-level warning groups: {len(source_audit['risks'])}. Timestamp/pHash alone are not confirmed leakage.\n"
    for r in risks[:10]:
        links = []
        for name in dict.fromkeys(name for match in r['examples'][:1] for name in match['videos']):
            assets = source_audit['videos'][name]['files']
            asset = next((a for a in assets if a.startswith('alignment/')), None)
            if asset:
                verify_files(evidence, {asset: assets[asset]})
                target = f'previews/source/{Path(asset).name}'
                atomic(root / target, (evidence / asset).read_bytes())
                links.append(f'[{name}]({target})')
        text += f"- Higher-risk signal `{r['id']}`: {' vs '.join('/'.join(g) for g in r['groups'])}; {r['counts']}. {'; '.join(links)}\n"
    if len(risks) > 10:
        text += f'\n- {len(risks)-10} additional unconfirmed higher-risk signals are listed in `metadata/source_audit.json`.\n'
    text += f'\n- Image bytes: {sum((root / r["image"]).stat().st_size for r in samples)}\n'
    text += '\n## Examples\n' + ''.join(f'\n![{p.stem}]({p.relative_to(root).as_posix()})\n' for p in parts[:3])
    atomic(root / 'DATASET_REPORT.md', text.encode())
    files = tree_hashes(root)
    manifest = dict(files=files, candidate_id=fingerprint(files), blocked=blocked)
    if not blocked:
        save(work / 'visual_review.request.json', dict(candidate_id=manifest['candidate_id'], reviewer='',
             reviewed_at='', leakage_found=None, serious_signals_checked=None,
             groups={g: dict(alignment=None, completeness=None) for g in groups}))
    save(checkpoint, manifest)
    # Candidate is complete and fingerprinted; do not keep a second tree in Kaggle Output.
    shard_root = work / 'shards'
    if shard_root.is_dir():
        shutil.rmtree(shard_root)
    return root, manifest


def import_inspection(prior, evidence, adapters, groups):
    inventory, old, _, _ = load_previous(prior)
    native = {v['video']: v for adapter in adapters.values() for v in adapter.inventory()}
    if set(native) != {v['video'] for v in inventory} or any(
            any(v.get(k) != native[v['video']].get(k) for k in ('source', 'group', 'annotation', 'size')) or
            groups.get((v['source'], v['group'])) != v['split'] for v in inventory):
        raise Stop('ARTIFACT_INVALID', 'Previous audit does not match the pinned source inventory and fixed splits')
    for name, record in old['videos'].items():
        rel = f'video_checks/{fingerprint(name)}.json'
        stamp = read_json(prior / rel)
        if fingerprint(record) != stamp['hash'] or stamp['record'] != record:
            raise Stop('ARTIFACT_INVALID', f'Previous video audit hash mismatch: {name}')
        verify_files(prior, record['files'])
        for asset in record['files']:
            atomic(evidence / asset, (prior / asset).read_bytes())
        save(evidence / rel, stamp)
    save(evidence / 'inventory.json', inventory)
    save(evidence / 'inspection.json', {'inventory_hash': fingerprint(inventory)})


def _run(settings, config_path, code_id, output):
    env = environment()
    configs = load_configs(config_path)
    cfg, sources = configs['dataset'], configs['sources']
    groups = group_map(configs['splits'])
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if 'YES' not in env['ffmpeg']:
        raise Stop('DEPENDENCY_INVALID', 'OpenCV FFmpeg backend required')
    save(output / 'environment.json', env)
    if settings.get('terms_confirmed') is not True:
        raise Stop('TERMS_REVIEW_REQUIRED', 'Read the official terms and WiseNET archive license before setting TERMS_CONFIRMED = True')
    input_root = Path(settings['input_root'])
    layout = discover_inputs(input_root)
    discovery_path = output / 'input_discovery.json'
    found = {kind: [str(path) for path in paths] for kind, paths in layout.items()}
    save(discovery_path, {'found': found})
    print('Input discovery:', found, flush=True)
    if settings.get('input_check_only') is True:
        raise Stop('INPUT_CHECK_ONLY', f'Input inspection complete: {discovery_path}. No source access or build attempted.')
    mirror, wise_file = resolve_inputs(layout, settings.get('chirla_root'), settings.get('wise_archive'),
                                     allow_hf=settings.get('chirla_from_hf') is True,
                                     allow_wise_remote=settings.get('wise_from_4tu') is True or settings.get('wise_full_fallback') is True)
    scratch = Path(settings['scratch'])
    scratch.mkdir(parents=True, exist_ok=True)
    save(discovery_path, dict(found=found, chirla=str(mirror) if mirror else 'hf',
                              wisenet=str(wise_file) if wise_file else 'remote'))
    evidence = output / 'evidence' / fingerprint([configs, code_id, env])[:20]
    evidence.mkdir(parents=True, exist_ok=True)
    print('Evidence:', evidence)
    reserve = cfg['reserve_bytes']
    room(output, 0, reserve)
    with ExitStack() as stack:
        session = stack.enter_context(requests.Session())
        chirla = ChirlaSource(session, sources['chirla'], mirror)
        wise = WiseSource(session, sources['wisenet'], wise_file, scratch, reserve, settings.get('wise_full_fallback') is True)
        stack.callback(wise.zip.close)
        adapters = {'chirla': chirla, 'wisenet': wise}
        if chirla.card:
            atomic(evidence / 'CHIRLA_CARD.md', chirla.card)
        for member, name in [('LICENSE.txt', 'WISE_LICENSE.txt'), ('README.md', 'WISE_README.md')]:
            atomic(evidence / name, wise.small(wise.root + member, 1024**2))
        prior = settings.get('previous_evidence')
        inventory_file = evidence / 'inventory.json'
        if prior and not (evidence / 'inspection.json').is_file():
            import_inspection(Path(prior), evidence, adapters, groups)
        if inventory_file.is_file() and (evidence / 'inspection.json').is_file():
            inventory = read_json(inventory_file)
            if fingerprint(inventory) != read_json(evidence / 'inspection.json')['inventory_hash']:
                raise Stop('ARTIFACT_INVALID', 'Inspection cache failed hash check')
        else:
            inventory = inspect_sources(adapters, cfg, groups, scratch, evidence)
            save(evidence / 'inspection.json', {'inventory_hash': fingerprint(inventory)})
        checks = inspect_all(adapters, inventory, cfg | {'auto_light': True}, scratch, evidence, get_doc)
        warnings = timestamp_warnings(inventory, checks)
        save(evidence / 'cross_split_timestamp_warnings.json', warnings)
        risks = compare(inventory, checks, warnings, cfg['near_hash_distance'])
        eid = fingerprint([configs, code_id, env, inventory, checks, warnings, risks])
        write_summary(evidence, inventory, checks, risks, eid)
        if any(r['confirmed'] for r in risks):
            raise Stop('LEAKAGE_STOP', f'Exact cross-split matches: {evidence / "SOURCE_AUDIT.md"}; no split changes applied')
        plan = auto_plan(inventory, checks)
        source_review = dict(evidence_id=eid, videos=plan)
        mode = {'chirla': 'pinned_hub_blob', 'wisenet': wise.mode}
        baseline = Path(settings['wisenet_baseline']) if settings.get('wisenet_baseline') else None
        if baseline and not all((baseline / file).is_file() for file in ('videos.json', 'inventory.json', 'samples.jsonl')):
            raise Stop('BASELINE_MISMATCH', 'WISE_BASELINE_METADATA must point to the previous candidate or dataset metadata directory')
        baseline_id = {file: digest(baseline / file) for file in ('videos.json', 'inventory.json', 'samples.jsonl')} if baseline else None
        key = fingerprint([configs, code_id, env, eid, plan, mode, baseline_id])
        work = output / 'runs' / key
        work.mkdir(parents=True, exist_ok=True)
        if settings.get('resume_run'):
            restore(Path(settings['resume_run']), work, key, reserve)
        save(work / 'run.json', {'key': key})
        final = output / 'datasets' / key / 'dataset'
        if final.is_dir():
            return final, verify_lock(final)
        if (work / 'candidate.json').exists():
            results = {}
        else:
            results = build_shards(adapters, cfg, inventory, source_review, work, scratch)
        root, manifest = candidate(work, inventory, results, configs, source_review, evidence,
                                   dict(run_key=key, evidence_id=eid, mode=mode, environment=env, code_id=code_id,
                                         wisenet_baseline=baseline_id), baseline=baseline)
        print('Candidate:', root)
        visual = approval(settings.get('visual_review'), input_root, 'visual_review.json')
        if manifest['blocked']:
            raise Stop('SOURCE_COVERAGE_INSUFFICIENT', f"{'; '.join(manifest['blocked'])}. See {root / 'DATASET_REPORT.md'}")
        if visual is None and settings.get('skip_visual_review') is True:
            return finalize(root, manifest, final, key, None, None, reserve)
        try:
            groups = read_json(root / 'metadata/qa_groups.json')
            visual_id = candidate_review(visual, manifest['candidate_id'], groups)
        except Stop as exc:
            raise Stop(exc.code, f'{exc} Report: {root / "DATASET_REPORT.md"}') from exc
        return finalize(root, manifest, final, key, visual, visual_id, reserve)


def approval(explicit, input_root, name):
    candidates = sorted(input_root.glob('*'))
    candidates = [p / name for p in [input_root, *candidates] if (p / name).is_file()]
    if explicit:
        candidates = [Path(explicit)]
    if len(candidates) > 1:
        raise Stop('INPUT_AMBIGUOUS', f'Multiple {name} files; set explicit path')
    return read_json(candidates[0]) if candidates else None


def restore(source, work, key, reserve):
    if read_json(source / 'run.json')['key'] != key:
        raise Stop('ARTIFACT_INVALID', 'Mounted checkpoint was built with different inputs/config/code/runtime')
    complete = (source / 'candidate.json').is_file() and (source / 'candidate').is_dir()
    entries = ('candidate', 'candidate.json', 'visual_review.request.json') if complete else ('shards',)
    for entry in entries:
        origin, dest = source / entry, work / entry
        if not origin.exists() or dest.exists():
            continue
        pending = dest.with_suffix(dest.suffix + '.restore')
        if pending.is_dir():
            shutil.rmtree(pending)
        elif pending.is_file():
            pending.unlink()
        files = [origin] if origin.is_file() else [p for p in origin.rglob('*') if p.is_file()]
        room(work, sum(p.stat().st_size for p in files), reserve)
        if origin.is_dir():
            shutil.copytree(origin, pending)
        else:
            shutil.copyfile(origin, pending)
        pending.rename(dest)


def finalize(root, manifest, final, key, review, visual_id, reserve):
    import os
    final.parent.mkdir(parents=True, exist_ok=True)
    pending = final.with_name('.publishing')
    if pending.exists():
        shutil.rmtree(pending)
    def copy(src, dest):
        try:
            os.link(src, dest)
        except OSError:
            room(final.parent, Path(src).stat().st_size, reserve)
            shutil.copyfile(src, dest)
    shutil.copytree(root, pending, copy_function=copy)
    skipped = review is None
    visual_record = dict(candidate_id=manifest['candidate_id'], status='SKIPPED_BY_USER',
                         human_reviewed=False) if skipped else review
    save(pending / 'metadata/visual_review.json', visual_record)
    report_path = pending / 'DATASET_REPORT.md'
    if skipped:
        text = report_path.read_bytes().replace(
            b'Human overlay and serious-signal review: PENDING.',
            b'Human overlay and serious-signal review: SKIPPED_BY_USER (NOT_VERIFIED).')
        text = text.replace(
            b'| Representative bbox and coverage | NEEDS_VISUAL_REVIEW |',
            b'| Representative bbox and coverage | NOT_VERIFIED (SKIPPED_BY_USER) |')
        text = text.replace(
            b'NEEDS_VISUAL_REVIEW: candidate is not a locked dataset.',
            b'AUTO_LOCKED (human visual review skipped): automatic QA passed; visual alignment/completeness NOT_VERIFIED.')
    else:
        text = report_path.read_bytes().replace(
            b'Human overlay and serious-signal review: PENDING.',
            b'Human overlay and serious-signal review: APPROVED by recorded reviewer.')
        text = text.replace(
            b'| Representative bbox and coverage | NEEDS_VISUAL_REVIEW |',
            b'| Representative bbox and coverage | PASS |')
        text = text.replace(
            b'NEEDS_VISUAL_REVIEW: candidate is not a locked dataset.',
            b'PASS: ready for training and positive-only sampled-QA benchmark under the declared limits.')
    atomic(report_path, text)
    status_path = pending / 'metadata/qa_status.json'
    if status_path.exists():
        save(status_path, read_json(status_path) | {'visual': 'SKIPPED_BY_USER' if skipped else 'PASS'})
    files = tree_hashes(pending)
    save(pending / 'metadata/dataset_lock.json', dict(schema=2, run_key=key, candidate_id=manifest['candidate_id'],
            visual_review_hash=visual_id, visual_review_status='SKIPPED_BY_USER' if skipped else 'APPROVED',
            files=files, dataset_hash=fingerprint(files)))
    lock = verify_lock(pending)
    pending.rename(final)
    return final, lock


def run(settings, config_path, code_id):
    import zipfile
    try:
        import resource
    except ImportError:  # Windows fixture tests
        resource = None
    output = Path(settings['output'])
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    status = dict(mode='AUTO')
    try:
        final, lock = _run(settings, Path(config_path), code_id, output)
        status.update(status='PASS', dataset=str(final), dataset_hash=lock['dataset_hash'])
        return status
    except Stop as exc:
        fail = {'SOURCE_SCHEMA', 'SOURCE_INTEGRITY', 'LEAKAGE_STOP', 'FRAME_ALIGNMENT', 'ARTIFACT_INVALID',
                'QA_FAIL', 'SPLIT_INVALID', 'VIDEO_DECODE'}
        status.update(status='FAIL' if exc.code in fail else 'BLOCKED', code=exc.code, detail=str(exc))
        return status
    except (zipfile.BadZipFile, requests.RequestException, OSError, ValueError, KeyError) as exc:
        status.update(status='FAIL', code='RUNTIME_ERROR', detail=type(exc).__name__)
        raise
    except Exception as exc:
        status.update(status='FAIL', code='UNEXPECTED_ERROR', detail=type(exc).__name__)
        raise
    finally:
        status.update(elapsed_seconds=time.perf_counter()-start,
                      peak_rss_kib=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None),
                      output_disk_free_bytes=shutil.disk_usage(output).free)
        save(output / 'latest_status.json', status)
