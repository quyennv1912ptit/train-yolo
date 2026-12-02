import math
import os
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np

import yaml

from .core import Stop, atomic, relative, verify_files
from .sampling import NearIndex, rank
from .video import encode


def assemble(root, inventory, results, cfg):
    exact, videos, samples = {}, {}, []
    probe_pixels = {}
    near, pairs, pair_count = NearIndex(cfg['near_hash_distance']), [], 0
    rejections = Counter()
    for v in inventory:
        src, split = v['source'], v['split']
        for k in ('images', 'labels'):
            (root / k / split).mkdir(parents=True, exist_ok=True)
        if v['video'] not in results:
            rejections['video_not_materialized'] += 1
            continue
        data = results[v['video']]
        shard = data['shard']
        prior_video = videos.setdefault(data['video_sha256'], v)
        if prior_video['split'] != split:
            raise Stop('LEAKAGE_STOP', f"Identical AVI across splits: {prior_video['video']} and {v['video']}")
        for pixels in data.get('sampled_pixel_hashes', ()):
            previous = probe_pixels.setdefault(pixels, v)
            if previous['split'] != split:
                raise Stop('LEAKAGE_STOP', f"Exact decoded sample across splits: {previous['video']} and {v['video']}; SHA-256 {pixels}")
        rejections.update(data['rejections'])
        for row in data['rows']:
            keys = [(k, row[k]) for k in ('jpeg_sha256', 'pixels_sha256')]
            old = [exact[key] for key in keys if key in exact]
            other = next((x for x in old if x['split'] != split), None)
            if other:
                raise Stop('LEAKAGE_STOP', f"Exact duplicate across splits: {other['video']} at {other['frame_index']} and {v['video']} at {row['frame_index']}")
            record = (v | row) | {'image': f"images/{split}/{row['image']}", 'label': f"labels/{split}/{row['label']}",
                                 'label_sha256': data['files'][row['label']]}
            for key in keys:
                exact.setdefault(key, record)
            if old:
                rejections['same_split_exact_duplicate'] += 1
                continue
            for prior, distance in near.add(int(row['phash'], 16), record):
                pair_count += 1
                if len(pairs) < 10000:
                    pairs.append([prior['image'], record['image'], distance])
            for key in ('image', 'label'):
                origin, dest = shard / row[key], root / record[key]
                try:
                    os.link(origin, dest)
                except OSError:
                    shutil.copyfile(origin, dest)
            samples.append(record)
    return samples, dict(count=pair_count, pairs=pairs, truncated=pair_count > len(pairs)), dict(rejections)


def audit(root, samples):
    files = {}
    stats = defaultdict(Counter)
    for row in samples:
        p, q = relative(root, row['image']), relative(root, row['label'])
        files[row['image']], files[row['label']] = row['jpeg_sha256'], row['label_sha256']
        img = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (row['height'], row['width']):
            raise Stop('QA_FAIL', f"Invalid image dimensions: {row['image']}")
        labels = q.read_text().splitlines()
        if len(labels) != row['bbox_count'] or not labels or len(labels) != len(set(labels)):
            raise Stop('QA_FAIL', f"Unexpected/duplicate labels: {row['label']}")
        keys = [f"{row['source']}/{row['split']}", f"{row['source']}/{row['split']}/{row['camera']}"]
        for k in keys:
            stats[k].update(images=1, positive=1, boxes=len(labels), negative=0)
        for line in labels:
            c, *raw = line.split()
            x, y, w, h = map(float, raw)
            if c != '0' or not all(math.isfinite(v) for v in (x,y,w,h)) or not (
                    w > 0 and h > 0 and x-w/2 >= -1e-9 and y-h/2 >= -1e-9
                    and x+w/2 <= 1+1e-9 and y+h/2 <= 1+1e-9):
                raise Stop('QA_FAIL', f"Invalid YOLO row: {row['label']}")
            for k in keys:
                stats[k]['small' if w*h < .01 else 'medium' if w*h < .10 else 'large'] += 1
    verify_files(root, files)
    actual = {p.relative_to(root).as_posix() for k in ('images', 'labels') for p in (root / k).rglob('*') if p.is_file()}
    if actual != set(files):
        raise Stop('QA_FAIL', 'Unexpected image/label files')
    return {k: dict(v, boxes_per_image=v['boxes']/v['images']) for k, v in stats.items()}


def audit_yolo_yaml(root):
    config = yaml.safe_load((root / 'data.yaml').read_text(encoding='utf-8'))
    expected = {s: f'images/{s}' for s in ('train', 'val', 'test')} | {'names': {0: 'person'}}
    if config != expected or any(not (root / expected[s]).is_dir() for s in ('train', 'val', 'test')):
        raise Stop('QA_FAIL', 'data.yaml does not match the YOLO export layout')


def draw(image, labels):
    h, w = image.shape[:2]
    result = image.copy()
    for line in labels.splitlines():
        x, y, bw, bh = map(float, line.split()[1:])
        cv2.rectangle(result, (round((x-bw/2)*w), round((y-bh/2)*h)),
                      (round((x+bw/2)*w), round((y+bh/2)*h)), (0,255,0), 2)
    return result


def make_group_previews(root, samples, seed, restored=()):
    """One sheet per recording group, spanning camera and temporal/box-count strata."""
    groups = defaultdict(list)
    for r in samples:
        groups[f"{r['source']}/{r['split']}/{r['group']}"].append(r)
    sheets = {}
    for key, rows in sorted(groups.items()):
        strata = defaultdict(list)
        last = {camera: max(r['frame_index'] for r in rows if r['camera'] == camera) + 1
                for camera in {r['camera'] for r in rows}}
        for r in rows:
            strata[r['camera'], min(1, r['frame_index']*2//last[r['camera']]), min(2, r['bbox_count'])].append(r)
        chosen, seen_cameras = [], set()
        ordered = sorted(strata, key=lambda k: rank(seed, (key,k)))
        for stratum in ordered:
            if stratum[0] not in seen_cameras:
                seen_cameras.add(stratum[0])
                chosen.append(stratum)
        chosen += [s for s in ordered if s not in chosen]
        limit = max(8, len(seen_cameras))
        picked = [min(strata[s], key=lambda r: rank(seed, r['image'])) for s in chosen[:limit]]
        included = {r['image'] for r in picked}
        extras = sorted((r for r in rows if r['image'] not in included), key=lambda r: rank(seed, r['image']))
        picked.extend(extras[:limit-len(picked)])
        # Each restored AVI must appear in the one final visual review, not just its camera.
        included.update(r['image'] for r in picked)
        for name in sorted({r.get('video') for r in rows} & set(restored)):
            by_video = sorted((r for r in rows if r['video'] == name), key=lambda r: r['frame_index'])
            # Temporal endpoints give two distinct checks where data permits.
            for r in (by_video[0], by_video[-1]):
                if r['image'] not in included:
                    picked.append(r)
                    included.add(r['image'])
        name = f"previews/groups/{key.replace('/', '_')}.jpg"
        _write_sheet(root, picked, root / name)
        sheets[key] = dict(sheet=name, images=[r['image'] for r in picked])
    return sheets


def make_previews(root, samples, seed):
    groups = defaultdict(list)
    for row in samples:
        for key in (row['source'], row['split'], f"{row['source']}_{row['split']}"):
            groups[key].append(row)
        for flag, test in [('small', row['min_area'] < .01), ('crowded', row['bbox_count'] >= 3),
                           ('occlusion_flag', row['occluded_flag']), ('clipped', row['clipped']),
                           ('propagation_unknown', row['quality'] == 'propagation_unknown')]:
            if test:
                groups[flag].append(row)
    for key, rows in sorted(groups.items()):
        name = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in key)
        _write_sheet(root, sorted(rows, key=lambda r: rank(seed, r['image']))[:8],
                     root / 'previews' / f'{rank(seed,key)[:8]}_{name}.jpg')


def _write_sheet(root, rows, path):
    tiles = []
    for row in rows:
        img = cv2.imdecode(np.frombuffer((root / row['image']).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        overlay = draw(img, (root / row['label']).read_text())
        pair = []
        for panel in (img, overlay):
            scale = min(320/panel.shape[1], 190/panel.shape[0])
            w, h = max(1, round(panel.shape[1]*scale)), max(1, round(panel.shape[0]*scale))
            tile = np.zeros((210, 320, 3), np.uint8)
            tile[:h, :w] = cv2.resize(panel, (w,h), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, row['image'].split('/')[-1], (2,207), cv2.FONT_HERSHEY_SIMPLEX, .36, (255,255,255), 1)
            pair.append(tile)
        tiles.append(np.hstack(pair))
    atomic(path, encode(np.vstack(tiles), 90))


def report(stats, rejected, videos, near, sources, visual='PENDING'):
    lines = ['# CHIRLA_WiseNET_Person_Detection — Dataset Technical Report', '',
             'Private noncommercial research. Only person detection; no identity targets.', '',
             '## Sources (published claims, not measured here)']
    for key, spec in sources.items():
        lines.append(f"- **{key}**: {spec['citation']}; {spec['license']}; {spec['project']}")
    lines += ['- Authors describe CHIRLA: 10 sequences/70 AVIs/7 cameras; WiseNET: 11 sets/62 AVIs/6 cameras.',
              '', '## Verified output counts', '',
              '| Source/split | Images | Boxes | Positive | Negative | Boxes/image | Small | Medium | Large |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in sorted(stats.items()):
        lines.append(f"| {k} | {v['images']} | {v['boxes']} | {v['positive']} | {v['negative']} | {v['boxes_per_image']:.2f} | {v.get('small',0)} | {v.get('medium',0)} | {v.get('large',0)} |")
    lines += ['', 'Size buckets use normalized area (<1%, 1–<10%, >=10%); not COCO AP sizes.', '',
              '## QA', '', f'- Automatic structural/image/label checks: PASS.',
              f'- Human overlay and serious-signal review: {visual}.',
              f"- Cross-split exact images and AVI hashes: no matches among examined samples/AVIs; near pairs flagged: {near['count']}.",
              '- Not a guarantee of fully independent scenes, identities, or exhaustive ground truth.',
              '- No empty-label frame is treated as background. WiseNET labels are selected by published PD-MAN cadence, not inferred from repeated boxes; sample QA does not independently verify every label.',
              '- Positive-only sampling and CHIRLA’s YOLOv8x-assisted labeling may bias later evaluation.',
              f'- AVIs screened: {len(videos)}. Decode/staging time on recorded shards: {sum(x.get("seconds", 0) for x in videos):.1f}s.',
              '- See `metadata/coverage.json` for retained recording groups and camera coverage; the thresholds are minimum QA gates, not statistical power claims.',
              '- See `metadata/source_audit.json`, `metadata/source_build_plan.json` and `metadata/availability.json` for warnings, exclusions and retained counts.',
              '- See `metadata/videos.json` for dimensions, FPS, FourCC, frame counts, durations and actual sampling per AVI.',
              '- See `previews/` for paired originals and overlays. Occlusion sheet requires explicit source flags.',
              '', '## Rejections', '']
    lines += [f'- {k}: {v}' for k,v in sorted(rejected.items())]
    lines += ['', '## Video and QA summary', '', '| Check | Status | Detail |', '|---|---|---|',
              '| Export checks | PASS | Decodable images, labels and hashes |',
              f"| Videos | EXCLUDED | {sum(not v.get('retained') for v in videos)} excluded, {sum(bool(v.get('retained')) for v in videos)} used |",
              f"| Cross-split candidate similarity | WARNING | {near['count']} pHash pairs; not leakage proof |",
              f'| Representative bbox and coverage | {"NEEDS_VISUAL_REVIEW" if visual == "PENDING" else visual} | One sampled group review |',
              '', '### Excluded videos']
    for v in videos:
        if v.get('excluded_reason'):
            lines.append(f"- `{v['video']}` ({v['source']}/{v['group']}/{v['split']}): {v['excluded_reason']}")
    lines += ['', '### Overall split totals']
    for split in ('train', 'val', 'test'):
        rows = [stats[k] for k in stats if k.split('/')[1:] == [split]]
        lines.append(f"- {split}: {sum(r['images'] for r in rows)} images, {sum(r['boxes'] for r in rows)} boxes")
    return '\n'.join(lines) + '\n'