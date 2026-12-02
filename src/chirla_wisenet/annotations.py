import math
from dataclasses import dataclass
from pathlib import PurePosixPath

from .core import Stop

RISK_FLAGS = ('ignore', 'ignored', 'crowd', 'iscrowd', 'isCrowd', 'difficult')


@dataclass(frozen=True)
class Frame:
    index: int
    boxes: tuple
    ignored: bool
    occluded: bool


def bbox(raw, xywh=False):
    if not isinstance(raw, list) or len(raw) != 4 or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in raw
    ):
        raise ValueError('Expected four finite bbox coordinates')
    x, y, a, b = raw
    return (x, y, x+a, y+b) if xywh else tuple(raw)


def frame(number, detections, base, wise):
    if type(number) is not int or number < base or not isinstance(detections, list):
        raise ValueError('Invalid frame index or detections list')
    boxes, ignored, occluded = [], False, False
    for detection in detections:
        if not isinstance(detection, dict):
            raise ValueError('Invalid detection object')
        if wise and (detection.get('class') != 'person' or detection.get('imageAlgorithm') != 'groundtruth'):
            raise ValueError('Non-PD-MAN or non-person detection in manual release')
        if (not wise and detection.get('class', 'person') != 'person') or any(detection.get(k) for k in RISK_FLAGS):
            ignored = True
            continue
        occluded |= bool(detection.get('occluded', detection.get('occlusion', False)))
        try:
            boxes.append(bbox(detection.get('xywh' if wise else 'BboxP'), xywh=wise))
        except ValueError:
            ignored = True
    return Frame(number - base, tuple(boxes), ignored, occluded)


def parse(doc, source, video, base):
    """Parse restricted published schemas; frame-base must be independently reviewed."""
    if source not in ('wisenet', 'chirla') or type(base) is not int or base not in (0, 1):
        raise ValueError('Invalid source or frame base')
    metadata = {}
    try:
        if not isinstance(doc, dict):
            raise ValueError('Top-level JSON must be an object')
        if source == 'wisenet':
            if doc['video'] != PurePosixPath(video).name or len(doc['resolution']) != 1:
                raise ValueError('Unexpected WiseNET video binding/resolution')
            resolution = doc['resolution'][0]
            dims = [resolution[k] for k in ('width', 'height')]
            if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 or x != int(x) for x in dims):
                raise ValueError('Invalid annotation resolution')
            rows = doc['frames']
            if not isinstance(rows, list):
                raise ValueError('Expected list of WiseNET frames')
            cameras = sorted({str(r['deviceID']) for r in rows})
            stamps = sorted({str(r['inXSDDateTime']) for r in rows if r.get('inXSDDateTime')})
            if len(cameras) != 1 and rows:
                raise ValueError('Multiple or missing device identities')
            metadata = dict(dimensions=[int(x) for x in dims], cameras=cameras, time_range=stamps[:1] + stamps[-1:])
            frames = [frame(r['frameNumber'], r['detections'], base, True) for r in rows]
        else:
            frames = [frame(int(k), v, base, False) for k, v in doc.items()]
        result = {f.index: f for f in frames}
        if len(result) != len(frames):
            raise ValueError('Repeated frame key')
        return result, metadata
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise Stop('SOURCE_SCHEMA', f'Unexpected {source} annotation for {video}: {type(exc).__name__}') from None


def normalize(boxes, width, height):
    result, clipped = set(), False
    for x, y, r, b in boxes:
        if not all(math.isfinite(v) for v in (x, y, r, b)) or r <= x or b <= y:
            raise ValueError('Invalid body bbox')
        original = (x, y, r, b)
        x, y, r, b = max(0, x), max(0, y), min(width, r), min(height, b)
        if (r-x)*(b-y) < 0.8*(original[2]-original[0])*(original[3]-original[1]) or r <= x or b <= y:
            raise ValueError('Body bbox clipped excessively or outside image')
        clipped |= (x, y, r, b) != original
        norm = ((x+r)/(2*width), (y+b)/(2*height), (r-x)/width, (b-y)/height)
        if norm in result:
            raise ValueError('Duplicate body bbox')
        result.add(norm)
    return sorted(result), clipped


def quality(row, review, source):
    if row.ignored:
        return 'ignore_or_invalid'
    if not row.boxes:
        return 'empty_unverified'  # No source has a verified true-negative contract.
    if source == 'chirla':
        return 'reviewed_semi_automatic'
    rule = review.get('direct', {})
    if row.index in rule.get('indices', ()) or ('step' in rule and row.index % rule['step'] == rule['phase']):
        return 'direct_by_reviewed_evidence'
    return 'propagation_unknown'
