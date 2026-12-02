import hashlib
from collections import defaultdict


def rank(seed, value):
    return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest()


def allocate(items, quotas, seed):
    by_split = defaultdict(lambda: defaultdict(list))
    for video in items:
        by_split[video['source'], video['split']][video['group']].append(video)
    result = {}
    for (src, split), groups in by_split.items():
        budget = quotas[src][split]
        for gi, group in enumerate(sorted(groups, key=lambda v: rank(seed, v))):
            cameras = defaultdict(list)
            for video in groups[group]:
                cameras[video.get('camera', 'unknown')].append(video)
            target = budget // len(groups) + (gi < budget % len(groups))
            for ci, camera in enumerate(sorted(cameras, key=lambda c: rank(seed, c))):
                videos = sorted(cameras[camera], key=lambda v: rank(seed, v['video']))
                camera_target = target // len(cameras) + (ci < target % len(cameras))
                for vi, video in enumerate(videos):
                    result[video['video']] = camera_target // len(videos) + (vi < camera_target % len(videos))
    return result


def choose(rows, quota, spacing, seed, train):
    if not quota or not rows:
        return []
    ordered = sorted(rows)
    start, end = ordered[0], ordered[-1] + 1
    bins = defaultdict(list)
    for idx in ordered:
        bins[(idx-start)*quota//(end-start)].append(idx)
    counts = defaultdict(int)
    result = []
    for b, indexes in sorted(bins.items()):
        center = start + (b+0.5)*(end-start)/quota
        candidates = [i for i in indexes if not result or i-result[-1] >= spacing]
        if candidates:
            selected = min(candidates, key=lambda i: (counts[rows[i]] if train else 0, abs(i-center), rank(seed, i)))
            counts[rows[selected]] += 1
            result.append(selected)
    return result


class NearIndex:
    """A distance <= d implies one unchanged block among d+1 disjoint blocks."""
    def __init__(self, distance):
        if not 0 <= distance <= 8:
            raise ValueError('Unsupported near hash distance')
        self.distance = distance
        self.blocks = defaultdict(list)

    def keys(self, value):
        n = self.distance+1
        for i in range(n):
            lo, hi = i*64//n, (i+1)*64//n
            yield i, (value >> lo) & ((1 << (hi-lo))-1)

    def add(self, value, row):
        candidates = {}
        for key in self.keys(value):
            for prior_value, prior in self.blocks[key]:
                if prior['split'] != row['split']:
                    candidates[prior['image']] = prior_value, prior
            self.blocks[key].append((value, row))
        return ((prior, (value ^ prior_value).bit_count()) for prior_value, prior in candidates.values()
                if (value ^ prior_value).bit_count() <= self.distance)
