import hashlib
import math
import time
from contextlib import contextmanager

import cv2
import numpy as np

from .core import Stop


@contextmanager
def capture(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise Stop('VIDEO_DECODE', 'OpenCV FFmpeg could not open a source AVI')
        yield cap
    finally:
        cap.release()


def video_info(cap, max_pixels):
    vals = [cap.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS)]
    if not all(math.isfinite(x) and x > 0 for x in vals):
        raise Stop('VIDEO_DECODE', 'Missing dimensions, frame count or FPS')
    width, height, count = map(int, vals[:3])
    if width*height > max_pixels:
        raise Stop('RESOURCE_LIMIT', 'Frame dimensions exceed pixel limit')
    code = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little')
    return dict(width=width, height=height, source_frames=count, fps=vals[3],
                fourcc=code.decode('ascii', errors='replace').strip('\x00'), duration_seconds=count/vals[3])


def sequential(cap, indices):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
        raise Stop('VIDEO_DECODE', 'Could not reset capture')
    pos = 0
    for i in indices:
        while pos <= i:
            if not cap.grab():
                raise Stop('VIDEO_DECODE', f'Decode ended before index {i}')
            pos += 1
        ok, image = cap.retrieve()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i+1:
            raise Stop('VIDEO_DECODE', f'Unexpected decoded index {i}')
        yield i, image


def pixel_hash(img):
    h = hashlib.sha256(str(img.shape).encode())
    h.update(memoryview(np.ascontiguousarray(img)))
    return h.hexdigest()


def phash(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coeff = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
    bits = coeff > np.median(coeff[1:])
    bits[0] = False
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


def inspect_seek(cap, indices):
    """Small diagnostic; use sequential grab as the authoritative decode path."""
    if not indices:
        return {}
    # Diagnostic on the first 240 frames so the benchmark cannot scan a whole video twice.
    sample = sorted({0, min(31, indices[-1]), min(239, indices[-1])})
    start = time.perf_counter()
    expected = {i: pixel_hash(img) for i, img in sequential(cap, sample)}
    seq = time.perf_counter()-start
    start = time.perf_counter()
    equal = True
    for i in sample:
        ok, img = cap.read() if cap.set(cv2.CAP_PROP_POS_FRAMES, i) else (False, None)
        equal &= ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == i+1 and pixel_hash(img) == expected[i]
    return dict(sample=sample, sequential_seconds=seq, seek_seconds=time.perf_counter()-start,
                seek_matches_sequential=equal, production='sequential_grab')


def encode(img, quality):
    ok, data = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise Stop('VIDEO_DECODE', 'JPEG encoder failed')
    return data.tobytes()
