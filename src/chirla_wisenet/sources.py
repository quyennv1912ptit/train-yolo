import hashlib
import io
import os
import re
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

from .core import Stop, digest, json_load, relative, room

BLOCK = 2**20
HF = 'https://huggingface.co'
CHIRLA = re.compile(r'videos/(seq_\d{3})/(camera_\d+)_(\d{4}-\d\d-\d\d-\d\d:\d\d:\d\d)\.avi')
WISE = re.compile(r'wisenet_dataset/video_sets/(set_(\d+))/(video(\d+)_(\d+))\.avi')


def secret():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN') or None
    except Exception:
        return None


def request(session, url, **kwargs):
    try:
        return session.get(url, timeout=(20, 120), stream=True, **kwargs)
    except requests.RequestException:
        raise Stop('SOURCE_TRANSPORT', f'Network failure at {urlsplit(url).hostname}') from None


def response_status(r, hf=False):
    if hf and r.status_code in (401, 403):
        raise Stop('SOURCE_ACCESS_REQUIRED', 'Open https://huggingface.co/datasets/bdager/CHIRLA, accept the terms personally and enable an authorized read HF_TOKEN in Kaggle Secrets, or attach a lawfully obtained original mirror.')
    if not r.ok:
        raise Stop('SOURCE_TRANSPORT', f'HTTP {r.status_code} from {urlsplit(r.url).hostname}')


def limited(response, cap):
    out = bytearray()
    for chunk in response.iter_content(BLOCK):
        out.extend(chunk)
        if len(out) > cap:
            raise Stop('RESOURCE_LIMIT', 'Response exceeds metadata limit')
    return bytes(out)


class RangeFile(io.RawIOBase):
    def __init__(self, session, spec):
        self.session, self.spec, self.pos = session, spec, 0
        self.read(1)
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.spec['size'])[whence] + offset
        if self.pos < 0:
            raise OSError('Negative seek')
        return self.pos

    def read(self, size=-1):
        total = self.spec['size']
        size = min(size if size >= 0 else total, total - self.pos)
        if size <= 0:
            return b''
        if size > 8 * BLOCK:
            raise Stop('RESOURCE_LIMIT', 'Unexpectedly large ZIP directory/read')
        span = f'{self.pos}-{self.pos + size - 1}'
        headers = {'Range': f'bytes={span}', 'Accept-Encoding': 'identity', 'If-Match': self.spec['etag']}
        with request(self.session, self.spec['url'], headers=headers) as r:
            if (r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {span}/{total}'
                    or r.headers.get('ETag') != self.spec['etag']
                    or r.headers.get('Content-Encoding', 'identity') != 'identity'):
                raise Stop('WISE_RANGE_UNAVAILABLE', '4TU did not honor the pinned range. Attach original data.zip with official MD5 or explicitly enable full fallback.')
            data = limited(r, size)
        if len(data) != size:
            raise Stop('SOURCE_TRANSPORT', 'Short range read')
        self.pos += size
        return data


def checked_zip(path, spec):
    if path.stat().st_size != spec['size'] or digest(path, 'md5') != spec['md5']:
        raise Stop('SOURCE_INTEGRITY', 'WiseNET ZIP failed official size/MD5 check')
    return zipfile.ZipFile(path)


def stream_to(chunks, path, size):
    total = 0
    with path.open('wb') as file:
        for chunk in chunks:
            total += len(chunk)
            if total > size:
                raise Stop('SOURCE_INTEGRITY', 'Response exceeds member size')
            file.write(chunk)
    if total != size:
        raise Stop('SOURCE_INTEGRITY', 'Truncated source file')


def discover_inputs(input_root):
    """Inspect mount structure only; do not enumerate image/video payload directories."""
    result = dict(chirla_original=[], yolo_layout=[], wisenet_archive=[])
    current = [input_root] if input_root.is_dir() else []
    prune = {'images', 'labels', 'annotations', 'videos', 'previews', 'metadata', 'benchmark'}
    for depth in range(6):
        children = []
        for root in current:
            if (root / 'annotations').is_dir() and (root / 'videos').is_dir():
                result['chirla_original'].append(root)
            if ((root / 'images').is_dir() and (root / 'labels').is_dir()
                    or any((root / name).is_file() for name in ('data.yaml', 'dataset.yaml', 'data.yml'))
                    or any((root / split / 'images').is_dir() and (root / split / 'labels').is_dir()
                           for split in ('train', 'valid', 'val', 'test'))):
                result['yolo_layout'].append(root)
            if (root / 'data.zip').is_file():
                result['wisenet_archive'].append(root / 'data.zip')
            if depth < 5:
                children.extend(p for p in sorted(root.iterdir()) if p.name not in prune
                                and not p.is_symlink() and p.is_dir())
        current = children
    return result


def resolve_inputs(layout, explicit_chirla=None, explicit_wise=None, *, allow_hf=False, allow_wise_remote=False):
    def choose(explicit, candidates, setting):
        if explicit:
            return Path(explicit)
        if len(candidates) > 1:
            raise Stop('INPUT_AMBIGUOUS', f'Multiple matches; set {setting}: {", ".join(map(str, candidates))}')
        return next(iter(candidates), None)

    wise = choose(explicit_wise, layout['wisenet_archive'], 'WISE_ARCHIVE')
    if wise is not None and not wise.is_file():
        raise Stop('INPUT_INVALID', f'WISE_ARCHIVE is not a file: {wise}')
    if wise is None and not allow_wise_remote:
        raise Stop('WISE_INPUT_REQUIRED', 'Attach Notebook 00 Output containing wisenet_v1/data.zip, or set WISE_ARCHIVE to its mounted path. No download attempted.')
    chirla = choose(explicit_chirla, layout['chirla_original'], 'CHIRLA_ROOT')
    if chirla is not None and not all((chirla / name).is_dir() for name in ('annotations', 'videos')):
        raise Stop('CHIRLA_ORIGINAL_REQUIRED', f'CHIRLA_ROOT must contain original annotations/ and videos/: {chirla}')
    if chirla is None and not allow_hf:
        if layout['yolo_layout']:
            raise Stop('CHIRLA_DERIVED_INPUT', 'Found YOLO-style Input, not an original CHIRLA mirror. Use original annotations/ + videos/, or enable CHIRLA_FROM_HF with authorized HF_TOKEN. The derived labels were not read.')
        raise Stop('CHIRLA_ORIGINAL_REQUIRED', 'Attach original CHIRLA annotations/ + videos/, or set CHIRLA_FROM_HF=True and authorize HF_TOKEN.')
    return chirla, wise


class ChirlaSource:
    def __init__(self, session, spec, mirror):
        self.session, self.mirror = session, mirror
        token = None if mirror else secret()
        self.headers = {'Authorization': f'Bearer {token}'} if token else {}
        self.base = f"{HF}/datasets/{spec['repo']}/resolve/{spec['revision']}"
        self.entries = {}
        if not mirror:
            with request(session, self.base + '/README.md', headers=self.headers) as r:
                response_status(r, hf=True)
                self.card = limited(r, BLOCK)
        else:
            self.card = b''
        pending = [f"{HF}/api/datasets/{spec['repo']}/tree/{spec['revision']}/{kind}?recursive=true"
                   for kind in ('videos', 'annotations')]
        while pending:
            url = pending.pop()
            with request(session, url, headers=self.headers) as r:
                response_status(r, hf=True)
                for entry in json_load(limited(r, 4 * BLOCK)):
                    if entry['type'] == 'file':
                        self.entries[entry['path']] = entry
                nxt = r.links.get('next', {}).get('url')
                if nxt:
                    if urlsplit(nxt).netloc != 'huggingface.co' or urlsplit(nxt).scheme != 'https':
                        raise Stop('SOURCE_INTEGRITY', 'Invalid Hub pagination origin')
                    pending.append(nxt)
        if not mirror:
            first = next((v['annotation'] for v in self.inventory() if not v.get('annotation_missing')), None)
            if first is None:
                raise Stop('SOURCE_SCHEMA', 'No official CHIRLA AVIs found')
            with request(session, self.base + '/' + quote(first), headers=self.headers) as r:
                response_status(r, hf=True)

    def inventory(self):
        for path, entry in sorted(self.entries.items()):
            match = CHIRLA.fullmatch(path)
            if not match:
                if path.lower().endswith('.avi'):
                    raise Stop('SOURCE_SCHEMA', f'Unhandled CHIRLA AVI: {path}')
                continue
            group, camera, stamp = match.groups()
            ann = 'annotations/' + path[len('videos/'):].removesuffix('.avi') + '.json'
            video = dict(source='chirla', group=group, camera=camera, timestamp=stamp,
                         video=path, annotation=ann, size=entry['size'])
            if ann not in self.entries:
                video['annotation_missing'] = True
            yield video

    def _verify(self, path, name):
        entry = self.entries[name]
        if path.stat().st_size != entry['size']:
            raise Stop('SOURCE_INTEGRITY', f'Wrong CHIRLA member size: {name}')
        if lfs := entry.get('lfs'):
            sha = digest(path)
            if sha == lfs['oid']:
                return
            # The public gated tree masks LFS SHA256. Validate a lawful mounted
            # mirror via the official Git object ID of its canonical LFS pointer.
            pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {entry['size']}\n".encode()
            header = f'blob {len(pointer)}\0'.encode()
            if (set(lfs['oid']) == {'*'} and len(pointer) == lfs['pointerSize']
                    and hashlib.sha1(header + pointer).hexdigest() == entry['oid']):
                return
        else:
            h = hashlib.sha1(f"blob {entry['size']}\0".encode())
            with path.open('rb') as f:
                for block in iter(lambda: f.read(BLOCK), b''):
                    h.update(block)
            if h.hexdigest() == entry['oid']:
                return
        raise Stop('SOURCE_INTEGRITY', f'CHIRLA member hash mismatch: {name}')

    @contextmanager
    def stage(self, name, scratch, cap, reserve):
        size = self.entries[name]['size']
        if size > cap:
            raise Stop('RESOURCE_LIMIT', f'Source member too large: {name}')
        if self.mirror:
            path = relative(self.mirror, name)
            if not path.is_file():
                raise Stop('SOURCE_ACCESS_REQUIRED', f'Original CHIRLA mirror lacks {name}')
            self._verify(path, name)
            yield path
            return
        room(scratch, size, reserve)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            path = Path(temp) / ('member' + Path(name).suffix)
            with request(self.session, self.base + '/' + quote(name), headers=self.headers) as r:
                response_status(r, hf=True)
                stream_to(r.iter_content(BLOCK), path, size)
            self._verify(path, name)
            yield path


class WiseSource:
    root = 'wisenet_dataset/'

    def __init__(self, session, spec, archive, scratch, reserve, fallback=False):
        self.mode = 'official_full_md5'
        if archive:
            self.zip = checked_zip(archive, spec)
        else:
            try:
                self.zip = zipfile.ZipFile(RangeFile(session, spec))
                self.mode = 'pinned_etag_range_member_crc32'
            except Stop as exc:
                if exc.code != 'WISE_RANGE_UNAVAILABLE' or not fallback:
                    raise
                self.zip = self._fallback(session, spec, scratch, reserve)
        names = self.zip.namelist()
        if len(names) != len(set(names)) or self.root + 'LICENSE.txt' not in names:
            self.zip.close()
            raise Stop('SOURCE_SCHEMA', 'Unexpected WiseNET archive layout')

    def _fallback(self, session, spec, scratch, reserve):
        path = scratch / 'wise-original.zip'
        if not path.exists():
            room(scratch, spec['size'], reserve)
            pending = path.with_suffix('.part')
            try:
                with request(session, spec['url'], headers={'Accept-Encoding': 'identity'}) as r:
                    response_status(r)
                    stream_to(r.iter_content(BLOCK), pending, spec['size'])
                checked_zip(pending, spec).close()
                os.replace(pending, path)
            finally:
                pending.unlink(missing_ok=True)
        return checked_zip(path, spec)

    def inventory(self):
        for info in sorted(self.zip.infolist(), key=lambda x: x.filename):
            match = WISE.fullmatch(info.filename)
            if not match:
                if info.filename.lower().endswith('.avi'):
                    raise Stop('SOURCE_SCHEMA', f'Unhandled WiseNET AVI: {info.filename}')
                continue
            group, g, stem, g2, _ = match.groups()
            ann = self.root + f'manual_annotations/people_detection/{group}/{stem}.json'
            if g != g2:
                raise Stop('SOURCE_SCHEMA', f'Inconsistent WiseNET recording group: {info.filename}')
            video = dict(source='wisenet', group=group, video=info.filename,
                         annotation=ann, size=info.file_size)
            if ann not in self.zip.NameToInfo:
                video['annotation_missing'] = True
            yield video

    def small(self, name, cap):
        info = self.zip.getinfo(name)
        if info.file_size > cap:
            raise Stop('RESOURCE_LIMIT', f'WiseNET metadata too large: {name}')
        return self.zip.read(info)

    @contextmanager
    def stage(self, name, scratch, cap, reserve):
        info = self.zip.getinfo(name)
        if info.file_size > cap:
            raise Stop('RESOURCE_LIMIT', f'WiseNET member too large: {name}')
        room(scratch, info.file_size, reserve)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            path = Path(temp) / ('member' + Path(name).suffix)
            with self.zip.open(info) as z:
                stream_to(iter(lambda: z.read(4 * BLOCK), b''), path, info.file_size)
            yield path
