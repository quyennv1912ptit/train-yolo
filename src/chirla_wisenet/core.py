import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath

import yaml


class Stop(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def digest(path, algorithm='sha256'):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def fingerprint(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def json_load(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique)


def read_json(path):
    return json_load(path.read_text(encoding='utf-8'))


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.part')
    pending.write_bytes(data)
    os.replace(pending, path)


def save(path, data):
    atomic(path, (canonical(data) + '\n').encode())


def room(path, size, reserve):
    if shutil.disk_usage(path).free < size + reserve:
        raise Stop('RESOURCE_LIMIT', 'Disk reserve would be exceeded')


def relative(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or '..' in p.parts or '\\' in name:
        raise ValueError(f'Unsafe relative path: {name}')
    candidate = root.joinpath(*p.parts)
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Out-of-root path: {name}')
    return candidate


def load_configs(config):
    return {name: yaml.safe_load((config / f'{name}.yaml').read_text(encoding='utf-8'))
            for name in ('dataset', 'sources', 'splits')}


def group_map(splits):
    result = {}
    for src, spec in splits.items():
        if set(spec) != {'train', 'val', 'test'}:
            raise Stop('SPLIT_INVALID', f'Invalid split keys: {src}')
        for split, groups in spec.items():
            if not groups:
                raise Stop('SPLIT_INVALID', f'Empty split: {src}/{split}')
            for group in groups:
                if (src, group) in result:
                    raise Stop('LEAKAGE_STOP', f'Multiple assignments for {src}/{group}')
                result[src, group] = split
    return result


def verify_files(root, files):
    for name, expected in files.items():
        path = relative(root, name)
        if not path.is_file() or digest(path) != expected:
            raise Stop('ARTIFACT_INVALID', f'Missing or modified: {name}')


def tree_hashes(root, exclude=()):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.relative_to(root).as_posix() not in exclude}


def verify_lock(root):
    lock_path = root / 'metadata/dataset_lock.json'
    if not lock_path.is_file():
        lock_path = root / 'metadata/lock.json'  # legacy v1 read compatibility
    lock = read_json(lock_path)
    files = lock['files']
    if fingerprint(files) != lock['dataset_hash']:
        raise Stop('ARTIFACT_INVALID', 'Invalid dataset hash')
    verify_files(root, files)
    names = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if names != set(files) | {lock_path.relative_to(root).as_posix()}:
        raise Stop('ARTIFACT_INVALID', 'Unexpected files in locked dataset')
    return lock


def materialize_yolo_yaml(root, target, *, allowed=('train', 'val', 'test')):
    """Write runtime YAML outside the lock; omit inaccessible protocol splits."""
    root, target = Path(root).resolve(), Path(target).resolve()
    if target.is_relative_to(root) or not allowed or not set(allowed) <= {'train', 'val', 'test'}:
        raise ValueError('Runtime YAML must be outside the dataset with known allowed splits')
    verify_lock(root)
    doc = {'path': str(root), 'names': {0: 'person'}}
    doc.update({split: f'images/{split}' for split in allowed})
    atomic(target, yaml.safe_dump(doc, sort_keys=False).encode())
    return target
