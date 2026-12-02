"""Stage the official WiseNET v1 ZIP without HTTP Range or extraction."""
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

CHUNK = 8 * 1024**2
RESERVE = 1024**3
LICENSE = 'wisenet_dataset/LICENSE.txt'
README = 'wisenet_dataset/README.md'


def write_atomic(path, content):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(content)
    tmp.replace(path)


def inspect_zip(path, source):
    if path.stat().st_size != source['size']:
        raise ValueError('Size does not match the official 4TU archive')
    with path.open('rb') as stream:
        md5 = hashlib.md5(usedforsecurity=False)
        sha256 = hashlib.sha256()
        for data in iter(lambda: stream.read(CHUNK), b''):
            md5.update(data)
            sha256.update(data)
    if md5.hexdigest() != source['md5']:
        raise ValueError('MD5 does not match the official 4TU archive')
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        avi = sum(n.startswith('wisenet_dataset/video_sets/') and n.endswith('.avi') for n in names)
        if len(names) != len(set(names)) or avi != 62:
            raise ValueError(f'Unexpected WiseNET archive structure: {avi} AVI files')
        notices = {}
        for name in (LICENSE, README):
            if name not in names or z.getinfo(name).file_size > CHUNK:
                raise ValueError(f'Missing or unexpectedly large source notice: {name}')
            notices[Path(name).name] = z.read(name)
    return dict(bytes=source['size'], md5=md5.hexdigest(), sha256=sha256.hexdigest(), avi_entries=avi), notices


def download_zip(partial, source):
    if shutil.disk_usage(partial.parent).free < source['size'] + RESERVE:
        raise RuntimeError('Not enough Kaggle working disk for the complete ZIP plus 1 GiB reserve')
    request = Request(source['url'], headers={'Accept-Encoding': 'identity'})
    with urlopen(request, timeout=90) as response:
        if response.status != 200 or response.headers.get('Content-Range'):
            raise ValueError(f'Expected complete HTTP 200, got {response.status}')
        if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
            raise ValueError('Unexpected Content-Encoding for ZIP')
        if (length := response.headers.get('Content-Length')) and int(length) != source['size']:
            raise ValueError(f'Unexpected Content-Length: {length}')
        total, start, last = 0, time.monotonic(), 0
        with partial.open('wb') as output:
            for chunk in iter(lambda: response.read(CHUNK), b''):
                total += len(chunk)
                if total > source['size']:
                    raise ValueError('Response is larger than the official ZIP')
                output.write(chunk)
                if total-last >= 256 * 1024**2 or total == source['size']:
                    speed = total / max(time.monotonic()-start, .001) / 1e6
                    print(f'{total/1e9:.2f} / {source["size"]/1e9:.2f} GB ({total/source["size"]:.1%}, {speed:.1f} MB/s)', flush=True)
                    last = total
        if total != source['size']:
            raise ValueError(f'Truncated response: received {total} bytes')


def stage_wisenet(output, source, terms_confirmed):
    if terms_confirmed is not True:
        print('BLOCKED / TERMS_REVIEW_REQUIRED: read the WiseNET terms and confirm them in the config cell.')
        return None
    output.mkdir(parents=True, exist_ok=True)
    final = output / 'data.zip'
    partial = output / 'data.zip.part'
    manifest = output / 'SOURCE_MANIFEST.json'
    manifest.unlink(missing_ok=True)
    # An interrupted GET cannot be reused without Range. Only restart this temp file.
    partial.unlink(missing_ok=True)
    if final.is_file():
        print('Checking existing ZIP; no download if valid.', flush=True)
        record, notices = inspect_zip(final, source)
    else:
        try:
            download_zip(partial, source)
            print('Verifying size, MD5 and ZIP structure before keeping the archive...', flush=True)
            record, notices = inspect_zip(partial, source)
            partial.replace(final)
        finally:
            partial.unlink(missing_ok=True)
    for name, content in notices.items():
        write_atomic(output / name, content)
    record |= dict(status='PASS', archive='data.zip', version=1, metadata=source['metadata'],
                   download_url=source['url'], license_note=source['license'], citation=source['citation'])
    write_atomic(manifest, (json.dumps(record, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    print(f'PASS: {final} (official MD5 verified).')
    return record
