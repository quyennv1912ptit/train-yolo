import hashlib
import json
import runpy
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/stage_wisenet.py'
stage_wisenet = runpy.run_path(str(SCRIPT))['stage_wisenet']


def test_notebook_has_current_source():
    book = nbformat.read(ROOT / 'notebooks/00_Download_WiseNET.ipynb', as_version=4)
    nbformat.validate(book)
    assert book.cells[2].source == SCRIPT.read_text(encoding='utf-8')
    for cell in book.cells[1:]:
        compile(cell.source, cell.id, 'exec')
        assert not cell.outputs


def test_stage_download_and_reuse(tmp_path):
    fixture = tmp_path / 'fixture.zip'
    with zipfile.ZipFile(fixture, 'w') as archive:
        archive.writestr('wisenet_dataset/LICENSE.txt', 'fixture notice')
        archive.writestr('wisenet_dataset/README.md', 'fixture readme')
        for i in range(62):
            archive.writestr(f'wisenet_dataset/video_sets/set_1/{i}.avi', b'not a real video')
    body = fixture.read_bytes()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.headers.get('Range'))
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            spec = dict(size=len(body), md5=hashlib.md5(body).hexdigest(),
                        url=f'http://127.0.0.1:{server.server_port}/zip', metadata='fixture', license='fixture', citation='fixture')
            out = tmp_path / 'out'
            assert stage_wisenet(out, spec, False) is None and not out.exists()
            with pytest.raises(ValueError, match='MD5'):
                stage_wisenet(out, spec | {'md5': 'bad'}, True)
            assert not list(out.iterdir())
            record = stage_wisenet(out, spec, True)
            assert requests == [None, None]
            assert stage_wisenet(out, spec, True) == record
            assert requests == [None, None]
            assert json.loads((out / 'SOURCE_MANIFEST.json').read_text()) == record
            assert record['sha256'] == hashlib.sha256(body).hexdigest()
            assert sorted(p.name for p in out.iterdir()) == ['LICENSE.txt', 'README.md', 'SOURCE_MANIFEST.json', 'data.zip']
        finally:
            server.shutdown()
            thread.join()
