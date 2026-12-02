"""Generate the standalone Kaggle notebook from the canonical source."""
import base64
import hashlib
import io
import zipfile
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def bundle():
    paths = sorted([*(ROOT / 'src').rglob('*.py'), *(ROOT / 'config').glob('*.yaml'),
                    ROOT / 'requirements-builder.txt'])
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            member = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o644 << 16
            z.writestr(member, p.read_text(encoding='utf-8').encode(), compress_type=zipfile.ZIP_DEFLATED)
    return out.getvalue()


def generate():
    payload = bundle()
    code_id = hashlib.sha256(payload).hexdigest()
    chunks = base64.b64encode(payload).decode('ascii')
    literal = '\n'.join(repr(chunks[i:i+100]) for i in range(0, len(chunks), 100))
    content = [
        ('markdown', '''# 01 — Build Dataset (AUTO, Kaggle CPU)

Chỉ dùng riêng tư, phi thương mại. Đọc điều khoản [CHIRLA](https://huggingface.co/datasets/bdager/CHIRLA) và [WiseNET](https://doi.org/10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44). CC0 trên 4TU không giải quyết mâu thuẫn với CC BY-NC-SA trong ZIP. Không công bố Output.

Gắn Output **00_Download_WiseNET** có `wisenet_v1/data.zip` và Input CHIRLA. Mặc định tự dò ZIP dưới `/kaggle/input`, kiểm MD5 và đọc trực tiếp, không tải lại. Dataset hiện tên **CHIRLA YOLOv8 Person Detection** chỉ dùng nếu bên trong có `annotations/` và `videos/` gốc đúng revision. Nếu chỉ có dữ liệu YOLO dẫn xuất, Notebook dừng với `CHIRLA_DERIVED_INPUT`; dùng bản gốc hoặc bật `CHIRLA_FROM_HF` và cấp `HF_TOKEN` có quyền. Bản gốc gắn sẵn vẫn cần Internet để đối chiếu cây metadata Hugging Face.

Sau khi tự xác nhận điều khoản, **Run All 1 lần**: notebook tự kiểm annotation, giữ nguyên split, lấy mẫu, xuất YOLO, chạy QA tự động (kiểm định ảnh/bbox, độ phủ, trùng chính xác xuyên split) và khóa thẳng dataset tại `/kaggle/working/cw_builder/datasets/<run_key>/dataset/` (`SKIP_VISUAL_REVIEW = True`). Ảnh preview và `DATASET_REPORT.md` vẫn được sinh đầy đủ để xem lại sau nếu cần. Nếu muốn bật lại bước dừng kiểm tra trực quan trước khi khóa, đặt `SKIP_VISUAL_REVIEW = False`. Có thể đặt `PREVIOUS_EVIDENCE` trỏ đến thư mục audit của lần chạy riêng tư trước để dùng lại kết quả kiểm AVI. WiseNET dùng PD-MAN base 0 và chỉ xuất frame 0, 5, 10… theo bài báo chính thức. Trùng chính xác xuyên split vẫn dừng build (`LEAKAGE_STOP`), không đổi split.'''),
        ('code', '''from pathlib import Path

TERMS_CONFIRMED = False
INPUT_CHECK_ONLY = False  # list detected mounts, without opening sources
CHIRLA_ROOT = None         # auto-discover original annotations/ + videos/
CHIRLA_FROM_HF = False     # switch on only to use the original Hugging Face source
WISE_ARCHIVE = None        # auto-discover mounted wisenet_v1/data.zip
WISE_FROM_4TU = False      # opt in to HTTP Range only if no mounted ZIP exists
WISE_FULL_FALLBACK = False # opt in to 10.7 GB download if Range fails and no ZIP is mounted
PREVIOUS_EVIDENCE = None  # optional trusted evidence/<key> from your own pinned-source run
WISE_BASELINE_METADATA = None  # optional prior candidate/metadata for actual before/after counts
SKIP_VISUAL_REVIEW = True  # True: Run All 1 lần để build & khóa dataset ngay; False: dừng chờ visual_review.json
VISUAL_REVIEW = None  # optional real visual_review.json (used when provided or when SKIP_VISUAL_REVIEW = False)
RESUME_RUN = None     # optional mounted runs/<run_key> directory
BASE = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
if not BASE.is_dir() or not INPUT.is_dir():
    raise RuntimeError('Run the notebook on Kaggle; no local source retrieval.')'''),
        ('code', f'''import base64
import hashlib
import io
import zipfile

CODE_ID = {code_id!r}
BUNDLE = (
{literal}
)
payload = base64.b64decode(BUNDLE, validate=True)
if hashlib.sha256(payload).hexdigest() != CODE_ID:
    raise RuntimeError('Embedded source integrity failure')
package_root = BASE / '.cw-package' / CODE_ID
package_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(package_root)  # trusted generator bundle, digest checked'''),
        ('code', '''from importlib import metadata
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile

requirements = package_root / 'requirements-builder.txt'
pins = dict(line.split('==', 1) for line in requirements.read_text().splitlines() if line.strip())
site_dir = package_root / ('wheels-' + sysconfig.get_platform() + '-' + sys.implementation.cache_tag)

def target_matches(target):
    installed = {d.metadata['Name'].lower(): d.version for d in metadata.distributions(path=[str(target)])}
    return all(installed.get(name.lower()) == version for name, version in pins.items())

def installer():
    if subprocess.run([sys.executable, '-m', 'pip', '--version'], capture_output=True).returncode == 0:
        return [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check']
    if uv := shutil.which('uv'):
        return [uv, 'pip', 'install', '--python', sys.executable]
    # A system pip can manage the kernel interpreter without ensurepip.
    if pip := shutil.which('pip3') or shutil.which('pip'):
        return [pip, '--python', sys.executable, 'install', '--disable-pip-version-check']
    raise RuntimeError('No pip or uv found. Use a Kaggle Python image with pip or uv available.')

if not target_matches(site_dir):
    with tempfile.TemporaryDirectory(prefix='wheels-install-', dir=package_root) as tmp:
        stage = Path(tmp) / 'site'
        subprocess.run([*installer(), '--only-binary=:all:', '--target', str(stage), '-r', str(requirements)], check=True)
        if not target_matches(stage):
            raise RuntimeError('Installed builder dependencies do not match pinned versions')
        if site_dir.exists():
            shutil.rmtree(site_dir)
        stage.rename(site_dir)

worker_setup = """import json, sys
from pathlib import Path
worker = json.loads(sys.argv[1])
site_dir = Path(worker['site'])
sys.path[:0] = [worker['src'], worker['site']]
sys.path.extend(p for p in worker['kernel_paths'] if p not in sys.path)
import cv2, numpy, requests, tqdm, yaml
for module in (cv2, numpy, requests, tqdm, yaml):
    if not Path(module.__file__).resolve().is_relative_to(site_dir.resolve()):
        raise RuntimeError(f'{module.__name__} did not import from the pinned wheel directory')
"""

def worker_call(body, *, log=None, **parameters):
    spec = dict(site=str(site_dir), src=str(package_root / 'src'),
                kernel_paths=[p for p in sys.path if isinstance(p, str) and p], **parameters)
    # Fresh process avoids CV/NumPy already imported by the notebook kernel.
    # Kaggle Secrets still has the session environment and Kaggle library paths.
    command = [sys.executable, '-I', '-u', '-c', worker_setup + body, json.dumps(spec)]
    if log is None:
        return subprocess.run(command, check=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    # Stream to disk, not to Jupyter or an in-memory capture buffer.
    with log.open('wb') as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)

worker_call("print(f'Builder ready: Python {sys.version.split()[0]}, NumPy {numpy.__version__}, OpenCV {cv2.__version__}')")'''),
        ('code', '''settings = dict(terms_confirmed=TERMS_CONFIRMED, input_check_only=INPUT_CHECK_ONLY,
                chirla_root=CHIRLA_ROOT, chirla_from_hf=CHIRLA_FROM_HF,
                wise_archive=WISE_ARCHIVE, wise_from_4tu=WISE_FROM_4TU,
                wise_full_fallback=WISE_FULL_FALLBACK, skip_visual_review=SKIP_VISUAL_REVIEW,
                visual_review=VISUAL_REVIEW,
                resume_run=RESUME_RUN, previous_evidence=PREVIOUS_EVIDENCE, wisenet_baseline=WISE_BASELINE_METADATA,
                output=BASE / 'cw_builder', scratch=BASE / '.cw-source-scratch', input_root=INPUT)
output = settings['output']
log_path = output / 'latest_builder.log'
status_path = output / 'latest_status.json'
# Prevent accidentally displaying a stale result if this worker fails before run().
status_path.unlink(missing_ok=True)
print(f'Đang chạy builder. Log: {log_path}', flush=True)
completed = worker_call("""
from chirla_wisenet.builder import run
result = run(worker['settings'], Path(worker['config']), worker['code_id'])
if result['status'] == 'FAIL':
    raise RuntimeError(f"{result['code']}: {result['detail']}")
""", log=log_path, settings=json.loads(json.dumps(settings, default=str)),
    config=str(package_root / 'config'), code_id=CODE_ID)

status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.is_file() else {}
summary = {key: str(status[key])[:500] for key in ('status', 'code', 'detail', 'dataset', 'dataset_hash') if key in status}
print(summary or {'status': 'NO_RESULT'})
print(f'Status JSON: {status_path}')
if completed.returncode:
    raise RuntimeError(f'Builder exited with code {completed.returncode}; see {log_path}')''')]
    cells = []
    for index, (kind, text) in enumerate(content):
        cell = nb.v4.new_code_cell(text) if kind == 'code' else nb.v4.new_markdown_cell(text)
        cell.id = f'cw-builder-{index:02d}'
        if kind == 'code':
            compile(text, cell.id, 'exec')
        cells.append(cell)
    notebook = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nb.validate(notebook)
    nb.write(notebook, ROOT / 'notebooks/01_Build_Dataset.ipynb')


if __name__ == '__main__':
    generate()
