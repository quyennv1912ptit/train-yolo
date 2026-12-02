"""Generate a standalone helper for staging WiseNET v1 on Kaggle."""
from pathlib import Path
from pprint import pformat

import nbformat as nb
import yaml

ROOT = Path(__file__).resolve().parents[1]


def generate():
    spec = yaml.safe_load((ROOT / 'config/sources.yaml').read_text(encoding='utf-8'))['wisenet']
    cells = [nb.v4.new_markdown_cell('''# 00 — Tải ZIP gốc WiseNET v1 trên Kaggle

Đây là notebook tạo **gói dữ liệu nguồn** để gắn làm Input cho Notebook 01, không tạo dataset YOLO hay upload Kaggle Dataset tự động. Dùng Kaggle CPU, bật Internet và giữ notebook/Output riêng tư. Không cần CHIRLA, HF_TOKEN, Input khác hay tải ZIP về Windows.

Trước khi chạy, đọc [metadata chính thức](https://data.4tu.nl/v2/articles/12714416/versions/1) và điều khoản của WiseNET, bao gồm `LICENSE.txt` trong archive (CC BY-NC-SA 4.0, khác CC0 trên metadata). Chỉ xác nhận nếu bạn chấp nhận; không chia sẻ dữ liệu/Output. ZIP khoảng 10,7 GB; notebook yêu cầu thêm 1 GiB dự phòng. Tải toàn file HTTP 200, không dùng Range và không giải nén video; chạy lại sau gián đoạn sẽ tải lại từ đầu nếu chưa có ZIP hợp lệ.

Sau `PASS`, Output nằm dưới `/kaggle/working/wisenet_v1/`: `data.zip`, `LICENSE.txt`, `README.md`, `SOURCE_MANIFEST.json`. Dùng **Save Version → Save & Run All** khi sẵn sàng lưu Output riêng tư (chỉ khi được phép theo điều khoản). Sau đó trong Notebook 01, dùng Add Input để gắn Output của notebook tải hoặc Input riêng tư do chính bạn tạo từ Output hợp lệ. Kiểm tra đường dẫn thực tế trong `/kaggle/input`; nếu cần, trỏ `WISE_ARCHIVE` tới file `data.zip` và giữ `WISE_FULL_FALLBACK=False`. Nếu Kaggle không lưu được Output vì quota, không công bố để né giới hạn.'''),
             nb.v4.new_code_cell('''from pathlib import Path

TERMS_CONFIRMED = False
WORKING = Path('/kaggle/working')
if not WORKING.is_dir() or not Path('/kaggle/input').is_dir():
    raise RuntimeError('Run on Kaggle only; do not download the ZIP on Windows.')
OUTPUT = WORKING / 'wisenet_v1' '''),
             nb.v4.new_code_cell((ROOT / 'scripts/stage_wisenet.py').read_text(encoding='utf-8')),
             nb.v4.new_code_cell('SOURCE = ' + pformat(spec, sort_dicts=True) + '\n\nresult = stage_wisenet(OUTPUT, SOURCE, TERMS_CONFIRMED)')]
    for i, cell in enumerate(cells):
        cell.id = f'cw-wisenet-{i:02d}'
        if cell.cell_type == 'code':
            compile(cell.source, cell.id, 'exec')
    notebook = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nb.validate(notebook)
    nb.write(notebook, ROOT / 'notebooks/00_Download_WiseNET.ipynb')


if __name__ == '__main__':
    generate()
