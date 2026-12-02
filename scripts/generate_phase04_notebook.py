"""Generate Notebook 04 (04_Final_Evaluation.ipynb) for Phase 04 result analysis and reporting."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]


def generate():
    content = [
        ('markdown', '''# 04 — Phase 04 Final Evaluation: So sánh 6 mô hình YOLOv8 (B-N/M/X vs FT-N/M/X)

Notebook này tổng hợp, kiểm chứng và hiển thị kết quả đánh giá cuối cùng của **6 mô hình** (`B-N`, `FT-N`, `B-M`, `FT-M`, `B-X`, `FT-X`) được chạy trên **cùng GPU NVIDIA L4 của Modal Cloud**, cùng **Dataset CHIRLA + WiseNET V2** (`dataset_hash = e035c889...`) và cùng giao thức **FP32, imgsz=640, classes=[0], single_cls=False, VAL_CONF=0.001, VAL_IOU=0.7**.

- Không train lại, không thay đổi checkpoint, không quantization (Phase 05).
- Để chạy lại đánh giá trên Modal Cloud từ terminal:
  ```bash
  modal run scripts/modal_phase04.py --step all
  modal volume get --force chirla-wisenet-v2-runs /phase04_final_evaluation research_data/phase04_final
  ```'''),

        ('code', '''import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

RESULTS_DIR = Path("../research_data/phase04_final")
if not RESULTS_DIR.is_dir():
    RESULTS_DIR = Path("research_data/phase04_final")
if not RESULTS_DIR.is_dir():
    raise FileNotFoundError(
        "Chưa tìm thấy thư mục research_data/phase04_final/. "
        "Hãy chạy: modal run scripts/modal_phase04.py --step all && "
        "modal volume get --force chirla-wisenet-v2-runs /phase04_final_evaluation research_data/phase04_final"
    )

manifest = json.loads((RESULTS_DIR / "run_manifest.json").read_text(encoding="utf-8"))
env_info = json.loads((RESULTS_DIR / "environment.json").read_text(encoding="utf-8"))
print("Phase 04 Status:", manifest["status"])
print("Dataset hash   :", manifest["dataset_hash"])
print("GPU / Runtime  :", env_info.get("gpu_name"), "| Ultralytics:", env_info.get("ultralytics"))'''),

        ('code', '''df_six = pd.read_csv(RESULTS_DIR / "six_model_comparison.csv")
df_deltas = pd.read_csv(RESULTS_DIR / "before_after_comparison.csv")
df_pareto = pd.read_csv(RESULTS_DIR / "pareto_analysis.csv")
df_speed = pd.read_csv(RESULTS_DIR / "speed_benchmark.csv")

print("=== BẢNG CHÍNH 6 MÔ HÌNH (NVIDIA L4, FP32, imgsz=640) ===")
display(df_six[[
    "model_id", "type", "combined_map50", "combined_map50_95",
    "chirla_map50_95", "wisenet_map50_95", "macro_50_50_map50_95",
    "combined_precision", "combined_recall", "e2e_mean_ms", "e2e_fps", "peak_vram_allocated_mb"
]])

print("\\n=== BẢNG SO SÁNH TRƯỚC / SAU FINE-TUNING ===")
display(df_deltas[[
    "family", "combined_map50_95_delta_abs", "chirla_map50_95_delta_abs",
    "wisenet_map50_95_delta_abs", "wisenet_map50_95_delta_rel_pct", "macro_50_50_map50_95_delta_abs"
]])

print("\\n=== PHÂN TÍCH PARETO FRONTIER ===")
display(df_pareto)'''),

        ('code', '''fig_dir = RESULTS_DIR / "figures"
for p in sorted(fig_dir.glob("*.png")):
    print("Biểu đồ:", p.name)
    display(Image(filename=str(p), width=760))'''),

        ('code', '''pred_dir = RESULTS_DIR / "predictions"
for p in sorted(pred_dir.glob("*.png")):
    print("Đối chiếu 7 khung [GT | B-N | FT-N | B-M | FT-M | B-X | FT-X]:", p.name)
    display(Image(filename=str(p), width=920))'''),
    ]

    cells = []
    for idx, (kind, text) in enumerate(content):
        cell = nb.v4.new_code_cell(text) if kind == 'code' else nb.v4.new_markdown_cell(text)
        cell.id = f'cw-p04-{idx:02d}'
        if kind == 'code':
            compile(text, cell.id, 'exec')
        cells.append(cell)
    book = nb.v4.new_notebook(
        cells=cells,
        metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    )
    nb.validate(book)
    nb.write(book, ROOT / 'notebooks/04_Final_Evaluation.ipynb')


if __name__ == '__main__':
    generate()
