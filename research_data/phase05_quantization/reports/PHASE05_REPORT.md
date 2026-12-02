# PHASE 05 — TENSORRT QUANTIZATION SUMMARY REPORT (2 MODELS, 4 ENGINES, 10 CONFIGS)

- **Run ID:** `p05_4eng_full_20261128_004942` | **Status:** `PASS` | **Scope:** `2 models (FT-M, FT-X) x 2 precisions (FP16, INT8) = 4 engines` + `6 Phase 04 FP32 baselines` = **10 configurations**
- **GPU:** `NVIDIA L4` | **TensorRT:** `11.5.0.63` | **Dataset Hash:** `e035c889fd19849935834cdd706a3af52ce2ba50c26c3c9b23f71b03e2306704`
- **Calibration:** `800` TRAIN images (`{'chirla': 400, 'wisenet': 400}`)

| Variant | Source | Combined mAP50-95 | CHIRLA mAP50-95 | WiseNET mAP50-95 | Macro 50/50 | E2E ms | E2E FPS | VRAM Alloc (MB) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B-N::pytorch_fp32 | Phase04_L4_FP32 | 0.5659 | 0.6524 | 0.3960 | 0.5242 | 11.48 | 87.08 | 50.84 | 6.25 |
| FT-N::pytorch_fp32 | Phase04_L4_FP32 | 0.6280 | 0.6724 | 0.5111 | 0.5917 | 11.48 | 87.12 | 50.82 | 6.19 |
| B-M::pytorch_fp32 | Phase04_L4_FP32 | 0.7144 | 0.8518 | 0.3988 | 0.6253 | 13.68 | 73.11 | 275.23 | 49.72 |
| FT-M::pytorch_fp32 | Phase04_L4_FP32 | 0.7236 | 0.7825 | 0.5189 | 0.6507 | 14.23 | 70.29 | 273.63 | 49.60 |
| B-X::pytorch_fp32 | Phase04_L4_FP32 | 0.7585 | 0.9003 | 0.4032 | 0.6517 | 18.29 | 54.68 | 659.10 | 130.55 |
| FT-X::pytorch_fp32 | Phase04_L4_FP32 | 0.7373 | 0.8004 | 0.5183 | 0.6594 | 18.35 | 54.49 | 660.58 | 130.37 |
| FT-M::trt_fp16 | Phase05_L4_TRT | 0.7140 | 0.7703 | 0.5196 | 0.6449 | 5.58 | 179.32 | 10.71 | 155.37 |
| FT-M::trt_int8 | Phase05_L4_TRT | 0.7023 | 0.7573 | 0.5166 | 0.6369 | 4.75 | 210.76 | 20.32 | 51.91 |
| FT-X::trt_fp16 | Phase05_L4_TRT | 0.7306 | 0.7923 | 0.5178 | 0.6551 | 10.73 | 93.18 | 10.71 | 286.15 |
| FT-X::trt_int8 | Phase05_L4_TRT | 0.7334 | 0.7944 | 0.5210 | 0.6577 | 6.56 | 152.46 | 10.71 | 92.53 |
