# Phase 01 handoff

| Check | Status | Evidence |
|---|---|---|
| Windows Python 3.12 dependency compatibility | PASS | `uv pip check`: 25 packages checked |
| Local tests | PASS | 43 tests, including WiseNET PD-MAN 0-based cadence, BASE_AMBIGUOUS restoration, before/after comparison, temporary AVI decode → YOLO → QA, leakage stop, source gating, Range + MD5 fixtures, checkpoint restore, lock finalization, and YAML portability |
| Notebook validity and stable regeneration | PASS | `nbformat.validate`, all code cells compile, source payload matches source tree, two generations give equal SHA-256 |
| Bootstrap without venv/ensurepip | PASS locally | Windows Python 3.13.18: installed and reused the pinned target, imported OpenCV/NumPy in a worker, and reached `TERMS_REVIEW_REQUIRED`. Kaggle runtime/Secrets not verified. |
| CHIRLA source tree | PASS | Public pinned paths: 70 matched pairs across 10 sequences; raw annotation access without authorization returns `SOURCE_ACCESS_REQUIRED` |
| CHIRLA original label access | BLOCKED | Requires authorized Kaggle Secret or legally obtained original mirror |
| WiseNET public metadata, ZIP inventory, schema | PASS | Range/ETag/CRC for inspected metadata; 62 AVI entries; all paired PD-MAN JSON parsed in metadata-only inspections after raising cap for the largest member |
| WiseNET full ZIP MD5 against official bytes | NOT_VERIFIED | Tested the code with fixtures; did not fetch the complete archive |
| WiseNET chronology and direct-frame evidence | BLOCKED | Released cross-split timestamps overlap; exact source-clock semantics and direct-vs-propagated frames still require corroboration |
| Real AVI decode / frame alignment / output size / Kaggle runtime | NOT_VERIFIED | No real video downloaded to Windows; no Kaggle run executed |
| Real visual QA / resolved split leakage / final dataset lock | NOT_VERIFIED | Requires original data and human reviews; no actual dataset artifact generated |
| Baseline, fine-tuning, final evaluation, quantization | NOT_VERIFIED | Outside this phase; no notebooks 02–05 and no metrics |

Production extraction uses bounded sequential grab/retrieve with a diagnostic seek comparison; it does not automatically choose a seek implementation. Builder has a disk reserve, cumulative JPEG budget, maximum input member size and frame pixel cap, not a hard process RSS limit. Previews are still image sheets; no video preview is generated. Hash-based leakage checks cover inspected/selected data, not unprocessed frames. See `dataset_protocol.md` for the operational approval gates.
