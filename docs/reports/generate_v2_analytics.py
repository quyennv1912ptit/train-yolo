"""Compute complete verified V2 statistics from real Kaggle metadata, export CSV summary, and generate SVG charts."""
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

META = Path(r"c:\Users\quyennv\Downloads\metadata")
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

def load_json(name):
    return json.loads((META / name).read_text(encoding="utf-8"))

stats = load_json("stats.json")
coverage = load_json("coverage.json")
videos = load_json("videos.json")
inventory = load_json("inventory.json")
source_audit = load_json("source_audit.json")
build_plan = load_json("source_build_plan.json")
build_info = load_json("build.json")
near_dups = load_json("near_duplicates.json")
ts_warnings = load_json("cross_split_timestamp_warnings.json")
qa_status = load_json("qa_status.json")
visual_review = load_json("visual_review.json")
lock_meta = load_json("dataset_lock.json")

video_by_name = {v["video"]: v for v in videos}
inv_by_name = {v["video"]: v for v in inventory}
audit_by_name = source_audit["videos"]

# Read dataset_manifest.csv (all 21,489 rows)
manifest_rows = []
with (META / "dataset_manifest.csv").open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        row["frame_index"] = int(row["frame_index"])
        row["annotation_frame"] = int(row["annotation_frame"])
        row["width"] = int(row["width"])
        row["height"] = int(row["height"])
        row["bbox_count"] = int(row["bbox_count"])
        manifest_rows.append(row)

# Read samples.jsonl for clipped / occluded_flag / min_area
clipped_counts = Counter()
occluded_counts = Counter()
with (META / "samples.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        key = f"{r['source']}/{r['split']}"
        if r.get("clipped"):
            clipped_counts[key] += 1
        if r.get("occluded_flag"):
            occluded_counts[key] += 1

# Integrity assertions
tot_img = len(manifest_rows)
tot_box = sum(r["bbox_count"] for r in manifest_rows)
assert tot_img == 21489, tot_img
assert tot_box == 56493, tot_box
assert len(videos) == 132
assert sum(1 for v in videos if v["retained"] > 0) == 106
assert sum(1 for v in videos if v["retained"] == 0) == 26

# 1. Per-video info from source_audit + videos.json (covers ALL 132 AVIs, including excluded!)
chirla_seq_stats = defaultdict(lambda: dict(
    split="", videos_total=0, videos_used=0, fps=set(), res=set(), fourcc=set(),
    source_frames=0, duration_s=0.0, annotated_frames=0, selected=0, boxes=0, cameras_used=set()
))
wisenet_set_stats = defaultdict(lambda: dict(
    split="", videos_total=0, videos_used=0, restored=0, fps=set(), res=set(), fourcc=set(),
    source_frames=0, duration_s=0.0, annotated_frames=0, direct_candidates=0, selected=0, boxes=0,
    cameras_used=set(), invalid_bbox=0, not_sampled=0, propagated=0, near_dup=0
))

res_by_source = defaultdict(Counter)
fps_by_source = defaultdict(Counter)
fourcc_by_source = defaultdict(Counter)
total_source_frames = Counter()
total_duration_s = Counter()
total_annotated_frames = Counter()
restored_videos = []

for v in videos:
    name = v["video"]
    src, sp, grp, cam = v["source"], v["split"], v["group"], v["camera"]
    aud = audit_by_name[name]
    info = v.get("info") or aud.get("info") or {}
    fps = round(float(info["fps"]), 3) if info.get("fps") else None
    res = f"{info['width']}x{info['height']}" if info.get("width") else None
    fourcc = info.get("fourcc")
    sf = int(info.get("source_frames", 0))
    dur = float(info.get("duration_seconds", 0.0))
    ann = int(v.get("annotated_frames", 0))
    ret = int(v.get("retained", 0))
    bxs = int(v.get("bbox_count", 0))
    if res:
        res_by_source[src][res] += 1
    if fps is not None:
        fps_by_source[src][fps] += 1
    if fourcc:
        fourcc_by_source[src][fourcc] += 1
    total_source_frames[src] += sf
    total_duration_s[src] += dur
    total_annotated_frames[src] += ann
    is_restored = bool(build_plan.get(name, {}).get("restored_base"))
    if is_restored and ret > 0:
        restored_videos.append(dict(video=name, group=grp, split=sp, camera=cam, retained=ret))

    if src == "chirla":
        d = chirla_seq_stats[grp]
        d["split"] = sp
        d["videos_total"] += 1
        d["videos_used"] += int(ret > 0)
        if fps is not None: d["fps"].add(fps)
        if res: d["res"].add(res)
        if fourcc: d["fourcc"].add(fourcc)
        d["source_frames"] += sf
        d["duration_s"] += dur
        d["annotated_frames"] += ann
        d["selected"] += ret
        d["boxes"] += bxs
        if ret > 0: d["cameras_used"].add(cam)
    else:
        d = wisenet_set_stats[grp]
        d["split"] = sp
        d["videos_total"] += 1
        d["videos_used"] += int(ret > 0)
        d["restored"] += int(is_restored and ret > 0)
        if fps is not None: d["fps"].add(fps)
        if res: d["res"].add(res)
        if fourcc: d["fourcc"].add(fourcc)
        d["source_frames"] += sf
        d["duration_s"] += dur
        d["annotated_frames"] += ann
        d["direct_candidates"] += int(v.get("direct_candidates") or 0)
        d["selected"] += ret
        d["boxes"] += bxs
        if ret > 0: d["cameras_used"].add(cam)
        rej = v.get("rejections", {})
        d["invalid_bbox"] += rej.get("invalid_bbox", 0)
        d["not_sampled"] += rej.get("not_sampled", 0)
        d["propagated"] += rej.get("propagated_not_selected", 0)
        d["near_dup"] += rej.get("train_local_near_duplicate", 0)

# 2. Exact Empirical Sampling Intervals delta_t_i = (frame_{i+1} - frame_i) / fps_i
by_video_frames = defaultdict(list)
bbox_count_hist = defaultdict(Counter)
for r in manifest_rows:
    by_video_frames[r["video"]].append(r["frame_index"])
    b = r["bbox_count"]
    bucket = str(b) if b <= 5 else "6+"
    bbox_count_hist["all"][bucket] += 1
    bbox_count_hist[r["source"]][bucket] += 1
    bbox_count_hist[f"{r['source']}/{r['split']}"][bucket] += 1

intervals_by_src_split = defaultdict(list)
intervals_by_src = defaultdict(list)
intervals_by_group = defaultdict(list)
intervals_by_camera = defaultdict(list)
video_eff_fps = defaultdict(list)
dur_used_by_src_split = Counter()
img_used_by_src_split = Counter()
fps_used_by_src_split = defaultdict(set)

for vname, fidxs in by_video_frames.items():
    v = video_by_name[vname]
    src, sp, grp, cam = v["source"], v["split"], v["group"], v["camera"]
    fps = float(v["info"]["fps"])
    dur = float(v["info"]["duration_seconds"])
    fidxs = sorted(fidxs)
    dur_used_by_src_split[f"{src}/{sp}"] += dur
    img_used_by_src_split[f"{src}/{sp}"] += len(fidxs)
    fps_used_by_src_split[f"{src}/{sp}"].add(round(fps, 3))
    video_eff_fps[f"{src}/{sp}"].append(len(fidxs) / dur)
    if len(fidxs) >= 2:
        dts = [(b - a) / fps for a, b in zip(fidxs, fidxs[1:])]
        intervals_by_src_split[f"{src}/{sp}"].extend(dts)
        intervals_by_src[src].extend(dts)
        intervals_by_group[f"{src}/{sp}/{grp}"].extend(dts)
        intervals_by_camera[f"{src}/{cam}"].extend(dts)

def dt_summary(arr):
    a = np.array(arr, dtype=float)
    return dict(
        n_intervals=int(len(a)),
        mean=round(float(np.mean(a)), 4),
        median=round(float(np.median(a)), 4),
        p10=round(float(np.percentile(a, 10)), 4),
        p90=round(float(np.percentile(a, 90)), 4),
        min=round(float(np.min(a)), 4),
        max=round(float(np.max(a)), 4),
    )

sampling_table = {}
for src in ("chirla", "wisenet"):
    for sp in ("train", "val", "test"):
        k = f"{src}/{sp}"
        s = dt_summary(intervals_by_src_split[k])
        s["original_fps"] = sorted(fps_used_by_src_split[k])
        s["images"] = img_used_by_src_split[k]
        s["used_duration_s"] = round(dur_used_by_src_split[k], 2)
        s["effective_fps_pooled"] = round(img_used_by_src_split[k] / dur_used_by_src_split[k], 4)
        s["effective_fps_median_video"] = round(float(np.median(video_eff_fps[k])), 4)
        sampling_table[k] = s

# 3. Classify 52 source_audit risk groups using exact followup.classify logic
from chirla_wisenet.followup import classify
risk_classes = Counter(classify(r) for r in source_audit["risks"])
near_dist_hist = Counter(p[2] for p in near_dups["pairs"])

# 4. Export DATASET_STATISTICS_SUMMARY.csv (comprehensive)
csv_rows = []
for src in ("chirla", "wisenet"):
    for sp in ("train", "val", "test"):
        k = f"{src}/{sp}"
        st = stats[k]
        cov = coverage[k]
        sm_dt = sampling_table[k]
        orig_v = sum(1 for v in videos if v["source"] == src and v["split"] == sp)
        csv_rows.append(dict(
            level="source_split", source=src, split=sp, key=k,
            images=st["images"], share_of_total_images_pct=round(st["images"]*100/tot_img, 2),
            boxes=st["boxes"], share_of_total_boxes_pct=round(st["boxes"]*100/tot_box, 2),
            boxes_per_image=round(st["boxes"]/st["images"], 3),
            positive=st["positive"], negative=st["negative"],
            small_boxes=st["small"], small_pct=round(st["small"]*100/st["boxes"], 2),
            medium_boxes=st["medium"], medium_pct=round(st["medium"]*100/st["boxes"], 2),
            large_boxes=st["large"], large_pct=round(st["large"]*100/st["boxes"], 2),
            videos_used=cov["videos"], videos_original=orig_v,
            cameras_used=cov["cameras"], cameras_original=cov["original_cameras"],
            effective_fps=sm_dt["effective_fps_pooled"],
            median_interval_s=sm_dt["median"], mean_interval_s=sm_dt["mean"],
            p10_interval_s=sm_dt["p10"], p90_interval_s=sm_dt["p90"],
        ))
        for ck, c in sorted(stats.items()):
            if ck.startswith(k + "/"):
                cam = ck.split("/")[-1]
                csv_rows.append(dict(
                    level="camera_split", source=src, split=sp, key=cam,
                    images=c["images"], share_of_total_images_pct=round(c["images"]*100/tot_img, 2),
                    boxes=c["boxes"], share_of_total_boxes_pct=round(c["boxes"]*100/tot_box, 2),
                    boxes_per_image=round(c["boxes"]/c["images"], 3),
                    positive=c["positive"], negative=c["negative"],
                    small_boxes=c.get("small", 0), small_pct=round(c.get("small", 0)*100/c["boxes"], 2),
                    medium_boxes=c.get("medium", 0), medium_pct=round(c.get("medium", 0)*100/c["boxes"], 2),
                    large_boxes=c.get("large", 0), large_pct=round(c.get("large", 0)*100/c["boxes"], 2),
                    videos_used="", videos_original="", cameras_used="", cameras_original="",
                    effective_fps="", median_interval_s="", mean_interval_s="", p10_interval_s="", p90_interval_s="",
                ))

for grp, d in sorted(chirla_seq_stats.items()):
    dts = dt_summary(intervals_by_group[f"chirla/{d['split']}/{grp}"])
    csv_rows.append(dict(
        level="recording_group", source="chirla", split=d["split"], key=grp,
        images=d["selected"], share_of_total_images_pct=round(d["selected"]*100/tot_img, 2),
        boxes=d["boxes"], share_of_total_boxes_pct=round(d["boxes"]*100/tot_box, 2),
        boxes_per_image=round(d["boxes"]/d["selected"], 3),
        positive=d["selected"], negative=0,
        small_boxes="", small_pct="", medium_boxes="", medium_pct="", large_boxes="", large_pct="",
        videos_used=d["videos_used"], videos_original=d["videos_total"],
        cameras_used=len(d["cameras_used"]), cameras_original=7,
        effective_fps=round(d["selected"]/d["duration_s"], 4) if d["duration_s"] else "",
        median_interval_s=dts["median"], mean_interval_s=dts["mean"],
        p10_interval_s=dts["p10"], p90_interval_s=dts["p90"],
    ))

for grp, d in sorted(wisenet_set_stats.items(), key=lambda x: int(x[0].split("_")[1])):
    dts = dt_summary(intervals_by_group[f"wisenet/{d['split']}/{grp}"])
    csv_rows.append(dict(
        level="recording_group", source="wisenet", split=d["split"], key=grp,
        images=d["selected"], share_of_total_images_pct=round(d["selected"]*100/tot_img, 2),
        boxes=d["boxes"], share_of_total_boxes_pct=round(d["boxes"]*100/tot_box, 2),
        boxes_per_image=round(d["boxes"]/d["selected"], 3),
        positive=d["selected"], negative=0,
        small_boxes="", small_pct="", medium_boxes="", medium_pct="", large_boxes="", large_pct="",
        videos_used=d["videos_used"], videos_original=d["videos_total"],
        cameras_used=len(d["cameras_used"]), cameras_original=6 if d["videos_total"] == 6 else 5,
        effective_fps=round(d["selected"]/d["duration_s"], 4) if d["duration_s"] else "",
        median_interval_s=dts["median"], mean_interval_s=dts["mean"],
        p10_interval_s=dts["p10"], p90_interval_s=dts["p90"],
    ))

with (ROOT / "DATASET_STATISTICS_SUMMARY.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(csv_rows)

# 5. Generate 7 crisp SVG charts from real V2 metadata
FONT = "'Segoe UI', 'DejaVu Sans', Arial, sans-serif"
C_CHIRLA, C_WISE = "#2563EB", "#D97706"
C_SMALL, C_MED, C_LARGE = "#0EA5E9", "#10B981", "#F59E0B"
C_TRAIN, C_VAL, C_TEST = "#1D4ED8", "#0D9488", "#DC2626"
C_TEXT, C_MUTED, C_GRID = "#0F172A", "#475569", "#E2E8F0"

def esc(s): return html.escape(str(s))
def svg_wrap(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n'
            f'<style>text {{ font-family: {FONT}; fill: {C_TEXT}; }}</style>\n' + body + '\n</svg>\n')

# Chart 6 (updated): Real CHIRLA 10 sequences + WiseNET 11 recording sets
def make_fig6_groups():
    W, H = 960, 470
    parts = [
        f'<text x="{W/2}" y="28" text-anchor="middle" font-size="16" font-weight="700">Hình 6. Phân bố số ảnh được chọn theo Recording Group (CHIRLA 10 sequences &amp; WiseNET 11 sets)</text>',
        f'<text x="{W/2}" y="48" text-anchor="middle" font-size="11.5" fill="{C_MUTED}">Màu sắc biểu diễn phân tập cố định (Group Split): Xanh dương = Train | Xanh ngọc = Val | Đỏ = Test</text>',
    ]
    sp_col = {"train": C_TRAIN, "val": C_VAL, "test": C_TEST}
    def panel(x0, pw, title, items, max_y, tick_step):
        T, B = 85, 92
        ph = H - T - B
        parts.append(f'<text x="{x0+pw/2}" y="{T-14}" text-anchor="middle" font-size="12.5" font-weight="700">{esc(title)}</text>')
        for tick in range(0, max_y + 1, tick_step):
            y = T + ph - tick / max_y * ph
            parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="{C_MUTED}">{tick:,}</text>'.replace(",", "."))
        parts.append(f'<line x1="{x0}" y1="{T}" x2="{x0}" y2="{T+ph}" stroke="{C_MUTED}" stroke-width="1.2"/>')
        parts.append(f'<line x1="{x0}" y1="{T+ph}" x2="{x0+pw}" y2="{T+ph}" stroke="{C_MUTED}" stroke-width="1.2"/>')
        step = pw / len(items)
        bw = step * 0.62
        for i, (lbl, sp, val) in enumerate(items):
            cx = x0 + (i + 0.5) * step
            hb = val / max_y * ph
            parts.append(f'<rect x="{cx-bw/2:.1f}" y="{T+ph-hb:.1f}" width="{bw:.1f}" height="{hb:.1f}" fill="{sp_col[sp]}" rx="2"/>')
            parts.append(f'<text x="{cx:.1f}" y="{T+ph-hb-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700">{val:,}</text>'.replace(",", "."))
            parts.append(f'<text x="{cx:.1f}" y="{T+ph+16}" text-anchor="middle" font-size="9.5" font-weight="600">{esc(lbl)}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{T+ph+30}" text-anchor="middle" font-size="8.5" fill="{sp_col[sp]}">{sp[:2].upper()}</text>')

    c_items = [(g.replace("seq_", "s"), chirla_seq_stats[g]["split"], chirla_seq_stats[g]["selected"])
               for g in sorted(chirla_seq_stats)]
    w_items = [(g.replace("set_", "S"), wisenet_set_stats[g]["split"], wisenet_set_stats[g]["selected"])
               for g in sorted(wisenet_set_stats, key=lambda x: int(x.split("_")[1]))]
    panel(65, 410, "CHIRLA — 10 Sequences (tổng 17.206 ảnh)", c_items, 3200, 800)
    panel(535, 405, "WiseNET — 11 Recording Sets (tổng 4.283 ảnh)", w_items, 700, 140)
    lx = 340
    parts.append(f'<rect x="{lx}" y="{H-26}" width="12" height="12" fill="{C_TRAIN}"/><text x="{lx+18}" y="{H-16}" font-size="11.5">Train</text>')
    parts.append(f'<rect x="{lx+90}" y="{H-26}" width="12" height="12" fill="{C_VAL}"/><text x="{lx+108}" y="{H-16}" font-size="11.5">Validation</text>')
    parts.append(f'<rect x="{lx+205}" y="{H-26}" width="12" height="12" fill="{C_TEST}"/><text x="{lx+223}" y="{H-16}" font-size="11.5">Test</text>')
    (ASSETS / "fig6_group_distribution.svg").write_text(svg_wrap(W, H, "\n".join(parts)), encoding="utf-8")

# Chart 7: REAL Empirical Sampling Interval Histogram (delta_t_i in seconds)
def make_fig7_intervals():
    W, H = 940, 450
    parts = [
        f'<text x="{W/2}" y="28" text-anchor="middle" font-size="16" font-weight="700">Hình 7. Phân bố khoảng cách thời gian lấy mẫu thực tế Δtᵢ (giây) từ dataset_manifest.csv &amp; videos.json</text>',
        f'<text x="{W/2}" y="48" text-anchor="middle" font-size="11.5" fill="{C_MUTED}">Tính trực tiếp từ Δtᵢ = (frame_indexᵢ₊₁ − frame_indexᵢ) / FPSᵢ trên toàn bộ 21.383 cặp ảnh liên tiếp trong cùng AVI</text>',
    ]
    bins = [0.0, 0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]
    bin_labels = ["≤0,25", "0,25–0,4", "0,4–0,6", "0,6–0,8", "0,8–1,0", "1,0–1,5", "1,5–2,0", "2,0–3,0", "3,0–5,0", ">5,0"]

    def hist_panel(x0, pw, title, arr, color, stats_dict):
        T, B = 88, 92
        ph = H - T - B
        counts, _ = np.histogram(arr, bins=bins)
        pcts = counts * 100.0 / len(arr)
        max_p = max(45, int(np.ceil(max(pcts) / 10.0) * 10))
        parts.append(f'<text x="{x0+pw/2}" y="{T-22}" text-anchor="middle" font-size="12.5" font-weight="700">{esc(title)}</text>')
        parts.append(f'<text x="{x0+pw/2}" y="{T-6}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">n={stats_dict["n_intervals"]:,} | Median={stats_dict["median"]:.3f}s | Mean={stats_dict["mean"]:.3f}s | P10–P90={stats_dict["p10"]:.2f}–{stats_dict["p90"]:.2f}s</text>'.replace(",", "."))
        for tick in range(0, max_p + 1, 10):
            y = T + ph - tick / max_p * ph
            parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="{C_MUTED}">{tick}%</text>')
        parts.append(f'<line x1="{x0}" y1="{T}" x2="{x0}" y2="{T+ph}" stroke="{C_MUTED}" stroke-width="1.2"/>')
        parts.append(f'<line x1="{x0}" y1="{T+ph}" x2="{x0+pw}" y2="{T+ph}" stroke="{C_MUTED}" stroke-width="1.2"/>')
        step = pw / len(bin_labels)
        bw = step * 0.72
        for i, (lbl, p) in enumerate(zip(bin_labels, pcts)):
            cx = x0 + (i + 0.5) * step
            hb = p / max_p * ph
            parts.append(f'<rect x="{cx-bw/2:.1f}" y="{T+ph-hb:.1f}" width="{bw:.1f}" height="{hb:.1f}" fill="{color}" rx="2"/>')
            if p >= 1.0:
                parts.append(f'<text x="{cx:.1f}" y="{T+ph-hb-4:.1f}" text-anchor="middle" font-size="8.5" font-weight="600">{p:.1f}%</text>')
            parts.append(f'<text x="{cx:.1f}" y="{T+ph+16}" text-anchor="middle" font-size="8.5" transform="rotate(-25 {cx:.1f} {T+ph+16})">{esc(lbl)}</text>')
        parts.append(f'<text x="{x0+pw/2}" y="{H-14}" text-anchor="middle" font-size="11" font-weight="600">Khoảng cách thời gian Δtᵢ (giây)</text>')

    hist_panel(58, 405, "CHIRLA (toàn tập V2 — 58 AVI sử dụng)", intervals_by_src["chirla"], C_CHIRLA, dt_summary(intervals_by_src["chirla"]))
    hist_panel(515, 405, "WiseNET (toàn tập V2 — 48 AVI sử dụng)", intervals_by_src["wisenet"], C_WISE, dt_summary(intervals_by_src["wisenet"]))
    (ASSETS / "fig7_sampling_interval_histogram.svg").write_text(svg_wrap(W, H, "\n".join(parts)), encoding="utf-8")

make_fig6_groups()
make_fig7_intervals()

# Dump complete verified summary for report writing
dump = {
    "build": {
        "run_key": build_info["run_key"],
        "evidence_id": build_info["evidence_id"],
        "code_id": build_info["code_id"],
        "candidate_id": lock_meta["candidate_id"],
        "dataset_hash": lock_meta["dataset_hash"],
        "environment": build_info["environment"],
        "mode": build_info["mode"],
    },
    "totals": {
        "images": tot_img, "boxes": tot_box, "boxes_per_image": round(tot_box/tot_img, 4),
        "source_frames": dict(total_source_frames),
        "duration_s": {k: round(v, 2) for k, v in total_duration_s.items()},
        "annotated_frames": dict(total_annotated_frames),
        "resolutions_all_132": {k: dict(v) for k, v in res_by_source.items()},
        "fps_all_132": {k: dict(v) for k, v in fps_by_source.items()},
        "fourcc_all_132": {k: dict(v) for k, v in fourcc_by_source.items()},
    },
    "chirla_sequences": {
        g: {k: (sorted(v) if isinstance(v, set) else round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}
        for g, d in sorted(chirla_seq_stats.items())
    },
    "wisenet_sets": {
        g: {k: (sorted(v) if isinstance(v, set) else round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}
        for g, d in sorted(wisenet_set_stats.items(), key=lambda x: int(x[0].split("_")[1]))
    },
    "sampling_intervals": sampling_table,
    "sampling_intervals_source": {s: dt_summary(intervals_by_src[s]) for s in ("chirla", "wisenet")},
    "bbox_count_hist": {k: dict(v) for k, v in bbox_count_hist.items()},
    "max_bbox_per_image": {
        "chirla": max(r["bbox_count"] for r in manifest_rows if r["source"] == "chirla"),
        "wisenet": max(r["bbox_count"] for r in manifest_rows if r["source"] == "wisenet"),
    },
    "clipped_images": dict(clipped_counts),
    "occluded_images": dict(occluded_counts),
    "restored_base_count": len(restored_videos),
    "restored_by_split": dict(Counter(r["split"] for r in restored_videos)),
    "risk_classes_52": dict(risk_classes),
    "timestamp_warnings_count": len(ts_warnings),
    "near_duplicates_count": near_dups["count"],
    "near_duplicates_truncated": near_dups["truncated"],
    "near_duplicates_sample_dist": dict(sorted(near_dist_hist.items())),
    "wisenet_resolution_by_set": {
        g: sorted(d["res"]) for g, d in sorted(wisenet_set_stats.items(), key=lambda x: int(x[0].split("_")[1]))
    },
    "wisenet_fps_by_set": {
        g: sorted(d["fps"]) for g, d in sorted(wisenet_set_stats.items(), key=lambda x: int(x[0].split("_")[1]))
    },
}
(ROOT / "verified_metrics_dump.json").write_text(json.dumps(dump, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(dump, indent=2, ensure_ascii=False))
