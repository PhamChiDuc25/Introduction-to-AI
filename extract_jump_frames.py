#!/usr/bin/env python3
"""
Tự động trích lọc khung hình VĐV bật nhảy (cho cả vdv_gan_nhay và vdv_xa_nhay) từ video + file CSV
(hoặc tự quét trực tiếp video bằng best_model.pth nếu chưa có CSV), xuất ảnh khung hình + file nhãn
nháp chuẩn COCO 1.0 JSON (4 lớp: vdv_gan, vdv_xa, vdv_gan_nhay, vdv_xa_nhay) để nạp thẳng lên CVAT
bằng 1 click (Menu -> Upload annotations -> COCO 1.0 -> Replace).

Ví dụ 1 — Trích cực nhanh (2 giây) từ file CSV đã chạy trên run_demo.py:
  python extract_jump_frames.py \
    --video "D:\video_tran_dau.mp4" \
    --csv outputs/positions/ten_file.csv \
    --match_id momota_jumps

Ví dụ 2 — Tự quét trực tiếp 1 đoạn video (vd hello.mp4 10-20 phút) không cần CSV trước:
  python extract_jump_frames.py \
    --video data/videos/hello.mp4 \
    --start_sec 480 --end_sec 1200 --stride 5 \
    --match_id hello_jumps2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COCO_CATEGORIES = [
    {"id": 1, "name": "vdv_gan", "supercategory": ""},
    {"id": 2, "name": "vdv_xa", "supercategory": ""},
    {"id": 3, "name": "vdv_gan_nhay", "supercategory": ""},
    {"id": 4, "name": "vdv_xa_nhay", "supercategory": ""},
]


def save_image_unicode(path: Path, img: np.ndarray, quality: int = 94) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def parse_float(v: str | None) -> float | None:
    if v is None or not str(v).strip():
        return None
    try:
        return float(v)
    except ValueError:
        return None


def detect_jumps_in_track(rows: list[dict], lift_h_ratio: float = 0.09) -> None:
    """Đánh dấu ứng viên khung hình bật nhảy trên cả 2 VĐV (near & far) theo đỉnh chữ V rộng."""
    if len(rows) < 5:
        return
    rows.sort(key=lambda z: z["t"])
    for pref in ("near", "far"):
        hs = [r[pref]["h"] for r in rows if r[pref] is not None]
        if not hs:
            continue
        med_h = float(np.median(hs))
        idxs = [i for i, r in enumerate(rows) if r[pref] is not None]
        for pos, i in enumerate(idxs):
            cur = rows[i][pref]
            t_i = rows[i]["t"]
            prev_c = [(rows[idxs[k]]["t"], rows[idxs[k]][pref]) for k in range(max(0, pos - 5), pos) if 0.08 <= (t_i - rows[idxs[k]]["t"]) <= 0.60]
            next_c = [(rows[idxs[k]]["t"], rows[idxs[k]][pref]) for k in range(pos + 1, min(len(idxs), pos + 6)) if 0.08 <= (rows[idxs[k]]["t"] - t_i) <= 0.60]
            if not prev_c or not next_c:
                continue
            pt, p_pre = max(prev_c, key=lambda z: z[1]["box"][3])
            nt, p_post = max(next_c, key=lambda z: z[1]["box"][3])
            span = nt - pt
            if span <= 0.12 or span > 1.15:
                continue
            up_v = (p_pre["box"][3] - cur["box"][3]) / med_h
            dn_v = (p_post["box"][3] - cur["box"][3]) / med_h
            up_h = (p_pre["box"][1] - cur["box"][1]) / med_h
            dn_h = (p_post["box"][1] - cur["box"][1]) / med_h
            a = (t_i - pt) / span
            y2_base = p_pre["box"][3] * (1.0 - a) + p_post["box"][3] * a
            lift_v = (y2_base - cur["box"][3]) / med_h

            is_cand = (
                (up_v >= lift_h_ratio and dn_v >= lift_h_ratio * 0.85 and lift_v >= lift_h_ratio)
                or (up_v >= 0.08 and up_h >= 0.18 and dn_h >= 0.16)
            )
            if is_cand:
                cur["is_jump"] = True
                cur["lift_score"] = max(lift_v, up_v)


def load_rows_from_csv(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        sys.exit(f"[LỖI] Không tìm thấy file CSV: {csv_path}")
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("is_valid_view", "0")).strip() != "1":
                continue
            fidx = int(float(r["frame_idx"]))
            t = parse_float(r.get("time_sec"))
            if t is None:
                continue
            item: dict = {"frame_idx": fidx, "t": t, "near": None, "far": None}
            for pref in ("near", "far"):
                if str(r.get(f"{pref}_found", "0")).strip() == "1":
                    x1 = parse_float(r.get(f"{pref}_x1"))
                    y1 = parse_float(r.get(f"{pref}_y1"))
                    x2 = parse_float(r.get(f"{pref}_x2"))
                    y2 = parse_float(r.get(f"{pref}_y2"))
                    if None not in (x1, y1, x2, y2) and (y2 - y1) > 10.0:
                        item[pref] = {
                            "box": [x1, y1, x2, y2],
                            "h": y2 - y1,
                            "is_jump": str(r.get(f"{pref}_is_jump", "0")).strip() == "1",
                            "lift_score": 0.15 if str(r.get(f"{pref}_is_jump", "0")).strip() == "1" else 0.0,
                        }
            rows.append(item)
    return rows


def scan_video_direct(
    video_path: Path,
    model_path: Path,
    start_sec: float,
    end_sec: float | None,
    stride: int,
    score_thr: float,
) -> list[dict]:
    """Quét trực tiếp video bằng Faster R-CNN khi chưa có file CSV."""
    import torch
    import process_video as pv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fast_cpu = device.type == "cpu"
    sd = torch.load(model_path, map_location=device, weights_only=True)
    nc = int(sd["roi_heads.box_predictor.cls_score.weight"].shape[0])
    model = pv.build_model(nc, fast_cpu=fast_cpu).to(device)
    model.load_state_dict(sd)
    model.eval()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[LỖI] Không mở được video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(start_sec * fps)))
    end_f = min(total, int(round(end_sec * fps))) if end_sec is not None else total
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    max_w = 1067 if fast_cpu else 1333
    rows: list[dict] = []
    fidx = start_f
    scanned = 0
    print(f"[INFO] Quét trực tiếp {video_path.name} ({start_sec:.0f}s -> {end_f/fps:.0f}s, stride={stride}, device={device})...")

    with torch.inference_mode():
        while fidx < end_f:
            if (fidx - start_f) % stride != 0:
                if not cap.grab():
                    break
                fidx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fh, fw = frame.shape[:2]
            if fw > max_w:
                s = max_w / float(fw)
                sm = cv2.resize(frame, (max_w, int(round(fh * s))), interpolation=cv2.INTER_LINEAR)
                sx, sy = fw / float(sm.shape[1]), fh / float(sm.shape[0])
            else:
                sm, sx, sy = frame, 1.0, 1.0
            rgb = cv2.cvtColor(sm, cv2.COLOR_BGR2RGB)
            t_in = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
            out = model([t_in])[0]
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy()
            keep = scores >= score_thr
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if sx != 1.0 or sy != 1.0:
                boxes[:, [0, 2]] *= sx
                boxes[:, [1, 3]] *= sy

            near_best, far_best = None, None
            for b, sc, lb in zip(boxes, scores, labels):
                cid = int(lb)
                if cid not in (1, 2, 3, 4):
                    continue
                x1, y1, x2, y2 = [float(v) for v in b]
                bh = y2 - y1
                if bh < 0.05 * fh or bh > 0.70 * fh:
                    continue
                det = {"box": [x1, y1, x2, y2], "h": bh, "score": float(sc), "is_jump": cid in (3, 4), "lift_score": 0.0}
                if cid in (1, 3):
                    if near_best is None or det["score"] > near_best["score"]:
                        near_best = det
                else:
                    if far_best is None or det["score"] > far_best["score"]:
                        far_best = det
            if near_best is not None and far_best is not None:
                rows.append({"frame_idx": fidx, "t": fidx / fps, "near": near_best, "far": far_best})
            scanned += 1
            if scanned % 100 == 0:
                print(f"  ... đã quét {scanned} khung (t={fidx/fps:.1f}s), tìm thấy {len(rows)} khung đủ 2 VĐV")
            fidx += 1

    cap.release()
    return rows


def select_jump_records(
    rows: list[dict],
    min_gap_sec: float = 0.55,
    include_standing_neighbor: bool = True,
    max_frames: int = 200,
) -> list[dict]:
    selected_idx: set[int] = set()
    last_near_t, last_far_t = -1e9, -1e9
    n_near_j, n_far_j = 0, 0

    for i, r in enumerate(rows):
        nj = r["near"] is not None and r["near"]["is_jump"]
        fj = r["far"] is not None and r["far"]["is_jump"]
        take = False
        if nj and (r["t"] - last_near_t >= min_gap_sec):
            take = True
            last_near_t = r["t"]
            n_near_j += 1
        if fj and (r["t"] - last_far_t >= min_gap_sec):
            take = True
            last_far_t = r["t"]
            n_far_j += 1
        if take:
            selected_idx.add(i)
            if include_standing_neighbor and i > 0 and (r["t"] - rows[i - 1]["t"]) <= 0.65:
                pn, pf = rows[i - 1]["near"], rows[i - 1]["far"]
                if not ((pn and pn["is_jump"]) or (pf and pf["is_jump"])):
                    selected_idx.add(i - 1)

    print(f"[INFO] Phát hiện ứng viên nhảy: vdv_gan_nhay={n_near_j}, vdv_xa_nhay={n_far_j} -> chọn {min(len(selected_idx), max_frames)} khung.")
    return [rows[i] for i in sorted(selected_idx)][:max_frames]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trích lọc khung VĐV nhảy và xuất nhãn nháp COCO 1.0 cho CVAT.")
    parser.add_argument("--video", type=Path, required=True, help="Đường dẫn video trận đấu.")
    parser.add_argument("--csv", type=Path, default=None, help="File positions.csv (nếu đã có -> trích trong 2 giây).")
    parser.add_argument("--model", type=Path, default=ROOT / "outputs/model/best_model.pth", help="Model .pth (dùng khi không truyền --csv).")
    parser.add_argument("--match_id", type=str, default=None, help="Tiền tố tên ảnh & thư mục con trong data/frames/.")
    parser.add_argument("--output_dir", type=Path, default=None, help="Thư mục lưu ảnh trích ra.")
    parser.add_argument("--coco_out", type=Path, default=None, help="File COCO 1.0 JSON nháp tải thẳng lên CVAT.")
    parser.add_argument("--start_sec", type=float, default=0.0, help="Giây bắt đầu (khi quét trực tiếp video).")
    parser.add_argument("--end_sec", type=float, default=None, help="Giây kết thúc (khi quét trực tiếp video).")
    parser.add_argument("--stride", type=int, default=5, help="Bước nhảy frame khi quét trực tiếp video.")
    parser.add_argument("--score_thr", type=float, default=0.40, help="Ngưỡng tin cậy khi quét trực tiếp video.")
    parser.add_argument("--lift_ratio", type=float, default=0.09, help="Ngưỡng độ nâng chân (tỷ lệ theo chiều cao VĐV) để lọc ứng viên nhảy.")
    parser.add_argument("--no_standing_pair", action="store_true", help="Chỉ lấy khung nhảy, không kèm khung đứng kề trước.")
    parser.add_argument("--max_frames", type=int, default=200, help="Giới hạn số khung trích tối đa.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.video.exists():
        sys.exit(f"[LỖI] Không tìm thấy video: {args.video}")

    match_id = args.match_id or f"{args.video.stem}_jumps"
    out_dir = args.output_dir or (ROOT / "data/frames" / match_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    coco_out = args.coco_out or (ROOT / "data" / f"cvat_coco_{match_id}.json")

    if args.csv is not None:
        rows = load_rows_from_csv(args.csv)
    else:
        rows = scan_video_direct(args.video, args.model, args.start_sec, args.end_sec, args.stride, args.score_thr)

    detect_jumps_in_track(rows, lift_h_ratio=args.lift_ratio)
    selected = select_jump_records(
        rows,
        include_standing_neighbor=not args.no_standing_pair,
        max_frames=args.max_frames,
    )
    if not selected:
        sys.exit("[CẢNH BÁO] Không phát hiện khung bật nhảy nào. Hãy thử giảm --lift_ratio (vd 0.07) hoặc chọn đoạn khác.")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"[LỖI] Không mở được video: {args.video}")

    images_coco: list[dict] = []
    anns_coco: list[dict] = []
    counts = {c["name"]: 0 for c in COCO_CATEGORIES}
    img_id = 1
    ann_id = 1

    for rec in selected:
        fidx = rec["frame_idx"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        fh, fw = frame.shape[:2]
        img_name = f"{match_id}__f{fidx:06d}.jpg"
        save_image_unicode(out_dir / img_name, frame)
        images_coco.append({"id": img_id, "width": fw, "height": fh, "file_name": img_name})

        for pref, base_cid, jump_cid in [("near", 1, 3), ("far", 2, 4)]:
            det = rec[pref]
            if det is None:
                continue
            x1, y1, x2, y2 = det["box"]
            x1 = max(0.0, min(float(x1), fw - 1.0))
            y1 = max(0.0, min(float(y1), fh - 1.0))
            x2 = max(x1 + 2.0, min(float(x2), float(fw)))
            y2 = max(y1 + 2.0, min(float(y2), float(fh)))
            bw, bh = x2 - x1, y2 - y1
            cid = jump_cid if det["is_jump"] else base_cid
            cname = COCO_CATEGORIES[cid - 1]["name"]
            counts[cname] += 1
            anns_coco.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cid,
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
                "segmentation": [],
            })
            ann_id += 1
        img_id += 1

    cap.release()

    coco_payload = {
        "licenses": [],
        "info": {},
        "categories": COCO_CATEGORIES,
        "images": images_coco,
        "annotations": anns_coco,
    }
    coco_out.parent.mkdir(parents=True, exist_ok=True)
    coco_out.write_text(json.dumps(coco_payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    print(f"[HOÀN TẤT] Đã trích {len(images_coco)} ảnh vào: {out_dir}")
    print(f"  - File nhãn nháp CVAT (COCO 1.0): {coco_out}")
    print(f"  - Phân bố nhãn nháp: {counts}")
    print("  -> Trên CVAT: tạo đủ 4 label (vdv_gan, vdv_xa, vdv_gan_nhay, vdv_xa_nhay), upload ảnh, rồi Menu -> Upload annotations -> COCO 1.0 -> Replace.")


if __name__ == "__main__":
    main()
