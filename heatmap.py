#!/usr/bin/env python3
"""
Ve ban do nhiet (Heatmap) vi tri 2 VDV cau long danh don theo kich thuoc san chuan BWF
tu file CSV toa do chan (x_m, y_m) sinh boi process_video.py.
- Chi dung numpy + OpenCV (khong can cai them matplotlib/scipy).
- Xuat ra:
    + heatmap_combined.png  (toan san ca 2 VDV)
    + heatmap_vdv_gan.png   (nua san gan + luoi chien thuat 3x3 %)
    + heatmap_vdv_xa.png    (nua san xa  + luoi chien thuat 3x3 %)
    + scatter_positions.png (ban do cham toa do chan goc)
    + heatmap_stats.json    (thong ke quang duong, toc do, phan bo vung)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "plasma": cv2.COLORMAP_PLASMA,
    "magma": cv2.COLORMAP_MAGMA,
}


def save_image_unicode(path: Path, img: np.ndarray) -> bool:
    """Luu anh an toan voi duong dan Unicode tren Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def parse_float(val: str | None) -> float | None:
    if val is None or not str(val).strip():
        return None
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def load_court_dims(calib_path: Path | None) -> dict[str, float]:
    dims = {
        "doubles_width": 6.10,
        "singles_width": 5.18,
        "length": 13.40,
        "side_alley": 0.46,
        "net_y": 6.70,
        "short_service_from_net": 1.98,
        "doubles_long_service_from_baseline": 0.76,
    }
    if calib_path is not None and calib_path.exists():
        with calib_path.open("r", encoding="utf-8-sig") as f:
            calib = json.load(f)
        for k, v in calib.get("court_dimensions_m", {}).items():
            if k in dims:
                dims[k] = float(v)
    return dims


def suppress_jump_drift(
    raw_pts: list[dict],
    max_span_sec: float = 1.12,
    lift_h_ratio: float = 0.12,
    head_h_ratio: float = 0.08,
    use_vspike_heuristic: bool = True,
) -> tuple[list[tuple[float, float, float]], int]:
    """
    Hậu xử lý chống trượt tọa độ khi VĐV bật nhảy cho cả vdv_gan và vdv_xa:
      - Nếu use_vspike_heuristic=False (CSV từ Model AI 5 lớp chế độ model_only):
        chỉ tin tuyệt đối cờ is_jump=1 từ AI (0 đoán mò theo y1/y2 để tránh báo nhầm khi chạy).
      - Nếu use_vspike_heuristic=True (CSV model 3 lớp cũ / hybrid):
        kết hợp cờ is_jump=1 và bộ lọc đỉnh chữ V 2 chiều theo y1/y2.
    """
    if not raw_pts:
        return [], 0

    pts = sorted(raw_pts, key=lambda p: p["t"])
    n = len(pts)
    hs = [p["h"] for p in pts if p["h"] is not None and p["h"] > 5.0]
    med_h = float(np.median(hs)) if hs else 0.0

    is_jump = [bool(p.get("is_jump", False)) for p in pts]

    if use_vspike_heuristic and med_h > 5.0 and n >= 3:
        for i in range(1, n - 1):
            if is_jump[i]:
                continue
            p_i = pts[i]
            if p_i["y1"] is None or p_i["y2"] is None:
                continue
            t_i = p_i["t"]
            prev_cands = [
                pts[k] for k in range(max(0, i - 6), i)
                if pts[k]["y2"] is not None and 0.10 <= (t_i - pts[k]["t"]) <= 0.55
            ]
            next_cands = [
                pts[k] for k in range(i + 1, min(n, i + 7))
                if pts[k]["y2"] is not None and 0.10 <= (pts[k]["t"] - t_i) <= 0.55
            ]
            if not prev_cands or not next_cands:
                continue
            p_pre = max(prev_cands, key=lambda p: p["y2"])
            p_post = max(next_cands, key=lambda p: p["y2"])
            span_t = p_post["t"] - p_pre["t"]
            if span_t <= 0.12 or span_t > max_span_sec:
                continue
            up_v = (p_pre["y2"] - p_i["y2"]) / med_h
            dn_v = (p_post["y2"] - p_i["y2"]) / med_h
            up_h = (p_pre["y1"] - p_i["y1"]) / med_h
            dn_h = (p_post["y1"] - p_i["y1"]) / med_h
            lunge_drop = (p_post["y1"] - p_pre["y1"]) / med_h
            alpha = (t_i - p_pre["t"]) / span_t
            v_base = p_pre["y2"] * (1.0 - alpha) + p_post["y2"] * alpha
            lift_v = (v_base - p_i["y2"]) / med_h

            h_grow = (p_i["h"] or med_h) / max((p_pre["h"] or med_h), 1.0)
            case_a = (up_v >= 0.18 and dn_v >= 0.10 and lift_v >= 0.14)
            case_b = (up_v >= 0.10 and dn_v >= 0.10 and lift_v >= 0.11 and lunge_drop < 0.24 and (up_h >= 0.04 or dn_h >= 0.06))
            case_c = (up_v >= 0.085 and dn_v >= 0.18 and lift_v >= 0.12 and up_h >= 0.08 and dn_h >= 0.10 and lunge_drop < 0.20)
            case_d = (up_v >= 0.09 and up_h >= 0.20 and dn_h >= 0.18 and h_grow >= 1.08 and lunge_drop < 0.22)
            if case_a or case_b or case_c or case_d:
                is_jump[i] = True

    out_pts: list[tuple[float, float, float]] = []
    corrected = 0
    for i, p in enumerate(pts):
        if not is_jump[i]:
            out_pts.append((p["t"], p["x"], p["y"]))
            continue

        # Tìm điểm đứng đất gần nhất trước và sau pha nhảy (trong <= 0.85s)
        pre_idx = None
        for k in range(i - 1, max(-1, i - 8), -1):
            if not is_jump[k] and (p["t"] - pts[k]["t"]) <= 0.85:
                pre_idx = k
                break
        post_idx = None
        for k in range(i + 1, min(n, i + 8)):
            if not is_jump[k] and (pts[k]["t"] - p["t"]) <= 0.85:
                post_idx = k
                break

        if pre_idx is not None and post_idx is not None:
            t0, x0, y0 = pts[pre_idx]["t"], pts[pre_idx]["x"], pts[pre_idx]["y"]
            t1, x1, y1 = pts[post_idx]["t"], pts[post_idx]["x"], pts[post_idx]["y"]
            a = (p["t"] - t0) / max(t1 - t0, 1e-6)
            out_pts.append((p["t"], x0 * (1.0 - a) + x1 * a, y0 * (1.0 - a) + y1 * a))
            corrected += 1
        elif pre_idx is not None:
            out_pts.append((p["t"], pts[pre_idx]["x"], pts[pre_idx]["y"]))
            corrected += 1
        elif post_idx is not None:
            out_pts.append((p["t"], pts[post_idx]["x"], pts[post_idx]["y"]))
            corrected += 1
        else:
            out_pts.append((p["t"], p["x"], p["y"]))
            if p.get("is_jump", False):
                corrected += 1

    return out_pts, corrected


def detect_csv_jump_mode(csv_path: Path) -> str:
    """Đọc <stem>_summary.json cạnh CSV để biết process_video.py đã chạy jump_mode nào."""
    summary_path = csv_path.with_name(f"{csv_path.stem}_summary.json")
    if summary_path.exists():
        try:
            meta = json.loads(summary_path.read_text(encoding="utf-8-sig"))
            jm = str(meta.get("jump_mode", "")).strip().lower()
            if jm in ("model_only", "hybrid", "disabled"):
                return jm
        except Exception:
            pass
    return "hybrid"


def load_positions(
    csv_path: Path,
    min_score: float,
    dims: dict[str, float],
    pad_m: float,
    enable_jump_filter: bool = True,
    jump_filter_mode: str = "auto",
) -> dict:
    if not csv_path.exists():
        sys.exit(f"[LOI] Khong tim thay file CSV: {csv_path}")

    dw = dims["doubles_width"]
    cl = dims["length"]
    x_lo, x_hi = -pad_m - 0.5, dw + pad_m + 0.5
    y_lo, y_hi = -pad_m - 0.5, cl + pad_m + 0.5

    total_rows = 0
    valid_rows = 0
    all_times: list[float] = []
    valid_times: list[float] = []
    near_raw: list[dict] = []
    far_raw: list[dict] = []

    required = {
        "time_sec",
        "is_valid_view",
        "near_found",
        "near_x_m",
        "near_y_m",
        "far_found",
        "far_x_m",
        "far_y_m",
    }

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            sys.exit(f"[LOI] File CSV thieu cot can thiet. Cac cot hien co: {reader.fieldnames}")

        for row in reader:
            total_rows += 1
            t = parse_float(row.get("time_sec"))
            if t is not None:
                all_times.append(t)
            if str(row.get("is_valid_view", "0")).strip() != "1":
                continue
            if t is None:
                continue
            valid_rows += 1
            valid_times.append(t)

            if str(row.get("near_found", "0")).strip() == "1":
                sc = parse_float(row.get("near_score"))
                sc = 1.0 if sc is None else sc
                nx = parse_float(row.get("near_x_m"))
                ny = parse_float(row.get("near_y_m"))
                if sc >= min_score and nx is not None and ny is not None:
                    if x_lo <= nx <= x_hi and y_lo <= ny <= y_hi:
                        ny1 = parse_float(row.get("near_y1"))
                        ny2 = parse_float(row.get("near_y2"))
                        nh = (ny2 - ny1) if (ny1 is not None and ny2 is not None) else None
                        nj = str(row.get("near_is_jump", "0")).strip() == "1"
                        near_raw.append({"t": t, "x": nx, "y": ny, "y1": ny1, "y2": ny2, "h": nh, "is_jump": nj})

            if str(row.get("far_found", "0")).strip() == "1":
                sc = parse_float(row.get("far_score"))
                sc = 1.0 if sc is None else sc
                fx = parse_float(row.get("far_x_m"))
                fy = parse_float(row.get("far_y_m"))
                if sc >= min_score and fx is not None and fy is not None:
                    if x_lo <= fx <= x_hi and y_lo <= fy <= y_hi:
                        fy1 = parse_float(row.get("far_y1"))
                        fy2 = parse_float(row.get("far_y2"))
                        fh = (fy2 - fy1) if (fy1 is not None and fy2 is not None) else None
                        fj = str(row.get("far_is_jump", "0")).strip() == "1"
                        far_raw.append({"t": t, "x": fx, "y": fy, "y1": fy1, "y2": fy2, "h": fh, "is_jump": fj})

    if enable_jump_filter:
        if jump_filter_mode == "csv_only":
            use_vspike = False
        elif jump_filter_mode == "hybrid":
            use_vspike = True
        else:
            csv_jm = detect_csv_jump_mode(csv_path)
            use_vspike = (csv_jm != "model_only")
        near_pts, near_jump_corr = suppress_jump_drift(near_raw, use_vspike_heuristic=use_vspike)
        far_pts, far_jump_corr = suppress_jump_drift(far_raw, use_vspike_heuristic=use_vspike)
    else:
        near_pts = [(p["t"], p["x"], p["y"]) for p in near_raw]
        far_pts = [(p["t"], p["x"], p["y"]) for p in far_raw]
        near_jump_corr, far_jump_corr = 0, 0

    valid_times.sort()
    valid_duration = 0.0
    for i in range(1, len(valid_times)):
        dt = valid_times[i] - valid_times[i - 1]
        if 0.0 < dt <= 1.0:
            valid_duration += dt

    t_start = min(all_times) if all_times else 0.0
    t_end = max(all_times) if all_times else 0.0
    window_dur = max(0.0, t_end - t_start)

    return {
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "time_start_sec": round(t_start, 2),
        "time_end_sec": round(t_end, 2),
        "window_duration_sec": round(window_dur, 2),
        "valid_duration_sec": round(valid_duration, 2),
        "near_pts": near_pts,
        "far_pts": far_pts,
        "near_jump_corrected": near_jump_corr,
        "far_jump_corrected": far_jump_corr,
    }


def compute_movement_metrics(
    pts: list[tuple[float, float, float]],
    max_dt_sec: float = 1.0,
    max_speed_mps: float = 12.0,
) -> dict:
    if not pts:
        return {
            "samples": 0,
            "total_distance_m": 0.0,
            "tracked_time_sec": 0.0,
            "avg_speed_mps": 0.0,
            "p95_speed_mps": 0.0,
            "mean_pos_m": None,
            "std_pos_m": None,
        }

    pts_sorted = sorted(pts, key=lambda p: p[0])
    total_dist = 0.0
    tracked_time = 0.0
    speeds: list[float] = []

    for i in range(1, len(pts_sorted)):
        t0, x0, y0 = pts_sorted[i - 1]
        t1, x1, y1 = pts_sorted[i]
        dt = t1 - t0
        if 0.0 < dt <= max_dt_sec:
            d = math.hypot(x1 - x0, y1 - y0)
            spd = d / dt
            if spd <= max_speed_mps:
                total_dist += d
                tracked_time += dt
                speeds.append(spd)

    arr = np.array([[p[1], p[2]] for p in pts_sorted], dtype=np.float64)
    return {
        "samples": len(pts_sorted),
        "total_distance_m": round(total_dist, 2),
        "tracked_time_sec": round(tracked_time, 2),
        "avg_speed_mps": round(total_dist / tracked_time, 2) if tracked_time > 0 else 0.0,
        "p95_speed_mps": round(float(np.percentile(speeds, 95)), 2) if speeds else 0.0,
        "mean_pos_m": [round(float(arr[:, 0].mean()), 3), round(float(arr[:, 1].mean()), 3)],
        "std_pos_m": [round(float(arr[:, 0].std()), 3), round(float(arr[:, 1].std()), 3)],
    }


def compute_zone_stats(
    pts: list[tuple[float, float, float]],
    side: str,
    dims: dict[str, float],
) -> dict:
    """
    Chia nua san thanh luoi chien thuat 3x3:
      - Theo chieu sau (tinh tu luoi): Front, Mid, Back
      - Theo chieu ngang (goc nhin camera, theo bien don): Left, Center, Right
    """
    net_y = dims["net_y"]
    half_l = dims["length"] / 2.0
    third_l = half_l / 3.0
    sx1 = dims["side_alley"]
    sx2 = dims["doubles_width"] - dims["side_alley"]
    lane_w = (sx2 - sx1) / 3.0

    depths = ["front", "mid", "back"]
    lanes = ["left", "center", "right"]
    grid = {f"{d}_{l}": 0 for d in depths for l in lanes}
    depth_cnt = {d: 0 for d in depths}
    lane_cnt = {l: 0 for l in lanes}
    in_singles = 0

    for _, x, y in pts:
        d_net = (y - net_y) if side == "near" else (net_y - y)
        if d_net < third_l:
            dk = "front"
        elif d_net < 2.0 * third_l:
            dk = "mid"
        else:
            dk = "back"

        if x < sx1 + lane_w:
            lk = "left"
        elif x < sx2 - lane_w:
            lk = "center"
        else:
            lk = "right"

        if (sx1 <= x <= sx2) and (0.0 <= y <= dims["length"]):
            in_singles += 1

        depth_cnt[dk] += 1
        lane_cnt[lk] += 1
        grid[f"{dk}_{lk}"] += 1

    n = max(len(pts), 1)
    return {
        "depth_zone_ranges_from_net_m": {
            "front": [0.0, round(third_l, 2)],
            "mid": [round(third_l, 2), round(2.0 * third_l, 2)],
            "back": [round(2.0 * third_l, 2), round(half_l, 2)],
        },
        "lane_note": "left/center/right theo goc nhin camera (tren san don)",
        "in_singles_pct": round(100.0 * in_singles / n, 2) if pts else 0.0,
        "depth_pct": {k: round(100.0 * v / n, 1) if pts else 0.0 for k, v in depth_cnt.items()},
        "lane_pct": {k: round(100.0 * v / n, 1) if pts else 0.0 for k, v in lane_cnt.items()},
        "grid_3x3_pct": {k: round(100.0 * v / n, 1) if pts else 0.0 for k, v in grid.items()},
    }


def build_density_grid(
    pts: list[tuple[float, float, float]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    bin_size: float,
    sigma_m: float,
) -> tuple[np.ndarray, np.ndarray, list[float] | None]:
    gw = max(16, int(round((x_max - x_min) / bin_size)))
    gh = max(16, int(round((y_max - y_min) / bin_size)))
    grid = np.zeros((gh, gw), dtype=np.float32)

    if not pts:
        return grid, grid, None

    xs = np.array([p[1] for p in pts], dtype=np.float32)
    ys = np.array([p[2] for p in pts], dtype=np.float32)
    ix = np.floor((xs - x_min) / bin_size).astype(np.int32)
    iy = np.floor((ys - y_min) / bin_size).astype(np.int32)
    mask = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
    if np.any(mask):
        np.add.at(grid, (iy[mask], ix[mask]), 1.0)

    sigma_cells = max(0.5, sigma_m / bin_size)
    smooth = cv2.GaussianBlur(
        grid, (0, 0), sigmaX=sigma_cells, sigmaY=sigma_cells, borderType=cv2.BORDER_CONSTANT
    )
    max_val = float(smooth.max())
    if max_val <= 1e-8:
        return smooth, np.zeros_like(smooth), None

    py, px = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    peak_x = x_min + (px + 0.5) * bin_size
    peak_y = y_min + (py + 0.5) * bin_size
    return smooth, smooth / max_val, [round(float(peak_x), 3), round(float(peak_y), 3)]


def m_to_px(x_m: float, y_m: float, x_min: float, y_min: float, px_per_m: float) -> tuple[int, int]:
    return int(round((x_m - x_min) * px_per_m)), int(round((y_m - y_min) * px_per_m))


def draw_court_base(
    dims: dict[str, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px_per_m: float,
) -> np.ndarray:
    w = int(round((x_max - x_min) * px_per_m))
    h = int(round((y_max - y_min) * px_per_m))
    canvas = np.full((h, w, 3), (44, 48, 52), dtype=np.uint8)
    p1 = m_to_px(0.0, 0.0, x_min, y_min, px_per_m)
    p2 = m_to_px(dims["doubles_width"], dims["length"], x_min, y_min, px_per_m)
    cv2.rectangle(canvas, p1, p2, (70, 122, 42), -1)
    return canvas


def draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_px: int = 10,
    gap_px: int = 8,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_px)
        s = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        e = (int(round(x1 + dx * end)), int(round(y1 + dy * end)))
        cv2.line(img, s, e, color, thickness, cv2.LINE_AA)
        pos += dash_px + gap_px


def draw_court_lines(
    img: np.ndarray,
    dims: dict[str, float],
    x_min: float,
    y_min: float,
    px_per_m: float,
    line_thickness: int = 2,
    alpha: float = 0.90,
) -> np.ndarray:
    overlay = img.copy()
    dw = dims["doubles_width"]
    cl = dims["length"]
    alley = dims["side_alley"]
    net_y = dims["net_y"]
    ss_off = dims["short_service_from_net"]
    dl_off = dims["doubles_long_service_from_baseline"]
    cx = dw / 2.0
    white = (248, 248, 248)

    def ln(a: tuple[float, float], b: tuple[float, float]) -> None:
        cv2.line(
            overlay,
            m_to_px(a[0], a[1], x_min, y_min, px_per_m),
            m_to_px(b[0], b[1], x_min, y_min, px_per_m),
            white,
            line_thickness,
            cv2.LINE_AA,
        )

    ln((0.0, 0.0), (dw, 0.0))
    ln((0.0, cl), (dw, cl))
    ln((0.0, 0.0), (0.0, cl))
    ln((dw, 0.0), (dw, cl))
    ln((alley, 0.0), (alley, cl))
    ln((dw - alley, 0.0), (dw - alley, cl))
    ln((0.0, net_y - ss_off), (dw, net_y - ss_off))
    ln((0.0, net_y + ss_off), (dw, net_y + ss_off))
    ln((0.0, dl_off), (dw, dl_off))
    ln((0.0, cl - dl_off), (dw, cl - dl_off))
    ln((cx, 0.0), (cx, net_y - ss_off))
    ln((cx, net_y + ss_off), (cx, cl))

    p_l = m_to_px(-0.22, net_y, x_min, y_min, px_per_m)
    p_r = m_to_px(dw + 0.22, net_y, x_min, y_min, px_per_m)
    draw_dashed_line(
        overlay, p_l, p_r, (40, 60, 255), thickness=max(2, line_thickness + 1), dash_px=12, gap_px=6
    )
    cv2.circle(overlay, p_l, 5, (40, 60, 255), -1, cv2.LINE_AA)
    cv2.circle(overlay, p_r, 5, (40, 60, 255), -1, cv2.LINE_AA)

    return cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0)


def blend_heatmap(
    base: np.ndarray,
    norm_grid: np.ndarray,
    cmap_code: int,
    alpha_max: float = 0.88,
    low_cut: float = 0.03,
) -> np.ndarray:
    h, w = base.shape[:2]
    up = np.clip(cv2.resize(norm_grid, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    heat = cv2.applyColorMap((up * 255.0).astype(np.uint8), cmap_code)
    alpha = (np.clip((up - low_cut) / 0.48, 0.0, 1.0) * alpha_max)[..., None]
    out = heat.astype(np.float32) * alpha + base.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_colorbar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    cmap_code: int,
    label_left: str = "Low",
    label_right: str = "High",
) -> None:
    grad = np.repeat(np.linspace(0, 255, max(2, w), dtype=np.uint8)[None, :], h, axis=0)
    canvas[y : y + h, x : x + w] = cv2.applyColorMap(grad, cmap_code)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (220, 220, 220), 1)
    cv2.putText(
        canvas, label_left, (x, y + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA
    )
    (tw, _), _ = cv2.getTextSize(label_right, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(
        canvas,
        label_right,
        (x + w - tw, y + h + 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )


def draw_centered_pill(
    img: np.ndarray,
    text: str,
    center: tuple[int, int],
    scale: float = 0.46,
    text_color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (15, 15, 15),
    alpha: float = 0.65,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    cx, cy = center
    x1 = max(0, cx - tw // 2 - 6)
    y1 = max(0, cy - th // 2 - 4)
    x2 = min(img.shape[1], cx + tw // 2 + 6)
    y2 = min(img.shape[0], cy + th // 2 + 4)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        img[y1:y2, x1:x2] = cv2.addWeighted(np.full_like(roi, bg_color), alpha, roi, 1.0 - alpha, 0.0)
    cv2.putText(img, text, (cx - tw // 2, cy + th // 2), font, scale, text_color, 1, cv2.LINE_AA)


def render_combined_heatmap(
    near_smooth: np.ndarray,
    near_norm: np.ndarray,
    far_smooth: np.ndarray,
    far_norm: np.ndarray,
    near_peak: list[float] | None,
    far_peak: list[float] | None,
    near_metrics: dict,
    far_metrics: dict,
    dims: dict[str, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px_per_m: float,
    cmap_code: int,
    cmap_name: str,
    global_norm: bool,
    valid_duration: float,
) -> np.ndarray:
    base = draw_court_base(dims, x_min, x_max, y_min, y_max, px_per_m)
    if global_norm:
        tot = near_smooth + far_smooth
        m = float(tot.max())
        comb = (tot / m) if m > 1e-8 else np.zeros_like(tot)
        norm_note = "global norm"
    else:
        comb = np.maximum(near_norm, far_norm)
        norm_note = "per-player norm"

    court_img = draw_court_lines(
        blend_heatmap(base, comb, cmap_code), dims, x_min, y_min, px_per_m, line_thickness=2, alpha=0.88
    )

    for tag, peak, col in [("F*", far_peak, (255, 220, 80)), ("N*", near_peak, (80, 255, 255))]:
        if peak is not None:
            px, py = m_to_px(peak[0], peak[1], x_min, y_min, px_per_m)
            cv2.circle(court_img, (px, py), 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(court_img, (px, py), 4, col, -1, cv2.LINE_AA)
            cv2.putText(court_img, tag, (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    ch, cw = court_img.shape[:2]
    header_h = 66
    footer_h = 112
    canvas = np.full((header_h + ch + footer_h, cw, 3), (26, 28, 32), dtype=np.uint8)
    canvas[header_h : header_h + ch, :] = court_img

    cv2.putText(
        canvas,
        "BADMINTON PLAYER HEATMAP (COMBINED)",
        (20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"BWF Court 6.10 x 13.40 m | cmap={cmap_name} ({norm_note}) | valid time={valid_duration:.1f}s",
        (20, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 195, 205),
        1,
        cv2.LINE_AA,
    )

    fy = header_h + ch
    cv2.putText(
        canvas,
        f"VDV XA (Far):   n={far_metrics['samples']} | dist={far_metrics['total_distance_m']:.1f}m | avg={far_metrics['avg_speed_mps']:.2f} m/s",
        (20, fy + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 220, 120),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"VDV GAN (Near): n={near_metrics['samples']} | dist={near_metrics['total_distance_m']:.1f}m | avg={near_metrics['avg_speed_mps']:.2f} m/s",
        (20, fy + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (110, 255, 220),
        1,
        cv2.LINE_AA,
    )

    bar_w = min(260, max(60, cw - 40))
    draw_colorbar(canvas, 20, fy + 66, bar_w, 16, cmap_code, "Low density", "Peak hotspot (*)")
    if cw >= 460:
        cv2.putText(
            canvas,
            "F*/N*: Peak hotspot",
            (min(cw - 160, 20 + bar_w + 22), fy + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 195, 200),
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_half_court_heatmap(
    pts: list[tuple[float, float, float]],
    side: str,
    metrics: dict,
    zones: dict,
    dims: dict[str, float],
    pad_m: float,
    bin_size: float,
    sigma_m: float,
    px_per_m: float,
    cmap_code: int,
) -> np.ndarray:
    dw = dims["doubles_width"]
    cl = dims["length"]
    net_y = dims["net_y"]
    sx1 = dims["side_alley"]
    sx2 = dw - dims["side_alley"]
    half_l = cl / 2.0
    third_l = half_l / 3.0
    lane_w = (sx2 - sx1) / 3.0

    x_min, x_max = -pad_m, dw + pad_m
    if side == "near":
        y_min, y_max = net_y - 0.35, cl + pad_m
        title = "VDV GAN (NEAR PLAYER) - ZONE HEATMAP"
        depth_labels = [
            ("FRONT", net_y + 0.5 * third_l, "front"),
            ("MID", net_y + 1.5 * third_l, "mid"),
            ("BACK", net_y + 2.5 * third_l, "back"),
        ]
    else:
        y_min, y_max = -pad_m, net_y + 0.35
        title = "VDV XA (FAR PLAYER) - ZONE HEATMAP"
        depth_labels = [
            ("BACK", 0.5 * third_l, "back"),
            ("MID", 1.5 * third_l, "mid"),
            ("FRONT", 2.5 * third_l, "front"),
        ]

    _, norm_g, peak = build_density_grid(pts, x_min, x_max, y_min, y_max, bin_size, sigma_m)
    base = draw_court_base(dims, x_min, x_max, y_min, y_max, px_per_m)
    court_img = draw_court_lines(
        blend_heatmap(base, norm_g, cmap_code), dims, x_min, y_min, px_per_m, line_thickness=2, alpha=0.88
    )

    zone_col = (255, 255, 160)
    for lx in (sx1 + lane_w, sx2 - lane_w):
        ya = net_y if side == "near" else 0.0
        yb = cl if side == "near" else net_y
        draw_dashed_line(
            court_img,
            m_to_px(lx, ya, x_min, y_min, px_per_m),
            m_to_px(lx, yb, x_min, y_min, px_per_m),
            zone_col,
            thickness=1,
            dash_px=8,
            gap_px=6,
        )
    for dy in (third_l, 2.0 * third_l):
        ly = (net_y + dy) if side == "near" else (net_y - dy)
        draw_dashed_line(
            court_img,
            m_to_px(sx1, ly, x_min, y_min, px_per_m),
            m_to_px(sx2, ly, x_min, y_min, px_per_m),
            zone_col,
            thickness=1,
            dash_px=8,
            gap_px=6,
        )

    lane_centers = [
        ("left", sx1 + 0.5 * lane_w),
        ("center", sx1 + 1.5 * lane_w),
        ("right", sx1 + 2.5 * lane_w),
    ]
    for _, yc_m, dk in depth_labels:
        for lk, xc_m in lane_centers:
            pct = zones["grid_3x3_pct"][f"{dk}_{lk}"]
            draw_centered_pill(court_img, f"{pct:.1f}%", m_to_px(xc_m, yc_m, x_min, y_min, px_per_m))

    if peak is not None:
        px, py = m_to_px(peak[0], peak[1], x_min, y_min, px_per_m)
        cv2.circle(court_img, (px, py), 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(court_img, (px, py), 4, (80, 255, 255), -1, cv2.LINE_AA)

    ch, cw = court_img.shape[:2]
    side_panel_w = 165
    header_h = 62
    footer_h = 104
    total_w = cw + side_panel_w
    canvas = np.full((header_h + ch + footer_h, total_w, 3), (26, 28, 32), dtype=np.uint8)
    canvas[header_h : header_h + ch, :cw] = court_img

    cv2.putText(canvas, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Left/Center/Right: camera view | Dashed red: Net | In singles: {zones['in_singles_pct']:.1f}%",
        (18, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (185, 195, 205),
        1,
        cv2.LINE_AA,
    )

    sx = cw + 14
    cv2.putText(
        canvas, "DEPTH ZONES", (sx, header_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA
    )
    for d_label, yc_m, dk in depth_labels:
        _, py = m_to_px(0.0, yc_m, x_min, y_min, px_per_m)
        py_c = header_h + int(np.clip(py, 44, ch - 20))
        cv2.putText(
            canvas, d_label, (sx, py_c - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 240, 140), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            f"{zones['depth_pct'][dk]:.1f}%",
            (sx, py_c + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    fy = header_h + ch
    peak_txt = f"({peak[0]:.2f}m, {peak[1]:.2f}m)" if peak is not None else "N/A"
    cv2.putText(
        canvas,
        f"Samples: {metrics['samples']} | Tracked: {metrics['tracked_time_sec']:.1f}s | Distance: {metrics['total_distance_m']:.1f} m",
        (18, fy + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (225, 230, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Avg speed: {metrics['avg_speed_mps']:.2f} m/s | P95 speed: {metrics['p95_speed_mps']:.2f} m/s | Peak: {peak_txt}",
        (18, fy + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (195, 205, 215),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Lanes: L {zones['lane_pct']['left']:.1f}% | C {zones['lane_pct']['center']:.1f}% | R {zones['lane_pct']['right']:.1f}%",
        (18, fy + 71),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 220, 255),
        1,
        cv2.LINE_AA,
    )

    bar_w = min(160, side_panel_w - 10)
    bar_x = total_w - bar_w - 14
    draw_colorbar(canvas, bar_x, fy + 58, bar_w, 14, cmap_code, "Low", "High")
    return canvas


def render_scatter_positions(
    near_pts: list[tuple[float, float, float]],
    far_pts: list[tuple[float, float, float]],
    dims: dict[str, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px_per_m: float,
) -> np.ndarray:
    court = draw_court_lines(
        draw_court_base(dims, x_min, x_max, y_min, y_max, px_per_m),
        dims,
        x_min,
        y_min,
        px_per_m,
        line_thickness=2,
        alpha=0.92,
    )
    overlay = court.copy()
    for _, x, y in far_pts:
        cv2.circle(overlay, m_to_px(x, y, x_min, y_min, px_per_m), 3, (255, 190, 40), -1, cv2.LINE_AA)
    for _, x, y in near_pts:
        cv2.circle(overlay, m_to_px(x, y, x_min, y_min, px_per_m), 3, (40, 110, 255), -1, cv2.LINE_AA)
    court = cv2.addWeighted(overlay, 0.50, court, 0.50, 0.0)

    ch, cw = court.shape[:2]
    header_h = 56
    canvas = np.full((header_h + ch, cw, 3), (26, 28, 32), dtype=np.uint8)
    canvas[header_h:, :] = court
    cv2.putText(
        canvas,
        "RAW FOOTPOINT POSITIONS (SCATTER)",
        (20, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Blue: vdv_xa ({len(far_pts)})  |  Orange: vdv_gan ({len(near_pts)})",
        (20, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 210, 220),
        1,
        cv2.LINE_AA,
    )
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tao ban do nhiet cau long tu file positions.csv.")
    parser.add_argument("--csv", type=Path, default=Path("outputs/positions/positions.csv"))
    parser.add_argument("--calib", type=Path, default=Path("outputs/calibration/homography.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/heatmaps"))
    parser.add_argument("--colormap", choices=sorted(COLORMAPS.keys()), default="inferno")
    parser.add_argument("--bin_size", type=float, default=0.05)
    parser.add_argument("--sigma_m", type=float, default=0.40)
    parser.add_argument("--pad_m", type=float, default=1.0)
    parser.add_argument("--px_per_m", type=float, default=80.0)
    parser.add_argument("--half_px_per_m", type=float, default=110.0)
    parser.add_argument("--min_score", type=float, default=0.0)
    parser.add_argument("--max_dt_sec", type=float, default=1.0)
    parser.add_argument("--max_speed_mps", type=float, default=12.0)
    parser.add_argument("--global_norm", action="store_true")
    parser.add_argument("--disable_jump_filter", action="store_true", help="Tat bo loc chong truot toa do khi VDV bat nhay.")
    parser.add_argument(
        "--jump_filter_mode",
        choices=["auto", "csv_only", "hybrid"],
        default="auto",
        help="auto: chi tin co is_jump tu CSV neu summary bao model_only (5 lop), nguoc lai dung hybrid y1/y2.",
    )
    return parser.parse_args()


def _fmt_mmss(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


def render_stats_dashboard(stats_payload: dict) -> np.ndarray:
    """
    Ve bang thong ke toa do & chien thuat tong hop (thong_ke_tong_hop.png) cho ca 2 VDV
    de hien thi truc tiep tren run_demo.py va luu cung bo anh Heatmap.
    """
    w, h = 1180, 760
    canvas = np.full((h, w, 3), (20, 24, 32), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Header
    cv2.rectangle(canvas, (0, 0), (w, 86), (16, 36, 62), -1)
    cv2.line(canvas, (0, 86), (w, 86), (56, 189, 248), 2)
    cv2.putText(
        canvas,
        "BADMINTON COORDINATE & ACTIVITY STATISTICS",
        (24, 36),
        font,
        0.86,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    t_s = float(stats_payload.get("time_start_sec", 0.0))
    t_e = float(stats_payload.get("time_end_sec", 0.0))
    win_s = float(stats_payload.get("window_duration_sec", 0.0))
    val_s = float(stats_payload.get("valid_duration_sec", 0.0))
    tot_r = int(stats_payload.get("total_rows", 0))
    val_r = int(stats_payload.get("valid_rows", 0))
    filt_pct = 100.0 * (1.0 - val_r / max(tot_r, 1))
    csv_name = Path(str(stats_payload.get("csv_source", ""))).name
    sub1 = (
        f"Source: {csv_name}   |   Window: {_fmt_mmss(t_s)} -> {_fmt_mmss(t_e)} ({win_s/60.0:.2f} min)   |   "
        f"Valid Rally Time: {val_s:.1f}s ({val_s/60.0:.2f} min)"
    )
    sub2 = (
        f"Valid Court Samples: {val_r}/{tot_r} (Filtered non-court/replay: {filt_pct:.1f}%)   |   "
        f"Grid: {stats_payload.get('bin_size_m', 0.05)}m   |   Gaussian sigma: {stats_payload.get('sigma_m', 0.40)}m"
    )
    cv2.putText(canvas, sub1, (24, 60), font, 0.48, (195, 225, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, sub2, (24, 79), font, 0.43, (150, 175, 198), 1, cv2.LINE_AA)

    def draw_player_card(x0: int, y0: int, cw: int, ch: int, title: str, accent: tuple[int, int, int], pdata: dict) -> None:
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (28, 34, 46), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (58, 72, 95), 1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + 38), (34, 43, 58), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 5, y0 + 38), accent, -1)
        cv2.putText(canvas, title, (x0 + 16, y0 + 26), font, 0.62, accent, 2, cv2.LINE_AA)

        zones = pdata.get("zones", {})
        depth = zones.get("depth_pct", {})
        lanes = zones.get("lane_pct", {})
        grid = zones.get("grid_3x3_pct", {})
        mean_p = pdata.get("mean_pos_m")
        std_p = pdata.get("std_pos_m")
        peak_p = pdata.get("peak_hotspot_m")

        mean_txt = f"({mean_p[0]:.2f}m, {mean_p[1]:.2f}m)" if mean_p else "N/A"
        std_txt = f"+/-({std_p[0]:.2f}, {std_p[1]:.2f})m" if std_p else ""
        peak_txt = f"({peak_p[0]:.2f}m, {peak_p[1]:.2f}m)" if peak_p else "N/A"

        # 1. Core movement metrics table
        rows_info = [
            ("Valid samples / Tracked", f"{pdata.get('samples', 0)} pts  |  {pdata.get('tracked_time_sec', 0.0):.1f} s"),
            ("Total distance covered", f"{pdata.get('total_distance_m', 0.0):.2f} m"),
            ("Avg speed / P95 burst", f"{pdata.get('avg_speed_mps', 0.0):.2f} m/s  |  {pdata.get('p95_speed_mps', 0.0):.2f} m/s"),
            ("Mean court coord (X, Y)", f"{mean_txt}  {std_txt}"),
            ("Peak hotspot coord", f"{peak_txt}"),
            ("Inside singles court", f"{zones.get('in_singles_pct', 0.0):.2f}%"),
            ("Airborne jumps anchored", f"{pdata.get('jump_corrected_samples', 0)} frames"),
        ]
        ry = y0 + 62
        for k_txt, v_txt in rows_info:
            cv2.putText(canvas, k_txt + ":", (x0 + 16, ry), font, 0.46, (165, 180, 200), 1, cv2.LINE_AA)
            cv2.putText(canvas, v_txt, (x0 + 235, ry), font, 0.47, (242, 246, 252), 1, cv2.LINE_AA)
            cv2.line(canvas, (x0 + 14, ry + 8), (x0 + cw - 14, ry + 8), (42, 50, 66), 1)
            ry += 28

        # 2. Depth & Lane horizontal bars
        by = ry + 12
        cv2.putText(canvas, "DEPTH DISTRIBUTION (from Net)", (x0 + 16, by), font, 0.45, (140, 210, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "LANE DISTRIBUTION (Camera)", (x0 + cw // 2 + 8, by), font, 0.45, (140, 210, 245), 1, cv2.LINE_AA)
        by += 22
        bar_max_w = cw // 2 - 115
        for idx, ((dk, dl), (lk, ll)) in enumerate([
            (("front", "Front"), ("left", "Left")),
            (("mid", "Mid"), ("center", "Center")),
            (("back", "Back"), ("right", "Right")),
        ]):
            dv = float(depth.get(dk, 0.0))
            lv = float(lanes.get(lk, 0.0))
            yy = by + idx * 26
            cv2.putText(canvas, f"{dl:<6}", (x0 + 16, yy), font, 0.44, (215, 222, 232), 1, cv2.LINE_AA)
            bx1 = x0 + 74
            cv2.rectangle(canvas, (bx1, yy - 12), (bx1 + bar_max_w, yy + 2), (44, 52, 68), -1)
            bw1 = int(round(bar_max_w * min(dv, 100.0) / 100.0))
            if bw1 > 0:
                cv2.rectangle(canvas, (bx1, yy - 12), (bx1 + bw1, yy + 2), accent, -1)
            cv2.putText(canvas, f"{dv:4.1f}%", (bx1 + bar_max_w + 6, yy), font, 0.42, (240, 245, 250), 1, cv2.LINE_AA)

            lx0 = x0 + cw // 2 + 8
            cv2.putText(canvas, f"{ll:<6}", (lx0, yy), font, 0.44, (215, 222, 232), 1, cv2.LINE_AA)
            bx2 = lx0 + 62
            cv2.rectangle(canvas, (bx2, yy - 12), (bx2 + bar_max_w, yy + 2), (44, 52, 68), -1)
            bw2 = int(round(bar_max_w * min(lv, 100.0) / 100.0))
            if bw2 > 0:
                cv2.rectangle(canvas, (bx2, yy - 12), (bx2 + bw2, yy + 2), (16, 185, 129), -1)
            cv2.putText(canvas, f"{lv:4.1f}%", (bx2 + bar_max_w + 6, yy), font, 0.42, (240, 245, 250), 1, cv2.LINE_AA)

        # 3. 3x3 Tactical Zone Grid
        gy = by + 94
        cv2.putText(canvas, "3x3 TACTICAL ZONE GRID (%)", (x0 + 16, gy), font, 0.47, (255, 220, 120), 1, cv2.LINE_AA)
        gy += 14
        col_w = (cw - 110) // 3
        row_h = 34
        gx0 = x0 + 94
        headers = ["LEFT", "CENTER", "RIGHT"]
        for ci, htxt in enumerate(headers):
            cv2.putText(canvas, htxt, (gx0 + ci * col_w + col_w // 2 - 24, gy + 16), font, 0.43, (170, 185, 205), 1, cv2.LINE_AA)
        gy += 24
        max_cell = max([float(v) for v in grid.values()] or [1.0])
        for ri, (dk, dlab) in enumerate([("front", "FRONT"), ("mid", "MID"), ("back", "BACK")]):
            ry_c = gy + ri * row_h
            cv2.putText(canvas, dlab, (x0 + 16, ry_c + 22), font, 0.45, (195, 210, 228), 1, cv2.LINE_AA)
            for ci, lk in enumerate(["left", "center", "right"]):
                val = float(grid.get(f"{dk}_{lk}", 0.0))
                cx1, cy1 = gx0 + ci * col_w + 2, ry_c + 2
                cx2, cy2 = gx0 + (ci + 1) * col_w - 2, ry_c + row_h - 2
                ratio = val / max(max_cell, 1e-6)
                bg_b = int(round(46 + ratio * (accent[0] - 46) * 0.55))
                bg_g = int(round(52 + ratio * (accent[1] - 52) * 0.55))
                bg_r = int(round(64 + ratio * (accent[2] - 64) * 0.55))
                cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (bg_b, bg_g, bg_r), -1)
                cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (80, 95, 120), 1)
                txt = f"{val:.1f}%"
                (tw, th), _ = cv2.getTextSize(txt, font, 0.50, 1 if ratio < 0.75 else 2)
                cv2.putText(
                    canvas,
                    txt,
                    ((cx1 + cx2 - tw) // 2, (cy1 + cy2 + th) // 2),
                    font,
                    0.50,
                    (255, 255, 255),
                    2 if ratio >= 0.75 else 1,
                    cv2.LINE_AA,
                )

    card_w = (w - 60) // 2
    draw_player_card(20, 102, card_w, h - 122, "VDV GAN (NEAR PLAYER)", (60, 155, 255), stats_payload.get("vdv_gan", {}))
    draw_player_card(40 + card_w, 102, card_w, h - 122, "VDV XA (FAR PLAYER)", (255, 200, 70), stats_payload.get("vdv_xa", {}))
    return canvas


def write_stats_text_and_csv(stats_payload: dict, txt_path: Path, csv_path: Path) -> None:
    """Xuat file thong ke tieng Viet de doc (thong_ke_toa_do.txt) va bang Excel (thong_ke_vung_3x3.csv)."""
    t_s = float(stats_payload.get("time_start_sec", 0.0))
    t_e = float(stats_payload.get("time_end_sec", 0.0))
    win_s = float(stats_payload.get("window_duration_sec", 0.0))
    val_s = float(stats_payload.get("valid_duration_sec", 0.0))
    tot_r = int(stats_payload.get("total_rows", 0))
    val_r = int(stats_payload.get("valid_rows", 0))
    filt_pct = 100.0 * (1.0 - val_r / max(tot_r, 1))

    lines = [
        "======================================================================",
        "  BÁO CÁO THỐNG KÊ TỌA ĐỘ & VÙNG HOẠT ĐỘNG VĐV CẦU LÔNG (CHUẨN BWF)",
        "======================================================================",
        f"- Nguồn tọa độ CSV:        {stats_payload.get('csv_source', '')}",
        f"- Cửa sổ thời gian video:  {_fmt_mmss(t_s)} -> {_fmt_mmss(t_e)} ({win_s:.1f}s = {win_s/60.0:.2f} phút)",
        f"- Tổng mẫu quét / hợp lệ:  {val_r} / {tot_r} (lọc bỏ {filt_pct:.1f}% cảnh replay/cận cảnh)",
        f"- Thời lượng bóng sống:    {val_s:.1f}s ({val_s/60.0:.2f} phút)",
        f"- Tham số Heatmap:         bin={stats_payload.get('bin_size_m', 0.05)}m, sigma={stats_payload.get('sigma_m', 0.40)}m, cmap={stats_payload.get('colormap', 'inferno')}",
        "",
    ]

    csv_rows = []
    for key, label in [("vdv_gan", "VĐV GẦN (vdv_gan)"), ("vdv_xa", "VĐV XA (vdv_xa)")]:
        p = stats_payload.get(key, {})
        z = p.get("zones", {})
        depth = z.get("depth_pct", {})
        lane = z.get("lane_pct", {})
        grid = z.get("grid_3x3_pct", {})
        top_cells = sorted(grid.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_str = ", ".join(f"{k} ({v:.1f}%)" for k, v in top_cells)
        mean_p = p.get("mean_pos_m")
        std_p = p.get("std_pos_m")
        peak_p = p.get("peak_hotspot_m")

        lines.extend([
            f"--- {label} ---",
            f"  • Số mẫu tọa độ hợp lệ:       {p.get('samples', 0)}",
            f"  • Thời gian theo dõi liên tục:{p.get('tracked_time_sec', 0.0):.2f} s",
            f"  • Tổng quãng đường di chuyển: {p.get('total_distance_m', 0.0):.2f} m",
            f"  • Vận tốc TB / Bứt tốc P95:   {p.get('avg_speed_mps', 0.0):.2f} m/s  /  {p.get('p95_speed_mps', 0.0):.2f} m/s",
            f"  • Tọa độ trung bình (X, Y):   {mean_p} m  (độ lệch chuẩn: {std_p} m)",
            f"  • Tọa độ điểm nóng cực đại:   {peak_p} m",
            f"  • Tỷ lệ đứng trong sân đơn:   {z.get('in_singles_pct', 0.0):.2f}%",
            f"  • Số khung bật nhảy đã neo:   {p.get('jump_corrected_samples', 0)}",
            f"  • Phân bố chiều sâu (F/M/B):  Front {depth.get('front', 0):.1f}% | Mid {depth.get('mid', 0):.1f}% | Back {depth.get('back', 0):.1f}%",
            f"  • Phân bố làn ngang (L/C/R):  Left {lane.get('left', 0):.1f}% | Center {lane.get('center', 0):.1f}% | Right {lane.get('right', 0):.1f}%",
            f"  • Top 3 ô chiến thuật 3x3:    {top_str}",
            "",
        ])

        csv_rows.append({
            "player": key,
            "samples": p.get("samples", 0),
            "tracked_time_sec": p.get("tracked_time_sec", 0.0),
            "total_distance_m": p.get("total_distance_m", 0.0),
            "avg_speed_mps": p.get("avg_speed_mps", 0.0),
            "p95_speed_mps": p.get("p95_speed_mps", 0.0),
            "mean_x_m": mean_p[0] if mean_p else "",
            "mean_y_m": mean_p[1] if mean_p else "",
            "peak_x_m": peak_p[0] if peak_p else "",
            "peak_y_m": peak_p[1] if peak_p else "",
            "in_singles_pct": z.get("in_singles_pct", 0.0),
            "jump_corrected_samples": p.get("jump_corrected_samples", 0),
            "front_pct": depth.get("front", 0.0),
            "mid_pct": depth.get("mid", 0.0),
            "back_pct": depth.get("back", 0.0),
            "left_pct": lane.get("left", 0.0),
            "center_pct": lane.get("center", 0.0),
            "right_pct": lane.get("right", 0.0),
            **{f"zone_{k}_pct": v for k, v in grid.items()},
        })

    txt_path.write_text("\n".join(lines), encoding="utf-8")
    if csv_rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)


def main() -> None:
    args = parse_args()
    dims = load_court_dims(args.calib)
    data = load_positions(
        args.csv,
        args.min_score,
        dims,
        args.pad_m,
        enable_jump_filter=not args.disable_jump_filter,
        jump_filter_mode=args.jump_filter_mode,
    )

    near_pts = data["near_pts"]
    far_pts = data["far_pts"]
    if not near_pts and not far_pts:
        sys.exit("[LOI] Khong co toa do hop le nao trong file CSV de ve heatmap.")

    cmap_code = COLORMAPS[args.colormap]
    x_min, x_max = -args.pad_m, dims["doubles_width"] + args.pad_m
    y_min, y_max = -args.pad_m, dims["length"] + args.pad_m

    near_smooth, near_norm, near_peak = build_density_grid(
        near_pts, x_min, x_max, y_min, y_max, args.bin_size, args.sigma_m
    )
    far_smooth, far_norm, far_peak = build_density_grid(
        far_pts, x_min, x_max, y_min, y_max, args.bin_size, args.sigma_m
    )

    near_metrics = compute_movement_metrics(near_pts, args.max_dt_sec, args.max_speed_mps)
    far_metrics = compute_movement_metrics(far_pts, args.max_dt_sec, args.max_speed_mps)
    near_zones = compute_zone_stats(near_pts, "near", dims)
    far_zones = compute_zone_stats(far_pts, "far", dims)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    p_comb = args.output_dir / "heatmap_combined.png"
    p_near = args.output_dir / "heatmap_vdv_gan.png"
    p_far = args.output_dir / "heatmap_vdv_xa.png"
    p_scatter = args.output_dir / "scatter_positions.png"
    p_stats = args.output_dir / "heatmap_stats.json"
    p_stats_img = args.output_dir / "thong_ke_tong_hop.png"
    p_stats_txt = args.output_dir / "thong_ke_toa_do.txt"
    p_stats_csv = args.output_dir / "thong_ke_vung_3x3.csv"

    save_image_unicode(
        p_comb,
        render_combined_heatmap(
            near_smooth,
            near_norm,
            far_smooth,
            far_norm,
            near_peak,
            far_peak,
            near_metrics,
            far_metrics,
            dims,
            x_min,
            x_max,
            y_min,
            y_max,
            args.px_per_m,
            cmap_code,
            args.colormap,
            args.global_norm,
            data["valid_duration_sec"],
        ),
    )
    save_image_unicode(
        p_near,
        render_half_court_heatmap(
            near_pts,
            "near",
            near_metrics,
            near_zones,
            dims,
            args.pad_m,
            args.bin_size,
            args.sigma_m,
            args.half_px_per_m,
            cmap_code,
        ),
    )
    save_image_unicode(
        p_far,
        render_half_court_heatmap(
            far_pts,
            "far",
            far_metrics,
            far_zones,
            dims,
            args.pad_m,
            args.bin_size,
            args.sigma_m,
            args.half_px_per_m,
            cmap_code,
        ),
    )
    save_image_unicode(
        p_scatter,
        render_scatter_positions(
            near_pts, far_pts, dims, x_min, x_max, y_min, y_max, args.px_per_m
        ),
    )

    stats_payload = {
        "csv_source": str(args.csv),
        "total_rows": data["total_rows"],
        "valid_rows": data["valid_rows"],
        "time_start_sec": data["time_start_sec"],
        "time_end_sec": data["time_end_sec"],
        "window_duration_sec": data["window_duration_sec"],
        "window_duration_min": round(data["window_duration_sec"] / 60.0, 2),
        "valid_duration_sec": data["valid_duration_sec"],
        "colormap": args.colormap,
        "sigma_m": args.sigma_m,
        "bin_size_m": args.bin_size,
        "vdv_gan": {
            **near_metrics,
            "jump_corrected_samples": data["near_jump_corrected"],
            "peak_hotspot_m": near_peak,
            "zones": near_zones,
        },
        "vdv_xa": {
            **far_metrics,
            "jump_corrected_samples": data["far_jump_corrected"],
            "peak_hotspot_m": far_peak,
            "zones": far_zones,
        },
    }
    with p_stats.open("w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2, ensure_ascii=False)

    save_image_unicode(p_stats_img, render_stats_dashboard(stats_payload))
    write_stats_text_and_csv(stats_payload, p_stats_txt, p_stats_csv)

    print("[DONE] Da xuat heatmap & bang thong ke chi tiet:")
    print(f"  - Combined:  {p_comb}")
    print(
        f"  - VDV gan:   {p_near} "
        f"(n={near_metrics['samples']}, dist={near_metrics['total_distance_m']:.1f}m, "
        f"avg={near_metrics['avg_speed_mps']:.2f}m/s, jump_fix={data['near_jump_corrected']})"
    )
    print(
        f"  - VDV xa:    {p_far} "
        f"(n={far_metrics['samples']}, dist={far_metrics['total_distance_m']:.1f}m, "
        f"avg={far_metrics['avg_speed_mps']:.2f}m/s, jump_fix={data['far_jump_corrected']})"
    )
    print(f"  - Scatter:   {p_scatter}")
    print(f"  - Stats PNG: {p_stats_img}")
    print(f"  - Stats TXT: {p_stats_txt}")
    print(f"  - Stats CSV: {p_stats_csv}")
    print(f"  - Stats JSON:{p_stats}")


if __name__ == "__main__":
    main()