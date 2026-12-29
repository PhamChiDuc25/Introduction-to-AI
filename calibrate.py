#!/usr/bin/env python3
"""
Hiệu chuẩn sân cầu lông bằng Homography (chọn 4 góc sân thủ công).
- Hệ tọa độ chuẩn sân (đơn vị: mét) theo chuẩn BWF:
    + Gốc (0, 0): góc trên-trái sân ĐÔI (phía xa camera).
    + Trục X: trái -> phải (0.0 .. 6.10 m); sân đơn nằm trong [0.46, 5.64].
    + Trục Y: xa -> gần   (0.0 .. 13.40 m); lưới nằm tại y = 6.70 m.
- Hỗ trợ chế độ click mặc định là 4 góc sân ĐƠN (singles) hoặc 4 góc sân ĐÔI (doubles).
- Có kính lúp phóng to 4x quanh con trỏ chuột và tự vẽ lưới sân chiếu ngược để kiểm tra độ khớp.
- Xuất ra:
    + homography.json
    + calibration_overlay.jpg (lưới sân chiếu ngược lên ảnh gốc)
    + calibration_topdown.jpg (ảnh góc nhìn từ trên xuống sau khi nắn phẳng)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# Kích thước sân cầu lông chuẩn BWF (mét)
DOUBLES_W = 6.10
SINGLES_W = 5.18
COURT_L = 13.40
SIDE_ALLEY = 0.46               # (6.10 - 5.18) / 2
NET_Y = 6.70                    # 13.40 / 2
SHORT_SERVICE_FROM_NET = 1.98
DOUBLES_LONG_FROM_BASE = 0.76

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_image_unicode(path: Path) -> np.ndarray | None:
    """Đọc ảnh an toàn với đường dẫn Unicode/tiếng Việt trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image_unicode(path: Path, img: np.ndarray, quality: int = 92) -> bool:
    """Lưu ảnh an toàn với đường dẫn Unicode/tiếng Việt trên Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def load_frame(
    input_path: Path,
    frame_idx: int | None,
    time_sec: float | None,
) -> tuple[np.ndarray, int]:
    """Đọc 1 khung hình từ ảnh, hoặc mở cửa sổ có thanh tua video để chọn khung rõ sân."""
    if not input_path.exists():
        sys.exit(f"[LỖI] Không tìm thấy đường dẫn: {input_path}")

    if input_path.suffix.lower() in IMAGE_EXTS:
        img = load_image_unicode(input_path)
        if img is None:
            sys.exit(f"[LỖI] Không đọc được ảnh: {input_path}")
        return img, 0

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        sys.exit(f"[LỖI] Không mở được video: {input_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    if frame_idx is not None:
        start_target = frame_idx
    elif time_sec is not None:
        start_target = int(round(time_sec * fps))
    else:
        start_target = int(min(fps * 60.0, total * 0.2)) if total > 0 else 0

    if total > 0:
        start_target = max(0, min(start_target, total - 1))
    total_sec = max(1, int(total / fps)) if total > 0 else 1

    win_pick = "Tua tim khung thay ro toan san -> Nhan ENTER de cham 4 goc"
    cv2.namedWindow(win_pick, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_pick, 1280, 720)

    seek_req: list[int | None] = [start_target]
    updating_bar = [False]
    last_bar_sec = -1
    paused = True  # Mở lên dừng sẵn tại start_target để kéo thanh tua cho dễ
    current_frame = None
    cur_idx = start_target

    def on_trackbar(sec_val: int) -> None:
        if not updating_bar[0]:
            seek_req[0] = int(round(sec_val * fps))

    cv2.createTrackbar("Tua (giay)", win_pick, 0, total_sec, on_trackbar)

    while True:
        if seek_req[0] is not None:
            t_idx = seek_req[0]
            if total > 0:
                t_idx = max(0, min(t_idx, total - 1))
            else:
                t_idx = max(0, t_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, t_idx)
            seek_req[0] = None
            ok, fr = cap.read()
            if ok and fr is not None:
                current_frame = fr
                cur_idx = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        elif not paused:
            ok, fr = cap.read()
            if ok and fr is not None:
                current_frame = fr
                cur_idx = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            else:
                paused = True

        if current_frame is not None:
            cur_sec = int(cur_idx / fps)
            if cur_sec != last_bar_sec:
                updating_bar[0] = True
                cv2.setTrackbarPos("Tua (giay)", win_pick, min(cur_sec, total_sec))
                updating_bar[0] = False
                last_bar_sec = cur_sec

            oh, ow = current_frame.shape[:2]
            scale = min(1.0, 1280.0 / float(ow))
            vis = cv2.resize(current_frame, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_AREA)
            state_txt = "PAUSED" if paused else "PLAY"
            hud = f"[{cur_sec//60:02d}:{cur_sec%60:02d}/{total_sec//60:02d}:{total_sec%60:02d}] {state_txt} | Keo thanh tua / A,D:+-5s / J,L:+-30s / SPACE:Chay | ENTER: Chon"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (0, 0, 0), -1)
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win_pick, vis)

        key = cv2.waitKey(25) & 0xFF
        if cv2.getWindowProperty(win_pick, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(win_pick)
            cap.release()
            sys.exit("[INFO] Đã hủy chọn khung hình.")
        elif key == 32:  # SPACE: chạy / dừng
            paused = not paused
        elif key in (ord("d"), ord("D")):  # Tua tới 5s
            seek_req[0] = cur_idx + int(round(5 * fps))
        elif key in (ord("a"), ord("A")):  # Tua lùi 5s
            seek_req[0] = cur_idx - int(round(5 * fps))
        elif key in (ord("l"), ord("L")):  # Tua tới 30s
            seek_req[0] = cur_idx + int(round(30 * fps))
        elif key in (ord("j"), ord("J")):  # Tua lùi 30s
            seek_req[0] = cur_idx - int(round(30 * fps))
        elif key in (13, 10) and current_frame is not None:  # ENTER chốt khung
            break

    cv2.destroyWindow(win_pick)
    cap.release()
    print(f"[INFO] Đã chọn frame {cur_idx} (~{cur_idx / fps:.1f}s, fps={fps:.2f}) từ {input_path.name}")
    return current_frame, cur_idx


def get_target_corners_m(mode: str) -> np.ndarray:
    """
    Trả về tọa độ 4 góc (mét) theo thứ tự:
      1. Far-Left (TL - xa trái)
      2. Far-Right (TR - xa phải)
      3. Near-Right (BR - gần phải)
      4. Near-Left (BL - gần trái)
    """
    if mode == "doubles":
        return np.array(
            [
                [0.0, 0.0],
                [DOUBLES_W, 0.0],
                [DOUBLES_W, COURT_L],
                [0.0, COURT_L],
            ],
            dtype=np.float32,
        )
    # mode == "singles": đường biên dọc đơn cách biên đôi 0.46m mỗi bên
    return np.array(
        [
            [SIDE_ALLEY, 0.0],
            [DOUBLES_W - SIDE_ALLEY, 0.0],
            [DOUBLES_W - SIDE_ALLEY, COURT_L],
            [SIDE_ALLEY, COURT_L],
        ],
        dtype=np.float32,
    )


def get_court_segments_m() -> list[tuple[tuple[float, float], tuple[float, float], str]]:
    """Danh sách đoạn thẳng của sân cầu lông chuẩn (tọa độ mét) kèm loại đường."""
    sx1, sx2 = SIDE_ALLEY, DOUBLES_W - SIDE_ALLEY
    ss_far = NET_Y - SHORT_SERVICE_FROM_NET          # 4.72 m
    ss_near = NET_Y + SHORT_SERVICE_FROM_NET         # 8.68 m
    dl_far = DOUBLES_LONG_FROM_BASE                  # 0.76 m
    dl_near = COURT_L - DOUBLES_LONG_FROM_BASE       # 12.64 m
    cx = DOUBLES_W / 2.0                             # 3.05 m

    return [
        # Biên ngoài sân đôi
        ((0.0, 0.0), (DOUBLES_W, 0.0), "outer"),
        ((0.0, COURT_L), (DOUBLES_W, COURT_L), "outer"),
        ((0.0, 0.0), (0.0, COURT_L), "outer"),
        ((DOUBLES_W, 0.0), (DOUBLES_W, COURT_L), "outer"),
        # Biên dọc sân đơn
        ((sx1, 0.0), (sx1, COURT_L), "singles"),
        ((sx2, 0.0), (sx2, COURT_L), "singles"),
        # Vạch giao cầu ngắn & vạch giao cầu dài đôi
        ((0.0, ss_far), (DOUBLES_W, ss_far), "inner"),
        ((0.0, ss_near), (DOUBLES_W, ss_near), "inner"),
        ((0.0, dl_far), (DOUBLES_W, dl_far), "inner"),
        ((0.0, dl_near), (DOUBLES_W, dl_near), "inner"),
        # Đường chia ô giao cầu giữa sân
        ((cx, 0.0), (cx, ss_far), "inner"),
        ((cx, ss_near), (cx, COURT_L), "inner"),
        # Đường giữa sân (vị trí lưới chiếu xuống mặt sân)
        ((0.0, NET_Y), (DOUBLES_W, NET_Y), "net"),
    ]


def segment_style(kind: str) -> tuple[tuple[int, int, int], int]:
    """Màu BGR và độ dày đường vẽ."""
    if kind == "net":
        return (0, 0, 255), 2         # Đỏ: vạch lưới
    if kind == "singles":
        return (0, 255, 255), 2       # Vàng: biên dọc sân đơn
    if kind == "outer":
        return (0, 255, 0), 2         # Xanh lá: biên ngoài sân đôi
    return (255, 220, 120), 1         # Xanh nhạt: vạch giao cầu


def validate_quad(pts: np.ndarray) -> list[str]:
    """Kiểm tra thứ tự 4 góc TL -> TR -> BR -> BL."""
    warnings: list[str] = []
    tl, tr, br, bl = pts
    if not (tl[0] < tr[0] and bl[0] < br[0]):
        warnings.append("Goc trai/phai co ve bi nguoc thu tu (can click: Xa-Trai -> Xa-Phai -> Gan-Phai -> Gan-Trai).")
    if not (tl[1] < bl[1] and tr[1] < br[1]):
        warnings.append("Goc xa/gan co ve bi nguoc thu tu.")
    area = abs(cv2.contourArea(pts.astype(np.float32)))
    if area < 500:
        warnings.append("Dien tich tu giac qua nho, hay chon lai 4 goc san.")
    return warnings


def draw_court_overlay(
    img: np.ndarray,
    h_court_to_img: np.ndarray,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """Chiếu ngược toàn bộ vạch sân chuẩn lên ảnh camera để kiểm tra trực quan."""
    out = img.copy()
    h, w = out.shape[:2]
    for p1_m, p2_m, kind in get_court_segments_m():
        pts_m = np.array([[p1_m], [p2_m]], dtype=np.float32)
        proj = cv2.perspectiveTransform(pts_m, h_court_to_img).reshape(-1, 2)
        if not np.isfinite(proj).all():
            continue
        x1, y1 = int(round(proj[0, 0] * scale_x)), int(round(proj[0, 1] * scale_y))
        x2, y2 = int(round(proj[1, 0] * scale_x)), int(round(proj[1, 1] * scale_y))
        if abs(x1) > w * 10 or abs(y1) > h * 10 or abs(x2) > w * 10 or abs(y2) > h * 10:
            continue
        color, thickness = segment_style(kind)
        cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    return out


def render_topdown(
    frame: np.ndarray,
    h_img_to_court: np.ndarray,
    px_per_meter: float = 60.0,
    pad_m: float = 1.5,
) -> np.ndarray:
    """Nắn phẳng khung hình sang góc nhìn từ trên xuống và vẽ vạch sân chuẩn."""
    canvas_w = int(round((DOUBLES_W + 2 * pad_m) * px_per_meter))
    canvas_h = int(round((COURT_L + 2 * pad_m) * px_per_meter))
    t_mat = np.array(
        [
            [px_per_meter, 0.0, pad_m * px_per_meter],
            [0.0, px_per_meter, pad_m * px_per_meter],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    warped = cv2.warpPerspective(frame, t_mat @ h_img_to_court, (canvas_w, canvas_h))

    for p1_m, p2_m, kind in get_court_segments_m():
        x1 = int(round((p1_m[0] + pad_m) * px_per_meter))
        y1 = int(round((p1_m[1] + pad_m) * px_per_meter))
        x2 = int(round((p2_m[0] + pad_m) * px_per_meter))
        y2 = int(round((p2_m[1] + pad_m) * px_per_meter))
        color, thickness = segment_style(kind)
        cv2.line(warped, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    cv2.putText(
        warped,
        "Top-down preview (Yellow=Singles, Green=Doubles, Red=Net)",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return warped


def draw_loupe(
    canvas: np.ndarray,
    orig_frame: np.ndarray,
    cursor_orig: tuple[float, float],
    cursor_disp: tuple[int, int],
    zoom: float = 4.0,
    size: int = 170,
) -> None:
    """Vẽ kính lúp phóng to quanh vị trí con trỏ chuột để click đúng giao điểm vạch sân."""
    ch, cw = canvas.shape[:2]
    oh, ow = orig_frame.shape[:2]
    half = max(10, int(round(size / (2.0 * zoom))))
    cx, cy = int(round(cursor_orig[0])), int(round(cursor_orig[1]))

    x1, y1 = cx - half, cy - half
    x2, y2 = cx + half, cy + half
    patch = np.zeros((2 * half, 2 * half, 3), dtype=np.uint8)

    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(ow, x2), min(oh, y2)
    if sx2 > sx1 and sy2 > sy1:
        px1, py1 = sx1 - x1, sy1 - y1
        patch[py1 : py1 + (sy2 - sy1), px1 : px1 + (sx2 - sx1)] = orig_frame[sy1:sy2, sx1:sx2]

    loupe = cv2.resize(patch, (size, size), interpolation=cv2.INTER_NEAREST)
    mid = size // 2
    cv2.line(loupe, (mid, 0), (mid, size), (0, 255, 255), 1)
    cv2.line(loupe, (0, mid), (size, mid), (0, 255, 255), 1)
    cv2.circle(loupe, (mid, mid), 3, (0, 0, 255), 1)
    cv2.rectangle(loupe, (0, 0), (size - 1, size - 1), (255, 255, 255), 2)

    # Đặt kính lúp ở góc đối diện chuột để không che vùng cần click
    margin = 14
    lx = margin if cursor_disp[0] > cw // 2 else cw - size - margin
    ly = margin + 44 if cursor_disp[1] > ch // 2 else ch - size - margin
    if lx >= 0 and ly >= 0 and lx + size <= cw and ly + size <= ch:
        canvas[ly : ly + size, lx : lx + size] = loupe
        cv2.putText(
            canvas,
            f"Zoom {zoom:.0f}x ({cx},{cy})",
            (lx + 6, ly + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hiệu chuẩn Homography 4 góc sân cầu lông cho camera cố định."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Đường dẫn 1 ảnh sân hoặc 1 file video trận đấu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/calibration/homography.json"),
        help="Đường dẫn file JSON lưu ma trận Homography.",
    )
    parser.add_argument(
        "--mode",
        choices=["singles", "doubles"],
        default="singles",
        help="Chọn click 4 góc sân đơn (singles - mặc định) hay 4 góc ngoài sân đôi (doubles).",
    )
    parser.add_argument(
        "--frame_idx",
        type=int,
        default=None,
        help="Chỉ số frame cần lấy (nếu --input là video).",
    )
    parser.add_argument(
        "--time_sec",
        type=float,
        default=None,
        help="Thời điểm theo giây cần lấy (nếu --input là video).",
    )
    parser.add_argument(
        "--max_display_width",
        type=int,
        default=1280,
        help="Chiều rộng tối đa cửa sổ hiển thị (vẫn lưu tọa độ theo độ phân giải gốc).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame, used_frame_idx = load_frame(args.input, args.frame_idx, args.time_sec)
    orig_h, orig_w = frame.shape[:2]

    disp_scale = min(1.0, args.max_display_width / float(orig_w))
    disp_w = int(round(orig_w * disp_scale))
    disp_h = int(round(orig_h * disp_scale))
    display_base = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    corner_names = [
        "1. Far-Left (TL)",
        "2. Far-Right (TR)",
        "3. Near-Right (BR)",
        "4. Near-Left (BL)",
    ]
    dst_pts_m = get_target_corners_m(args.mode)

    print("\n=== HƯỚNG DẪN CLICK 4 GÓC SÂN ===")
    print(f"Chế độ đang chọn: {args.mode.upper()} "
          f"({'4 góc đường biên dọc TRONG - đánh đơn' if args.mode == 'singles' else '4 góc biên NGOÀI - đánh đôi'})")
    print("Thứ tự click:")
    print("  1. Góc XA - TRÁI (TL)")
    print("  2. Góc XA - PHẢI (TR)")
    print("  3. Góc GẦN - PHẢI (BR)")
    print("  4. Góc GẦN - TRÁI (BL)")
    print("Phím tắt: Chuột phải / Z = hoàn tác | R = xóa làm lại | S / Enter = lưu | Q / Esc = thoát\n")

    state: dict = {"points": [], "mouse_disp": None}
    win_name = "Calibrate Court (4 Corners)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param) -> None:
        state["mouse_disp"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(state["points"]) < 4:
            ox = float(np.clip(x / disp_scale, 0.0, orig_w - 1.0))
            oy = float(np.clip(y / disp_scale, 0.0, orig_h - 1.0))
            state["points"].append([ox, oy])
            idx = len(state["points"]) - 1
            print(f"  + Đã chọn {corner_names[idx]}: ({ox:.1f}, {oy:.1f})")
        elif event == cv2.EVENT_RBUTTONDOWN and state["points"]:
            removed = state["points"].pop()
            print(f"  - Hoàn tác điểm: ({removed[0]:.1f}, {removed[1]:.1f})")

    cv2.setMouseCallback(win_name, on_mouse)

    saved = False
    while True:
        canvas = display_base.copy()
        pts = state["points"]

        h_img_to_court = None
        h_court_to_img = None
        quad_warnings: list[str] = []

        if len(pts) == 4:
            src_arr = np.array(pts, dtype=np.float32)
            quad_warnings = validate_quad(src_arr)
            try:
                h_tmp = cv2.getPerspectiveTransform(src_arr, dst_pts_m)
                h_inv_tmp = np.linalg.inv(h_tmp)
                if np.isfinite(h_tmp).all() and np.isfinite(h_inv_tmp).all():
                    h_img_to_court = h_tmp
                    h_court_to_img = h_inv_tmp
                    canvas = draw_court_overlay(canvas, h_court_to_img, disp_scale, disp_scale)
            except np.linalg.LinAlgError:
                quad_warnings.append("Khong tinh duoc Homography kha nghich. Hay chon lai.")

        # Vẽ các điểm đã chọn và nối đa giác
        for i, (ox, oy) in enumerate(pts):
            dx, dy = int(round(ox * disp_scale)), int(round(oy * disp_scale))
            cv2.circle(canvas, (dx, dy), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (dx, dy), 8, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(i + 1),
                (dx + 10, dy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if i > 0:
                px, py = int(round(pts[i - 1][0] * disp_scale)), int(round(pts[i - 1][1] * disp_scale))
                cv2.line(canvas, (px, py), (dx, dy), (0, 180, 255), 1, cv2.LINE_AA)
        if len(pts) == 4:
            p0 = (int(round(pts[0][0] * disp_scale)), int(round(pts[0][1] * disp_scale)))
            p3 = (int(round(pts[3][0] * disp_scale)), int(round(pts[3][1] * disp_scale)))
            cv2.line(canvas, p3, p0, (0, 180, 255), 1, cv2.LINE_AA)

        # Thanh hướng dẫn trên cùng (nền bán trong suốt)
        overlay_bar = canvas.copy()
        bar_h = 40 if not quad_warnings else 64
        cv2.rectangle(overlay_bar, (0, 0), (disp_w, bar_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay_bar, 0.65, canvas, 0.35, 0, canvas)

        if len(pts) < 4:
            msg = f"[{args.mode.upper()}] Click {corner_names[len(pts)]}  |  Z/R-click: undo  |  R: reset  |  Q: quit"
            msg_color = (255, 255, 255)
        else:
            msg = "Check lines match court tape -> S/Enter: SAVE  |  Z: undo  |  R: reset  |  Q: quit"
            msg_color = (0, 255, 128) if not quad_warnings else (0, 165, 255)
        cv2.putText(canvas, msg, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, msg_color, 1, cv2.LINE_AA)

        if quad_warnings:
            cv2.putText(
                canvas,
                f"WARNING: {quad_warnings[0]}",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 120, 255),
                1,
                cv2.LINE_AA,
            )

        # Kính lúp khi đang chọn điểm
        if len(pts) < 4 and state["mouse_disp"] is not None:
            mx, my = state["mouse_disp"]
            draw_loupe(canvas, frame, (mx / disp_scale, my / disp_scale), (mx, my))

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(30) & 0xFF

        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("z"), ord("Z")) and pts:
            removed = pts.pop()
            print(f"  - Hoàn tác điểm: ({removed[0]:.1f}, {removed[1]:.1f})")
        elif key in (ord("r"), ord("R")):
            pts.clear()
            print("  - Đã xóa toàn bộ điểm, chọn lại từ đầu.")
        elif key in (ord("s"), ord("S"), 13, 10):
            if h_img_to_court is None or h_court_to_img is None:
                print("[CẢNH BÁO] Cần chọn đủ 4 góc sân hợp lệ trước khi lưu.")
                continue

            out_dir = args.output.parent
            out_dir.mkdir(parents=True, exist_ok=True)

            payload = {
                "source": str(args.input),
                "frame_index": used_frame_idx,
                "image_width": orig_w,
                "image_height": orig_h,
                "click_mode": args.mode,
                "court_dimensions_m": {
                    "doubles_width": DOUBLES_W,
                    "singles_width": SINGLES_W,
                    "length": COURT_L,
                    "side_alley": SIDE_ALLEY,
                    "net_y": NET_Y,
                    "short_service_from_net": SHORT_SERVICE_FROM_NET,
                    "doubles_long_service_from_baseline": DOUBLES_LONG_FROM_BASE,
                },
                "src_points_px": [[round(p[0], 2), round(p[1], 2)] for p in pts],
                "dst_points_m": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in dst_pts_m],
                "H_img_to_court_m": h_img_to_court.tolist(),
                "H_court_m_to_img": h_court_to_img.tolist(),
            }
            with args.output.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)

            overlay_img = draw_court_overlay(frame, h_court_to_img, 1.0, 1.0)
            for i, (ox, oy) in enumerate(pts):
                cv2.circle(overlay_img, (int(round(ox)), int(round(oy))), 7, (0, 0, 255), -1)
                cv2.putText(
                    overlay_img, str(i + 1), (int(round(ox)) + 10, int(round(oy)) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA
                )
            overlay_path = out_dir / "calibration_overlay.jpg"
            save_image_unicode(overlay_path, overlay_img)

            topdown_img = render_topdown(frame, h_img_to_court)
            topdown_path = out_dir / "calibration_topdown.jpg"
            save_image_unicode(topdown_path, topdown_img)

            print(f"\n[HOÀN TẤT] Đã lưu Homography tại: {args.output}")
            print(f"  - Ảnh kiểm tra chiếu ngược: {overlay_path}")
            print(f"  - Ảnh nắn phẳng top-down:   {topdown_path}")
            saved = True

            # Hiện nhanh ảnh top-down để kiểm tra độ vuông góc của sân
            cv2.destroyWindow(win_name)
            cv2.imshow("Top-Down Verification (press any key to close)", topdown_img)
            cv2.waitKey(0)
            break

    cv2.destroyAllWindows()
    if not saved:
        print("[INFO] Đã hủy, chưa lưu file calibration.")


if __name__ == "__main__":
    main()