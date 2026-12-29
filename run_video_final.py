#!/usr/bin/env python3
"""
Badminton Heatmap — Giao diện 

Quy trình khép kín trong 1 cửa sổ duy nhất:
  1. Chọn video trận đấu -> tua chọn khung thấy rõ toàn sân -> click 4 points
     Nếu video đã có sẵn file hiệu chuẩn trong outputs/calibration/, tự động nạp sẵn 4 góc.
  2. Bấm "Chạy" -> tự lưu Homography vào outputs/calibration/ -> chạy process_video.py
     (nhận diện Faster R-CNN 0-lag Pipelined + FastPatchTracker + Live Heatmap song song).
  3. Ngay khi video chạy xong (hoặc nhấn Q trong cửa sổ Live), tự động chạy heatmap.py
     xuất toàn bộ bản đồ nhiệt & thống kê 3x3 vào outputs/heatmaps/<ten_video>/
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk

    HAS_PREVIEW_LIBS = True
except Exception:
    HAS_PREVIEW_LIBS = False

try:
    import calibrate as calib_mod
except Exception:
    calib_mod = None



# Bảng màu 

C_BG = "#0d1017"
C_CARD = "#151a24"
C_CARD_ALT = "#1b2230"
C_BORDER = "#263043"
C_TEXT = "#f1f5f9"
C_MUTED = "#94a3b8"
C_ACCENT = "#10b981"
C_ACCENT_HOVER = "#059669"
C_BLUE = "#38bdf8"
C_BLUE_DARK = "#0c2d48"
C_AMBER = "#f59e0b"
C_RED = "#ef4444"
C_CONSOLE_BG = "#090c12"

CORNER_PROMPTS = [
    "1/4: Góc XA - TRÁI (TL)",
    "2/4: Góc XA - PHẢI (TR)",
    "3/4: Góc GẦN - PHẢI (BR)",
    "4/4: Góc GẦN - TRÁI (BL)",
]

COLORMAP_CHOICES = ("inferno", "turbo", "jet", "plasma", "hot", "magma")


# ---------------------------------------------------------------------------
# Hàm tiện ích

def sanitize_name(stem: str, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_-")
    return cleaned or "match_run"


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def recommended_stride_for_fps(fps: float) -> int:
    """
    Chọn stride tối ưu (~0.20s/mẫu ≈ 5 Hz):
      - 25 fps -> 5, 30 fps -> 6, 50 fps -> 10, 60 fps -> 12.
    Đủ dày để bắt gọn pha bật nhảy (0.35-0.50s) đồng thời khớp tốc độ suy luận CPU (~200ms/frame)
    để phát Live mượt 1.0x realtime và nội suy hộp bao ít trễ.
    """
    if fps <= 0:
        return 6
    return max(4, min(12, int(round(fps * 0.20))))


def open_folder(path: Path) -> None:
    target = path if path.exists() else (ROOT_DIR / "outputs")
    target.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])


def count_valid_csv_rows(csv_path: Path) -> tuple[int, int]:
    """Trả về (total_rows, valid_player_rows) từ file positions.csv."""
    if not csv_path.exists():
        return 0, 0
    total = 0
    valid = 0
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total += 1
                is_v = str(row.get("is_valid_view", "0")).strip() == "1"
                nf = str(row.get("near_found", "0")).strip() == "1"
                ff = str(row.get("far_found", "0")).strip() == "1"
                if is_v and (nf or ff):
                    valid += 1
    except Exception:
        return total, valid
    return total, valid


# ---------------------------------------------------------------------------
# Fallback nhẹ cho hình học BWF nếu calibrate.py không import được

def _get_target_corners_m(mode: str) -> "np.ndarray":
    if calib_mod is not None:
        return calib_mod.get_target_corners_m(mode)
    dw, cl, alley = 6.10, 13.40, 0.46
    if mode == "doubles":
        return np.array([[0.0, 0.0], [dw, 0.0], [dw, cl], [0.0, cl]], dtype=np.float32)
    return np.array([[alley, 0.0], [dw - alley, 0.0], [dw - alley, cl], [alley, cl]], dtype=np.float32)


def _validate_quad(pts: "np.ndarray") -> list[str]:
    if calib_mod is not None:
        return calib_mod.validate_quad(pts)
    warnings: list[str] = []
    tl, tr, br, bl = pts
    if not (tl[0] < tr[0] and bl[0] < br[0]):
        warnings.append("Góc trái/phải có vẻ bị ngược thứ tự (TL -> TR -> BR -> BL).")
    if not (tl[1] < bl[1] and tr[1] < br[1]):
        warnings.append("Góc xa/gần có vẻ bị ngược thứ tự.")
    if abs(cv2.contourArea(pts.astype(np.float32))) < 500:
        warnings.append("Diện tích tứ giác quá nhỏ, hãy chọn lại 4 góc sân.")
    return warnings


def _draw_court_overlay(img: "np.ndarray", h_court_to_img: "np.ndarray", sx: float, sy: float) -> "np.ndarray":
    if calib_mod is not None:
        return calib_mod.draw_court_overlay(img, h_court_to_img, sx, sy)
    return img.copy()


def _render_topdown(frame: "np.ndarray", h_img_to_court: "np.ndarray") -> "np.ndarray":
    if calib_mod is not None:
        return calib_mod.render_topdown(frame, h_img_to_court)
    return frame.copy()


def _draw_loupe(
    canvas: "np.ndarray",
    orig_frame: "np.ndarray",
    cursor_orig: tuple[float, float],
    cursor_disp: tuple[int, int],
    zoom: float = 4.0,
    size: int = 150,
) -> None:
    if calib_mod is not None:
        calib_mod.draw_loupe(canvas, orig_frame, cursor_orig, cursor_disp, zoom=zoom, size=size)


def _save_image_unicode(path: Path, img: "np.ndarray", quality: int = 92) -> bool:
    if calib_mod is not None:
        return calib_mod.save_image_unicode(path, img, quality=quality)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def _court_dims_dict() -> dict[str, float]:
    if calib_mod is not None:
        return {
            "doubles_width": calib_mod.DOUBLES_W,
            "singles_width": calib_mod.SINGLES_W,
            "length": calib_mod.COURT_L,
            "side_alley": calib_mod.SIDE_ALLEY,
            "net_y": calib_mod.NET_Y,
            "short_service_from_net": calib_mod.SHORT_SERVICE_FROM_NET,
            "doubles_long_service_from_baseline": calib_mod.DOUBLES_LONG_FROM_BASE,
        }
    return {
        "doubles_width": 6.10,
        "singles_width": 5.18,
        "length": 13.40,
        "side_alley": 0.46,
        "net_y": 6.70,
        "short_service_from_net": 1.98,
        "doubles_long_service_from_baseline": 0.76,
    }


# ---------------------------------------------------------------------------
# Widget nút 

class ModernButton(tk.Button):
    def __init__(
        self,
        master,
        bg_color: str = C_CARD_ALT,
        hover_color: str = "#263248",
        fg_color: str = C_TEXT,
        **kwargs,
    ) -> None:
        self._bg = bg_color
        self._hover = hover_color
        self._fg = fg_color
        super().__init__(
            master,
            bg=bg_color,
            fg=fg_color,
            activebackground=hover_color,
            activeforeground=fg_color,
            disabledforeground="#64748b",
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            highlightthickness=0,
            **kwargs,
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def set_colors(self, bg_color: str, hover_color: str | None = None, fg_color: str | None = None) -> None:
        self._bg = bg_color
        if hover_color is not None:
            self._hover = hover_color
        if fg_color is not None:
            self._fg = fg_color
        self.configure(
            bg=self._bg,
            fg=self._fg,
            activebackground=self._hover,
            activeforeground=self._fg,
        )

    def _on_enter(self, _e) -> None:
        if str(self["state"]) != "disabled":
            self.configure(bg=self._hover)

    def _on_leave(self, _e) -> None:
        self.configure(bg=self._bg)


# ---------------------------------------------------------------------------
# Apply thực tế

class BadmintonStudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Badminton Heatmap")
        self.root.geometry("1340x800")
        self.root.minsize(1060, 660)
        self.root.configure(bg=C_BG)

        self._setup_ttk_styles()

        # Trạng thái thực thi pipeline
        self.running = False
        self.stop_requested = False
        self.current_proc: subprocess.Popen | None = None
        self.last_output_dir: Path = ROOT_DIR / "outputs"
        self.last_heatmap_dir: Path | None = None
        self.last_calib_dir: Path = ROOT_DIR / "outputs" / "calibration"

        # Trạng thái video & scrubber
        self.cap = None
        self.loaded_video_path: Path | None = None
        self.video_fps: float = 25.0
        self.video_total_frames: int = 0
        self.video_width: int = 0
        self.video_height: int = 0
        self.video_duration: float = 0.0
        self.current_frame_idx: int = 0
        self.is_playing: bool = False
        self._play_job = None
        self._seek_job = None
        self._resize_job = None
        self._loupe_job = None
        self._dragging_seek = False
        self._last_frame_bgr = None
        self._preview_photo = None
        self._result_photo = None

        # Thông tin hiển thị letterbox của video trên Canvas
        self._disp_info = {
            "ox": 0,
            "oy": 0,
            "dw": 1,
            "dh": 1,
            "vw": 1,
            "vh": 1,
        }

        # Trạng thái Calibrate 4 góc trực tiếp trên Canvas
        self.calib_points: list[list[float]] = []  # tọa độ gốc [x, y] theo độ phân giải video
        self.calib_frame_idx: int | None = None
        self.calib_frame_bgr = None
        self._calib_dirty: bool = False
        self._loaded_calib_json_path: Path | None = None
        self._ext_calib_data: dict | None = None
        self._hover_canvas_xy: tuple[int, int] | None = None
        self._dragging_corner_idx: int | None = None

        # Trạng thái tab trái (video / heatmap)
        self.active_left_tab: str = "video"
        self.active_result_key: str = "combined"
        self.result_files: dict[str, Path] = {}

        # Biến giao diện
        default_model = ROOT_DIR / "outputs" / "model" / "best_model.pth"
        self.video_var = tk.StringVar()
        self.model_var = tk.StringVar(value=str(default_model) if default_model.exists() else "")
        self.calib_var = tk.StringVar()
        self.use_existing_calib = tk.BooleanVar(value=False)

        self.mode_var = tk.StringVar(value="doubles")
        self.start_var = tk.StringVar(value="0")
        self.end_var = tk.StringVar(value="")
        self.stride_var = tk.StringVar(value="6")
        self.score_thr_var = tk.StringVar(value="0.32")
        self.cmap_var = tk.StringVar(value="inferno")

        self.live_view_var = tk.BooleanVar(value=True)
        self.save_video_var = tk.BooleanVar(value=False)
        self.disable_filter_var = tk.BooleanVar(value=False)

        self._build_ui()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Kiểm tra sẵn model
        if default_model.exists():
            self._log(f"[SẴN SÀNG] Model mặc định: {default_model.name}", "ok")
        else:
            self._log("[CHÚ Ý] Chưa tìm thấy outputs/model/best_model.pth — hãy chọn file .pth thủ công.", "warn")
        self._log(
            "Hướng dẫn nhanh: Chọn Video -> Tua đến khung thấy rõ toàn sân -> "
            "Click 4 góc sân ngay trên màn hình -> Bấm 'Chạy'.",
            "info",
        )

    # ------------------------------------------------------------------
    # Cấu hình TTK & Dựng giao diện
   
    def _setup_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=C_CONSOLE_BG,
            background=C_CARD_ALT,
            foreground=C_TEXT,
            arrowcolor=C_BLUE,
            bordercolor=C_BORDER,
            lightcolor=C_BORDER,
            darkcolor=C_BORDER,
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", C_CONSOLE_BG)],
            foreground=[("readonly", C_TEXT)],
            selectbackground=[("readonly", C_BLUE_DARK)],
            selectforeground=[("readonly", C_TEXT)],
        )

    def _make_card(self, parent, title: str | None = None, pad_inner: tuple[int, int] = (12, 10)) -> tk.Frame:
        """Tạo khung thẻ dark studio tách biệt shell (pack) và inner (grid/pack tự do)."""
        shell = tk.Frame(
            parent,
            bg=C_CARD,
            highlightbackground=C_BORDER,
            highlightthickness=1,
        )
        if title:
            hdr = tk.Frame(shell, bg=C_CARD)
            hdr.pack(fill=tk.X, padx=12, pady=(10, 4))
            tk.Label(
                hdr,
                text=title,
                bg=C_CARD,
                fg=C_BLUE,
                font=("Segoe UI", 9, "bold"),
            ).pack(side=tk.LEFT)
            tk.Frame(shell, bg=C_BORDER, height=1).pack(fill=tk.X, padx=12, pady=(2, 0))
        inner = tk.Frame(shell, bg=C_CARD)
        inner.pack(fill=tk.BOTH, expand=True, padx=pad_inner[0], pady=pad_inner[1])
        shell.inner = inner  # type: ignore[attr-defined]
        return shell

    def _make_entry(self, parent, textvariable: tk.StringVar, width: int = 10) -> tk.Entry:
        return tk.Entry(
            parent,
            textvariable=textvariable,
            width=width,
            bg=C_CONSOLE_BG,
            fg=C_TEXT,
            insertbackground=C_BLUE,
            disabledbackground="#10141d",
            disabledforeground="#475569",
            relief=tk.FLAT,
            highlightbackground=C_BORDER,
            highlightcolor=C_BLUE,
            highlightthickness=1,
            font=("Segoe UI", 9),
        )

    def _build_ui(self) -> None:
        # 1. Thanh tiêu đề trên cùng
        topbar = tk.Frame(self.root, bg=C_CARD, height=56, highlightbackground=C_BORDER, highlightthickness=1)
        topbar.pack(fill=tk.X)
        topbar.pack_propagate(False)

        left_brand = tk.Frame(topbar, bg=C_CARD)
        left_brand.pack(side=tk.LEFT, padx=16)
        tk.Label(
            left_brand,
            text="Badminton Heatmap",
            bg=C_CARD,
            fg=C_TEXT,
            font=("Segoe UI", 14, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            left_brand,
            text="   Calibrate 4 góc • Process Live 0-Lag • Auto Heatmap BWF",
            bg=C_CARD,
            fg=C_MUTED,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, pady=(3, 0))

        # 3 thẻ trạng thái bước pipeline
        pills_box = tk.Frame(topbar, bg=C_CARD)
        pills_box.pack(side=tk.RIGHT, padx=16)
        self.step_pills: dict[int, tk.Label] = {}
        for idx, text in [(1, "1. Calibrate"), (2, "2. Process"), (3, "3. Heatmap")]:
            lbl = tk.Label(
                pills_box,
                text=text,
                bg=C_CARD_ALT,
                fg=C_MUTED,
                font=("Segoe UI", 9, "bold"),
                padx=11,
                pady=4,
            )
            lbl.pack(side=tk.LEFT, padx=4)
            self.step_pills[idx] = lbl

        # 2. Thân chính 2 cột
        body = tk.Frame(self.root, bg=C_BG)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # Cột trái (giãn tối đa): Video + Calibrate 4 góc / Xem Kết quả Heatmap
        left_col = tk.Frame(body, bg=C_BG)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        self._build_left_stage(left_col)

        # Cột phải (cố định 450px): Input + Cấu hình + Chạy + Log
        right_col = tk.Frame(body, bg=C_BG, width=450)
        right_col.pack(side=tk.RIGHT, fill=tk.Y)
        right_col.pack_propagate(False)
        self._build_right_panel(right_col)

    def _build_left_stage(self, parent: tk.Frame) -> None:
        stage_card = tk.Frame(parent, bg=C_CARD, highlightbackground=C_BORDER, highlightthickness=1)
        stage_card.pack(fill=tk.BOTH, expand=True)

        # Thanh chuyển tab phía trên khung trái
        tab_bar = tk.Frame(stage_card, bg=C_CARD)
        tab_bar.pack(fill=tk.X, padx=12, pady=(10, 6))

        self.tab_video_btn = ModernButton(
            tab_bar,
            text="🎬 Video & Calibrate 4 góc",
            bg_color=C_BLUE_DARK,
            hover_color="#124066",
            fg_color=C_BLUE,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            command=lambda: self._switch_left_tab("video"),
        )
        self.tab_video_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.tab_result_btn = ModernButton(
            tab_bar,
            text="🔥 Kết quả Heatmap",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_MUTED,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            command=lambda: self._switch_left_tab("result"),
        )
        self.tab_result_btn.pack(side=tk.LEFT)

        self.calib_badge_lbl = tk.Label(
            tab_bar,
            text="Chưa mở video",
            bg=C_CARD_ALT,
            fg=C_MUTED,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.calib_badge_lbl.pack(side=tk.RIGHT)

        tk.Frame(stage_card, bg=C_BORDER, height=1).pack(fill=tk.X, padx=12)

        # Container chứa 2 view
        self.stage_stack = tk.Frame(stage_card, bg=C_CARD)
        self.stage_stack.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 10))

        # --- VIEW 1: VIDEO & CALIBRATE TRỰC TIẾP ---
        self.video_view = tk.Frame(self.stage_stack, bg=C_CARD)
        self.video_view.pack(fill=tk.BOTH, expand=True)

        # Thanh hướng dẫn chấm góc (tiếng Việt sắc nét)
        self.guide_banner = tk.Label(
            self.video_view,
            text="Chọn file video bên phải để bắt đầu tua & chấm 4 góc sân cầu lông.",
            bg="#101827",
            fg=C_BLUE,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=10,
            pady=6,
        )
        self.guide_banner.pack(fill=tk.X, pady=(0, 6))

        # Khung Canvas hiển thị video + click 4 góc + kính lúp 4x
        preview_wrap = tk.Frame(self.video_view, bg="#070a0f", highlightbackground=C_BORDER, highlightthickness=1)
        preview_wrap.pack(fill=tk.BOTH, expand=True)
        preview_wrap.pack_propagate(False)

        self.preview_canvas = tk.Canvas(
            preview_wrap,
            bg="#070a0f",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", self._on_preview_resize)
        self.preview_canvas.bind("<Button-1>", self._on_canvas_left_down)
        self.preview_canvas.bind("<B1-Motion>", self._on_canvas_left_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_canvas_left_up)
        self.preview_canvas.bind("<Button-3>", self._on_canvas_right_click)
        self.preview_canvas.bind("<Motion>", self._on_canvas_motion)
        self.preview_canvas.bind("<Leave>", self._on_canvas_leave)

        # Dòng thông số thời gian & độ phân giải
        meta_row = tk.Frame(self.video_view, bg=C_CARD)
        meta_row.pack(fill=tk.X, pady=(7, 2))
        self.time_lbl = tk.Label(
            meta_row,
            text="00:00.0 / 00:00.0   |   Frame: 0 / 0",
            bg=C_CARD,
            fg=C_TEXT,
            font=("Consolas", 9, "bold"),
        )
        self.time_lbl.pack(side=tk.LEFT)
        self.res_lbl = tk.Label(
            meta_row,
            text="Chưa nạp video",
            bg=C_CARD,
            fg=C_MUTED,
            font=("Segoe UI", 9),
        )
        self.res_lbl.pack(side=tk.RIGHT)

        # Thanh tua custom kiểu YouTube (Canvas)
        self.seek_canvas = tk.Canvas(
            self.video_view,
            height=22,
            bg=C_CARD,
            highlightthickness=0,
            cursor="hand2",
        )
        self.seek_canvas.pack(fill=tk.X, pady=(2, 4))
        self.seek_canvas.bind("<Configure>", lambda _e: self._draw_seek_bar())
        self.seek_canvas.bind("<Button-1>", self._on_seek_press)
        self.seek_canvas.bind("<B1-Motion>", self._on_seek_drag)
        self.seek_canvas.bind("<ButtonRelease-1>", self._on_seek_release)

        # Hàng điều khiển phát / tua
        transport = tk.Frame(self.video_view, bg=C_CARD)
        transport.pack(fill=tk.X, pady=(2, 6))

        self.play_btn = ModernButton(
            transport,
            text="▶ Phát",
            bg_color=C_BLUE_DARK,
            hover_color="#124066",
            fg_color=C_BLUE,
            font=("Segoe UI", 9, "bold"),
            width=9,
            pady=4,
            command=self._toggle_play,
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 8))

        jump_specs = [
            ("-30s", -30.0, False),
            ("-5s", -5.0, False),
            ("-1s", -1.0, False),
            ("-1f", -1.0, True),
            ("+1f", 1.0, True),
            ("+1s", 1.0, False),
            ("+5s", 5.0, False),
            ("+30s", 30.0, False),
        ]
        for label, delta, is_frame in jump_specs:
            ModernButton(
                transport,
                text=label,
                bg_color=C_CARD_ALT,
                hover_color="#263248",
                fg_color=C_TEXT,
                font=("Segoe UI", 9),
                padx=8,
                pady=4,
                command=lambda d=delta, f=is_frame: self._jump_video(d, f),
            ).pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)

        # Thanh công cụ Calibrate 4 góc + Đặt Start/End
        calib_bar = tk.Frame(self.video_view, bg="#101520", highlightbackground=C_BORDER, highlightthickness=1)
        calib_bar.pack(fill=tk.X, pady=(2, 0))
        calib_inner = tk.Frame(calib_bar, bg="#101520")
        calib_inner.pack(fill=tk.X, padx=8, pady=6)

        tk.Label(
            calib_inner,
            text="Kiểu góc:",
            bg="#101520",
            fg=C_MUTED,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 4))

        self.mode_combo = ttk.Combobox(
            calib_inner,
            textvariable=self.mode_var,
            values=("doubles", "singles"),
            state="readonly",
            width=8,
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)

        ModernButton(
            calib_inner,
            text="↩ Hoàn tác góc",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_TEXT,
            font=("Segoe UI", 9),
            padx=9,
            pady=4,
            command=self._undo_corner,
        ).pack(side=tk.LEFT, padx=2)

        ModernButton(
            calib_inner,
            text="✕ Chọn lại 4 góc",
            bg_color="#2c161b",
            hover_color="#451c24",
            fg_color="#fca5a5",
            font=("Segoe UI", 9),
            padx=9,
            pady=4,
            command=self._reset_corners,
        ).pack(side=tk.LEFT, padx=2)

        ModernButton(
            calib_inner,
            text="📍 Ghim khung chuẩn",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_BLUE,
            font=("Segoe UI", 9),
            padx=9,
            pady=4,
            command=self._pin_current_ref_frame,
        ).pack(side=tk.LEFT, padx=2)

        # Nút Đặt Start / End nằm bên phải
        ModernButton(
            calib_inner,
            text="🏁 Đặt End",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_TEXT,
            font=("Segoe UI", 9),
            padx=9,
            pady=4,
            command=self._set_end_here,
        ).pack(side=tk.RIGHT, padx=(3, 0))

        ModernButton(
            calib_inner,
            text="⏱ Đặt Start",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_TEXT,
            font=("Segoe UI", 9),
            padx=9,
            pady=4,
            command=self._set_start_here,
        ).pack(side=tk.RIGHT, padx=2)

        # --- VIEW 2: XEM KẾT QUẢ HEATMAP ---
        self.result_view = tk.Frame(self.stage_stack, bg=C_CARD)

        res_toolbar = tk.Frame(self.result_view, bg=C_CARD)
        res_toolbar.pack(fill=tk.X, pady=(0, 6))

        self.result_tab_btns: dict[str, ModernButton] = {}
        for key, label in [
            ("combined", "Tổng hợp"),
            ("near", "VĐV Gần (3×3)"),
            ("far", "VĐV Xa (3×3)"),
            ("scatter", "Scatter"),
            ("stats", "📊 Thống kê"),
            ("topdown", "Sân Top-Down"),
        ]:
            btn = ModernButton(
                res_toolbar,
                text=label,
                bg_color=C_CARD_ALT,
                hover_color="#263248",
                fg_color=C_TEXT,
                font=("Segoe UI", 9, "bold"),
                padx=9,
                pady=4,
                command=lambda k=key: self._show_result_image(k),
            )
            btn.pack(side=tk.LEFT, padx=(0, 4))
            self.result_tab_btns[key] = btn

        ModernButton(
            res_toolbar,
            text="📂 Mở thư mục",
            bg_color="#102b22",
            hover_color="#164234",
            fg_color=C_ACCENT,
            font=("Segoe UI", 9, "bold"),
            padx=9,
            pady=4,
            command=self._open_heatmap_outputs,
        ).pack(side=tk.RIGHT)

        ModernButton(
            res_toolbar,
            text="📄 Mở TXT",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_BLUE,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=4,
            command=self._open_stats_txt,
        ).pack(side=tk.RIGHT, padx=(0, 4))

        res_wrap = tk.Frame(self.result_view, bg="#070a0f", highlightbackground=C_BORDER, highlightthickness=1)
        res_wrap.pack(fill=tk.BOTH, expand=True)
        res_wrap.pack_propagate(False)

        self.result_canvas = tk.Canvas(res_wrap, bg="#070a0f", highlightthickness=0)
        self.result_canvas.pack(fill=tk.BOTH, expand=True)
        self.result_canvas.bind("<Configure>", lambda _e: self._render_result_canvas())

        self.result_stats_lbl = tk.Label(
            self.result_view,
            text="Chưa có kết quả Heatmap — hãy bấm 'Chạy' để hệ thống tự động xử lý và xuất vào thư mục outputs/.",
            bg="#101520",
            fg=C_MUTED,
            font=("Consolas", 9),
            anchor="w",
            justify=tk.LEFT,
            padx=10,
            pady=8,
        )
        self.result_stats_lbl.pack(fill=tk.X, pady=(6, 0))

    def _build_right_panel(self, parent: tk.Frame) -> None:
        # Card 1: Tệp đầu vào
        c1 = self._make_card(parent, "1. TỆP ĐẦU VÀO", pad_inner=(12, 8))
        c1.pack(fill=tk.X, pady=(0, 8))
        f1 = c1.inner
        f1.columnconfigure(1, weight=1)

        tk.Label(f1, text="Video:", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).grid(
            row=0, column=0, sticky="w", pady=3
        )
        v_entry = self._make_entry(f1, self.video_var)
        v_entry.grid(row=0, column=1, sticky="ew", padx=6, pady=3, ipady=4)
        v_entry.bind("<Return>", lambda _e: self._load_video_from_entry())
        v_entry.bind("<FocusOut>", lambda _e: self._load_video_from_entry())
        ModernButton(
            f1,
            text="Chọn...",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            font=("Segoe UI", 9),
            padx=10,
            pady=3,
            command=self._browse_video,
        ).grid(row=0, column=2, pady=3)

        tk.Label(f1, text="Model:", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).grid(
            row=1, column=0, sticky="w", pady=3
        )
        self._make_entry(f1, self.model_var).grid(row=1, column=1, sticky="ew", padx=6, pady=3, ipady=4)
        ModernButton(
            f1,
            text="Chọn...",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            font=("Segoe UI", 9),
            padx=10,
            pady=3,
            command=self._browse_model,
        ).grid(row=1, column=2, pady=3)

        chk_calib = tk.Checkbutton(
            f1,
            text="Dùng sẵn file Homography (.json) ngoài — bỏ qua chấm 4 góc",
            variable=self.use_existing_calib,
            command=self._toggle_existing_calib,
            bg=C_CARD,
            fg=C_TEXT,
            selectcolor=C_CONSOLE_BG,
            activebackground=C_CARD,
            activeforeground=C_TEXT,
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        chk_calib.grid(row=2, column=0, columnspan=3, sticky="w", pady=(5, 2))

        tk.Label(f1, text="JSON:", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).grid(
            row=3, column=0, sticky="w", pady=2
        )
        self.calib_entry = self._make_entry(f1, self.calib_var)
        self.calib_entry.grid(row=3, column=1, sticky="ew", padx=6, pady=2, ipady=4)
        self.calib_entry.bind("<Return>", lambda _e: self._load_external_calib_preview())
        self.calib_entry.bind("<FocusOut>", lambda _e: self._load_external_calib_preview())
        self.calib_btn = ModernButton(
            f1,
            text="Chọn...",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            font=("Segoe UI", 9),
            padx=10,
            pady=3,
            command=self._browse_calib,
        )
        self.calib_btn.grid(row=3, column=2, pady=2)
        self._toggle_existing_calib()

        # Card 2: Cấu hình xử lý & Nút Chạy
        c2 = self._make_card(parent, "2. CẤU HÌNH XỬ LÝ & XUẤT HEATMAP", pad_inner=(12, 8))
        c2.pack(fill=tk.X, pady=(0, 8))
        f2 = c2.inner

        # Dòng thời gian Start / End + Preset nhanh
        r_time = tk.Frame(f2, bg=C_CARD)
        r_time.pack(fill=tk.X, pady=(0, 6))
        tk.Label(r_time, text="Start (s):", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._make_entry(r_time, self.start_var, width=6).pack(side=tk.LEFT, padx=(4, 8), ipady=3)
        tk.Label(r_time, text="End (s):", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._make_entry(r_time, self.end_var, width=6).pack(side=tk.LEFT, padx=(4, 8), ipady=3)

        for label, secs in [("+1p", 60), ("+5p", 300), ("+10p", 600), ("Full", None)]:
            fg_c = C_ACCENT if label == "+10p" else C_TEXT
            ModernButton(
                r_time,
                text=label,
                bg_color=C_CARD_ALT,
                hover_color="#263248",
                fg_color=fg_c,
                font=("Segoe UI", 9, "bold" if label == "+10p" else "normal"),
                padx=7,
                pady=3,
                command=lambda s=secs: self._apply_duration_preset(s),
            ).pack(side=tk.LEFT, padx=2)

        # Dòng Stride / Score / Colormap
        r_opt = tk.Frame(f2, bg=C_CARD)
        r_opt.pack(fill=tk.X, pady=(0, 6))

        tk.Label(r_opt, text="Stride:", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._make_entry(r_opt, self.stride_var, width=4).pack(side=tk.LEFT, padx=(4, 10), ipady=3)

        tk.Label(r_opt, text="Score:", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._make_entry(r_opt, self.score_thr_var, width=5).pack(side=tk.LEFT, padx=(4, 10), ipady=3)

        tk.Label(r_opt, text="Màu:", bg=C_CARD, fg=C_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        ttk.Combobox(
            r_opt,
            textvariable=self.cmap_var,
            values=COLORMAP_CHOICES,
            state="readonly",
            width=9,
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(4, 0), fill=tk.X, expand=True)

        # Các tùy chọn checkbox
        for var, txt, col in [
            (self.live_view_var, "Phát Live nhận diện + Heatmap song song (0 lag)", C_ACCENT),
            (self.save_video_var, "Lưu video side-by-side (.mp4 vào outputs/preview/)", C_TEXT),
            (self.disable_filter_var, "Tắt lọc cảnh toàn sân 3 lớp (chỉ dùng khi góc máy đổi)", C_MUTED),
        ]:
            tk.Checkbutton(
                f2,
                text=txt,
                variable=var,
                bg=C_CARD,
                fg=col,
                selectcolor=C_CONSOLE_BG,
                activebackground=C_CARD,
                activeforeground=col,
                font=("Segoe UI", 9),
                cursor="hand2",
            ).pack(anchor="w", pady=1)

        tk.Label(
            f2,
            text="💡 Mẹo: Khi xem Live, nhấn Q để dừng sớm & tự động xuất Heatmap ra outputs/",
            bg=C_CARD,
            fg=C_AMBER,
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 8))

        # Hàng nút hành động chính
        action_row = tk.Frame(f2, bg=C_CARD)
        action_row.pack(fill=tk.X)

        self.run_btn = ModernButton(
            action_row,
            text="Chạy",
            bg_color=C_ACCENT,
            hover_color=C_ACCENT_HOVER,
            fg_color="#042117",
            font=("Segoe UI", 11, "bold"),
            pady=9,
            command=self._start_pipeline,
        )
        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.stop_btn = ModernButton(
            action_row,
            text="⏹ Dừng",
            bg_color="#3f171c",
            hover_color="#5c1d25",
            fg_color="#fca5a5",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=9,
            state=tk.DISABLED,
            command=self._stop_pipeline,
        )
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.open_out_btn = ModernButton(
            action_row,
            text="📂 Outputs",
            bg_color=C_CARD_ALT,
            hover_color="#263248",
            fg_color=C_TEXT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=9,
            command=self._open_heatmap_outputs,
        )
        self.open_out_btn.pack(side=tk.LEFT)

        # Card 3: Nhật ký thực thi
        c3 = self._make_card(parent, "3. NHẬT KÝ THỰC THI", pad_inner=(10, 8))
        c3.pack(fill=tk.BOTH, expand=True)
        f3 = c3.inner

        self.log_text = scrolledtext.ScrolledText(
            f3,
            bg=C_CONSOLE_BG,
            fg="#cbd5e1",
            insertbackground=C_BLUE,
            relief=tk.FLAT,
            bd=0,
            font=("Consolas", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.tag_configure("ok", foreground="#34d399")
        self.log_text.tag_configure("err", foreground="#f87171")
        self.log_text.tag_configure("warn", foreground="#fbbf24")
        self.log_text.tag_configure("step", foreground="#38bdf8", font=("Consolas", 9, "bold"))
        self.log_text.tag_configure("info", foreground="#e2e8f0")
        self.log_text.tag_configure("dim", foreground="#64748b")

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", self._on_space_key)
        self.root.bind("<Left>", lambda e: self._on_arrow_key(e, -1.0))
        self.root.bind("<Right>", lambda e: self._on_arrow_key(e, 1.0))
        self.root.bind("<Shift-Left>", lambda e: self._on_arrow_key(e, -5.0))
        self.root.bind("<Shift-Right>", lambda e: self._on_arrow_key(e, 5.0))
        self.root.bind("<Control-z>", self._on_ctrl_z)

    def _is_typing_in_entry(self) -> bool:
        w = self.root.focus_get()
        return isinstance(w, (tk.Entry, ttk.Entry, tk.Text))

    def _on_space_key(self, _e) -> None:
        if not self._is_typing_in_entry() and self.active_left_tab == "video":
            self._toggle_play()

    def _on_arrow_key(self, _e, delta_sec: float) -> None:
        if not self._is_typing_in_entry() and self.active_left_tab == "video":
            self._jump_video(delta_sec, is_frame=False)

    def _on_ctrl_z(self, _e) -> None:
        if not self._is_typing_in_entry() and self.active_left_tab == "video":
            self._undo_corner()

    # ------------------------------------------------------------------
    # Điều khiển Tab & Trạng thái Pill / Log
  
    def _switch_left_tab(self, tab: str) -> None:
        self.active_left_tab = tab
        if tab == "video":
            self.result_view.pack_forget()
            self.video_view.pack(fill=tk.BOTH, expand=True)
            self.tab_video_btn.set_colors(C_BLUE_DARK, "#124066", C_BLUE)
            self.tab_result_btn.set_colors(C_CARD_ALT, "#263248", C_MUTED)
            self.root.after(20, self._render_preview_frame)
        else:
            self._stop_playback()
            self.video_view.pack_forget()
            self.result_view.pack(fill=tk.BOTH, expand=True)
            self.tab_video_btn.set_colors(C_CARD_ALT, "#263248", C_MUTED)
            self.tab_result_btn.set_colors("#102b22", "#164234", C_ACCENT)
            self.root.after(20, self._render_result_canvas)

    def _set_step_state(self, step: int, state: str) -> None:
        palette = {
            "idle": (C_CARD_ALT, C_MUTED),
            "active": (C_BLUE_DARK, C_BLUE),
            "done": ("#0d3326", "#34d399"),
            "error": ("#3f171c", "#f87171"),
            "warn": ("#3b2a0b", "#fbbf24"),
        }
        bg, fg = palette.get(state, palette["idle"])
        lbl = self.step_pills.get(step)
        if lbl is not None:
            lbl.configure(bg=bg, fg=fg)

    def _log(self, msg: str, tag: str = "info") -> None:
        def _append() -> None:
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg + "\n", tag)
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        self.root.after(0, _append)

    # ------------------------------------------------------------------
    # Chọn file Video 
   
    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn video trận đấu cầu lông",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.video_var.set(path)
            self._load_video(Path(path))

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file trọng số model (.pth)",
            initialdir=str(ROOT_DIR / "outputs" / "model"),
            filetypes=[("PyTorch model", "*.pth *.pt"), ("All files", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def _browse_calib(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file Homography (.json)",
            initialdir=str(ROOT_DIR / "outputs" / "calibration"),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.calib_var.set(path)
            self._load_external_calib_preview()

    def _toggle_existing_calib(self) -> None:
        use_ext = self.use_existing_calib.get()
        state = tk.NORMAL if use_ext else tk.DISABLED
        self.calib_entry.configure(state=state)
        self.calib_btn.configure(state=state)
        if use_ext:
            self._load_external_calib_preview()
        else:
            self._ext_calib_data = None
            self._update_calib_banner()
            self._render_preview_frame()

    def _load_external_calib_preview(self) -> None:
        self._ext_calib_data = None
        if not self.use_existing_calib.get():
            return
        raw = self.calib_var.get().strip().strip('"')
        if raw:
            p = Path(raw)
            if p.exists() and p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if "H_court_m_to_img" in data and "H_img_to_court_m" in data:
                        self._ext_calib_data = data
                except Exception as exc:
                    self._log(f"[CẢNH BÁO] Không đọc được JSON: {exc}", "warn")
        self._update_calib_banner()
        self._render_preview_frame()

    def _load_video_from_entry(self) -> None:
        raw = self.video_var.get().strip().strip('"')
        if not raw:
            return
        p = Path(raw)
        if p != self.loaded_video_path and p.exists() and p.is_file():
            self._load_video(p)

    def _release_video(self) -> None:
        self._stop_playback()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _ensure_cap_open(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            return True
        if self.loaded_video_path is None or not self.loaded_video_path.exists():
            return False
        cap = cv2.VideoCapture(str(self.loaded_video_path))
        if not cap.isOpened():
            return False
        self.cap = cap
        return True

    def _load_video(self, video_path: Path) -> None:
        if not HAS_PREVIEW_LIBS:
            messagebox.showerror("Thiếu thư viện", "Cần cài đặt opencv-python, numpy và Pillow.")
            return
        if not video_path.exists():
            messagebox.showerror("Không tìm thấy video", f"File không tồn tại:\n{video_path}")
            return

        self._release_video()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            messagebox.showerror("Lỗi mở video", f"OpenCV không mở được video:\n{video_path}")
            return

        self.cap = cap
        self.loaded_video_path = video_path
        self.video_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.video_total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_duration = self.video_total_frames / self.video_fps

        # Reset dữ liệu calibrate cũ
        self.calib_points = []
        self.calib_frame_idx = None
        self.calib_frame_bgr = None
        self._calib_dirty = False
        self._loaded_calib_json_path = None
        self.start_var.set("0")
        self.end_var.set("")
        rec_stride = recommended_stride_for_fps(self.video_fps)
        self.stride_var.set(str(rec_stride))

        self.res_lbl.configure(
            text=f"{self.video_width}×{self.video_height} • {self.video_fps:.2f} fps • {fmt_time(self.video_duration)}"
        )

        # Kiểm tra xem video này đã có file calibration trong outputs/calibration/<run_name>.json chưa
        run_name = sanitize_name(video_path.stem)
        auto_calib_path = ROOT_DIR / "outputs" / "calibration" / f"{run_name}.json"
        init_frame = min(int(self.video_fps * 10.0), max(0, int(self.video_total_frames * 0.15)))
        loaded_auto = False

        if auto_calib_path.exists():
            try:
                cdata = json.loads(auto_calib_path.read_text(encoding="utf-8"))
                pts = cdata.get("src_points_px", [])
                cw = int(cdata.get("image_width", 0))
                ch = int(cdata.get("image_height", 0))
                if len(pts) == 4 and cw == self.video_width and ch == self.video_height:
                    self.calib_points = [[float(p[0]), float(p[1])] for p in pts]
                    cmode = cdata.get("click_mode", "doubles")
                    if cmode in ("doubles", "singles"):
                        self.mode_var.set(cmode)
                    saved_idx = int(cdata.get("frame_index", init_frame))
                    init_frame = max(0, min(saved_idx, self.video_total_frames - 1))
                    self.calib_frame_idx = init_frame
                    self._loaded_calib_json_path = auto_calib_path
                    self._calib_dirty = False
                    loaded_auto = True
            except Exception:
                loaded_auto = False

        self._switch_left_tab("video")
        self._seek_to_frame(init_frame)
        if loaded_auto and self._last_frame_bgr is not None:
            self.calib_frame_bgr = self._last_frame_bgr.copy()
            self._log(
                f"[AUTO-CALIB] Đã nạp sẵn 4 góc từ {auto_calib_path.name} (frame #{init_frame}). "
                "Bạn có thể kéo chỉnh góc hoặc bấm 'Chạy' luôn!",
                "ok",
            )
        else:
            self._log(
                f"[VIDEO] Đã nạp: {video_path.name} ({self.video_width}×{self.video_height}, "
                f"{self.video_fps:.2f} fps, {fmt_time(self.video_duration)})",
                "info",
            )
        self._log(
            f"[AUTO-STRIDE] Video {self.video_fps:.0f} fps -> tự đặt Stride = {rec_stride} "
            f"(~{rec_stride / max(self.video_fps, 1e-6):.2f}s/mẫu, mượt Live 1.0x & bắt gọn pha nhảy).",
            "dim",
        )

        self._update_calib_banner()
        self._draw_seek_bar()

    # ------------------------------------------------------------------
    # Tua & Phát video xem trước ở mục tùy chỉnh - bên trais
    
    def _seek_to_frame(self, frame_idx: int) -> None:
        if not self._ensure_cap_open():
            return
        frame_idx = max(0, min(int(frame_idx), self.video_total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        self.current_frame_idx = frame_idx
        self._last_frame_bgr = frame
        self._update_time_label()
        self._draw_seek_bar()
        self._render_preview_frame()

    def _schedule_seek(self, frame_idx: int) -> None:
        if self._seek_job is not None:
            self.root.after_cancel(self._seek_job)
        self._seek_job = self.root.after(15, lambda idx=frame_idx: self._exec_scheduled_seek(idx))

    def _exec_scheduled_seek(self, frame_idx: int) -> None:
        self._seek_job = None
        self._seek_to_frame(frame_idx)

    def _update_time_label(self) -> None:
        cur_sec = self.current_frame_idx / max(self.video_fps, 1e-6)
        self.time_lbl.configure(
            text=(
                f"{fmt_time(cur_sec)} / {fmt_time(self.video_duration)}   |   "
                f"Frame: {self.current_frame_idx:,} / {self.video_total_frames:,}"
            )
        )

    def _draw_seek_bar(self) -> None:
        c = self.seek_canvas
        w = max(20, c.winfo_width())
        h = max(16, c.winfo_height())
        c.delete("all")

        pad = 10
        bar_w = max(1, w - 2 * pad)
        cy = h // 2
        ratio = (
            self.current_frame_idx / float(max(1, self.video_total_frames - 1))
            if self.video_total_frames > 1
            else 0.0
        )
        ratio = max(0.0, min(1.0, ratio))
        knob_x = pad + int(round(ratio * bar_w))

        # Thanh nền
        c.create_line(pad, cy, w - pad, cy, fill="#243044", width=5, capstyle=tk.ROUND)
        # Phần đã chạy
        if knob_x > pad:
            c.create_line(pad, cy, knob_x, cy, fill=C_BLUE, width=5, capstyle=tk.ROUND)

        # Vạch đánh dấu khung Calibrate chuẩn (màu xanh ngọc)
        if self.calib_frame_idx is not None and self.video_total_frames > 1:
            cr = max(0.0, min(1.0, self.calib_frame_idx / float(self.video_total_frames - 1)))
            cx = pad + int(round(cr * bar_w))
            c.create_line(cx, 2, cx, h - 2, fill=C_ACCENT, width=2)

        # Núm kéo
        r = 7
        c.create_oval(knob_x - r, cy - r, knob_x + r, cy + r, fill="#ffffff", outline=C_BLUE, width=2)

    def _canvas_x_to_frame(self, x: int) -> int:
        w = max(20, self.seek_canvas.winfo_width())
        pad = 10
        bar_w = max(1, w - 2 * pad)
        ratio = max(0.0, min(1.0, (x - pad) / float(bar_w)))
        return int(round(ratio * max(0, self.video_total_frames - 1)))

    def _on_seek_press(self, event) -> None:
        if self.video_total_frames <= 0:
            return
        self._stop_playback()
        self._dragging_seek = True
        idx = self._canvas_x_to_frame(event.x)
        self.current_frame_idx = idx
        self._update_time_label()
        self._draw_seek_bar()
        self._seek_to_frame(idx)

    def _on_seek_drag(self, event) -> None:
        if not self._dragging_seek or self.video_total_frames <= 0:
            return
        idx = self._canvas_x_to_frame(event.x)
        self.current_frame_idx = idx
        self._update_time_label()
        self._draw_seek_bar()
        self._schedule_seek(idx)

    def _on_seek_release(self, event) -> None:
        if not self._dragging_seek:
            return
        self._dragging_seek = False
        idx = self._canvas_x_to_frame(event.x)
        self._seek_to_frame(idx)

    def _toggle_play(self) -> None:
        if self.loaded_video_path is None:
            return
        if self.is_playing:
            self._stop_playback()
        else:
            if not self._ensure_cap_open():
                return
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_idx)
            self.is_playing = True
            self.play_btn.configure(text="⏸ Dừng")
            self._play_step()

    def _stop_playback(self) -> None:
        self.is_playing = False
        if self._play_job is not None:
            self.root.after_cancel(self._play_job)
            self._play_job = None
        if hasattr(self, "play_btn"):
            self.play_btn.configure(text="▶ Phát")

    def _play_step(self) -> None:
        if not self.is_playing or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._stop_playback()
            return
        self.current_frame_idx = max(0, int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        self._last_frame_bgr = frame
        self._update_time_label()
        self._draw_seek_bar()
        self._render_preview_frame()
        delay_ms = max(15, int(round(1000.0 / max(self.video_fps, 1.0))))
        self._play_job = self.root.after(delay_ms, self._play_step)

    def _jump_video(self, delta: float, is_frame: bool) -> None:
        if self.loaded_video_path is None:
            return
        self._stop_playback()
        step = int(round(delta)) if is_frame else int(round(delta * self.video_fps))
        self._seek_to_frame(self.current_frame_idx + step)

    def _set_start_here(self) -> None:
        if self.loaded_video_path is None:
            return
        sec = round(self.current_frame_idx / max(self.video_fps, 1e-6), 1)
        self.start_var.set(f"{sec:.1f}")
        self._log(f"[THỜI GIAN] Đặt Start = {sec:.1f}s (frame #{self.current_frame_idx})", "dim")

    def _set_end_here(self) -> None:
        if self.loaded_video_path is None:
            return
        sec = round(self.current_frame_idx / max(self.video_fps, 1e-6), 1)
        self.end_var.set(f"{sec:.1f}")
        self._log(f"[THỜI GIAN] Đặt End = {sec:.1f}s (frame #{self.current_frame_idx})", "dim")

    def _apply_duration_preset(self, seconds: int | None) -> None:
        if seconds is None:
            self.end_var.set("")
            return
        try:
            st = float(self.start_var.get().strip() or "0")
        except ValueError:
            st = 0.0
        end_val = st + seconds
        if self.video_duration > 0:
            end_val = min(end_val, round(self.video_duration, 1))
        self.end_var.set(f"{end_val:.1f}")

    # ------------------------------------------------------------------
    # Calibrate 4 góc trực tiếp trên Canvas Video 
   
    def _canvas_to_video_xy(self, cx: int, cy: int) -> tuple[float, float] | None:
        d = self._disp_info
        ox, oy, dw, dh, vw, vh = d["ox"], d["oy"], d["dw"], d["dh"], d["vw"], d["vh"]
        if dw <= 1 or dh <= 1 or vw <= 1 or vh <= 1:
            return None
        if not (ox <= cx <= ox + dw and oy <= cy <= oy + dh):
            return None
        vx = (cx - ox) * (vw / float(dw))
        vy = (cy - oy) * (vh / float(dh))
        vx = max(0.0, min(vx, vw - 1.0))
        vy = max(0.0, min(vy, vh - 1.0))
        return vx, vy

    def _video_to_disp_xy(self, vx: float, vy: float) -> tuple[float, float]:
        d = self._disp_info
        return vx * (d["dw"] / float(max(1, d["vw"]))), vy * (d["dh"] / float(max(1, d["vh"])))

    def _find_nearest_corner(self, cx: int, cy: int, radius_px: float = 14.0) -> int | None:
        if self.use_existing_calib.get() or not self.calib_points:
            return None
        d = self._disp_info
        best_idx = None
        best_dist = radius_px
        for i, (vx, vy) in enumerate(self.calib_points):
            dx, dy = self._video_to_disp_xy(vx, vy)
            px = d["ox"] + dx
            py = d["oy"] + dy
            dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            if dist <= best_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    def _on_canvas_left_down(self, event) -> None:
        if self._last_frame_bgr is None or self.use_existing_calib.get():
            return
        pt = self._canvas_to_video_xy(event.x, event.y)
        if pt is None:
            return

        # Nếu nhấn gần 1 góc đã chọn -> bắt đầu kéo tinh chỉnh góc đó
        hit = self._find_nearest_corner(event.x, event.y, radius_px=15.0)
        if hit is not None:
            self._stop_playback()
            self._dragging_corner_idx = hit
            self._hover_canvas_xy = (event.x, event.y)
            self._render_preview_frame()
            return

        # Nếu chưa đủ 4 góc -> thêm góc mới
        if len(self.calib_points) < 4:
            self._stop_playback()
            self.calib_points.append([round(pt[0], 2), round(pt[1], 2)])
            self.calib_frame_idx = self.current_frame_idx
            self.calib_frame_bgr = self._last_frame_bgr.copy()
            self._calib_dirty = True
            idx = len(self.calib_points) - 1
            self._log(
                f"  + Chọn góc {CORNER_PROMPTS[idx]}: ({pt[0]:.1f}, {pt[1]:.1f}) [frame #{self.calib_frame_idx}]",
                "dim",
            )
            self._update_calib_banner()
            self._draw_seek_bar()
            self._render_preview_frame()

    def _on_canvas_left_drag(self, event) -> None:
        if self._dragging_corner_idx is None or self._last_frame_bgr is None:
            return
        pt = self._canvas_to_video_xy(event.x, event.y)
        if pt is None:
            return
        self.calib_points[self._dragging_corner_idx] = [round(pt[0], 2), round(pt[1], 2)]
        self.calib_frame_idx = self.current_frame_idx
        self.calib_frame_bgr = self._last_frame_bgr.copy()
        self._calib_dirty = True
        self._hover_canvas_xy = (event.x, event.y)
        self._update_calib_banner()
        self._schedule_loupe_redraw()

    def _on_canvas_left_up(self, _event) -> None:
        if self._dragging_corner_idx is not None:
            idx = self._dragging_corner_idx
            p = self.calib_points[idx]
            self._dragging_corner_idx = None
            self._log(f"  ~ Tinh chỉnh góc {idx + 1}: ({p[0]:.1f}, {p[1]:.1f})", "dim")
            self._draw_seek_bar()
            self._render_preview_frame()

    def _on_canvas_right_click(self, _event) -> None:
        if not self.use_existing_calib.get():
            self._undo_corner()

    def _on_canvas_motion(self, event) -> None:
        if self._last_frame_bgr is None or self.use_existing_calib.get():
            return
        hit = self._find_nearest_corner(event.x, event.y, radius_px=15.0)
        self.preview_canvas.configure(cursor="fleur" if hit is not None else "crosshair")

        # Chỉ vẽ kính lúp 4x khi đang chấm (< 4 góc) hoặc đang kéo góc
        need_loupe = (len(self.calib_points) < 4) or (self._dragging_corner_idx is not None)
        if need_loupe:
            self._hover_canvas_xy = (event.x, event.y)
            self._schedule_loupe_redraw()
        elif self._hover_canvas_xy is not None:
            self._hover_canvas_xy = None
            self._render_preview_frame()

    def _on_canvas_leave(self, _event) -> None:
        if self._hover_canvas_xy is not None:
            self._hover_canvas_xy = None
            self._render_preview_frame()

    def _schedule_loupe_redraw(self) -> None:
        if self._loupe_job is not None:
            return
        self._loupe_job = self.root.after(22, self._exec_loupe_redraw)

    def _exec_loupe_redraw(self) -> None:
        self._loupe_job = None
        self._render_preview_frame()

    def _undo_corner(self) -> None:
        if not self.calib_points:
            return
        removed = self.calib_points.pop()
        self._calib_dirty = True
        self._log(f"  - Hoàn tác góc ({removed[0]:.1f}, {removed[1]:.1f})", "dim")
        self._update_calib_banner()
        self._render_preview_frame()

    def _reset_corners(self) -> None:
        self.calib_points.clear()
        self.calib_frame_idx = None
        self.calib_frame_bgr = None
        self._calib_dirty = True
        self._loaded_calib_json_path = None
        self._update_calib_banner()
        self._draw_seek_bar()
        self._render_preview_frame()

    def _pin_current_ref_frame(self) -> None:
        if self._last_frame_bgr is None:
            return
        self.calib_frame_idx = self.current_frame_idx
        self.calib_frame_bgr = self._last_frame_bgr.copy()
        self._calib_dirty = True
        self._log(
            f"[CALIB] Đã ghim khung chuẩn lọc góc sân tại frame #{self.calib_frame_idx} "
            f"({fmt_time(self.calib_frame_idx / max(self.video_fps, 1e-6))})",
            "ok",
        )
        self._update_calib_banner()
        self._draw_seek_bar()

    def _on_mode_changed(self, _e=None) -> None:
        if self.calib_points:
            self._calib_dirty = True
        self._update_calib_banner()
        self._render_preview_frame()

    def _compute_homography_from_points(self) -> tuple["np.ndarray | None", "np.ndarray | None", list[str]]:
        if len(self.calib_points) != 4:
            return None, None, []
        src_arr = np.array(self.calib_points, dtype=np.float32)
        dst_arr = _get_target_corners_m(self.mode_var.get())
        warnings = _validate_quad(src_arr)
        try:
            h_img_to_court = cv2.getPerspectiveTransform(src_arr, dst_arr)
            h_court_to_img = np.linalg.inv(h_img_to_court)
            if not (np.isfinite(h_img_to_court).all() and np.isfinite(h_court_to_img).all()):
                warnings.append("Ma trận Homography không hợp lệ — hãy chọn lại 4 góc.")
                return None, None, warnings
            return h_img_to_court, h_court_to_img, warnings
        except np.linalg.LinAlgError:
            warnings.append("Không tính được Homography khả nghịch — hãy chọn lại 4 góc.")
            return None, None, warnings

    def _update_calib_banner(self) -> None:
        if self.loaded_video_path is None:
            self.guide_banner.configure(
                text="Chọn file video bên phải để bắt đầu tua & chấm 4 góc sân cầu lông.",
                bg="#101827",
                fg=C_BLUE,
            )
            self.calib_badge_lbl.configure(text="Chưa mở video", bg=C_CARD_ALT, fg=C_MUTED)
            return

        if self.use_existing_calib.get():
            if self._ext_calib_data is not None:
                name = Path(self.calib_var.get().strip().strip('"')).name
                self.guide_banner.configure(
                    text=f"✓ Đang dùng sẵn file Homography: {name}  —  Kiểm tra vạch sân khớp rồi bấm 'Chạy'.",
                    bg="#0d2638",
                    fg=C_BLUE,
                )
                self.calib_badge_lbl.configure(text="JSON sẵn sàng", bg=C_BLUE_DARK, fg=C_BLUE)
            else:
                self.guide_banner.configure(
                    text="Hãy chọn file Homography (.json) hợp lệ ở mục 1 bên phải (hoặc bỏ tick để chấm 4 góc).",
                    bg="#332309",
                    fg=C_AMBER,
                )
                self.calib_badge_lbl.configure(text="Chưa chọn JSON", bg="#3b2a0b", fg=C_AMBER)
            return

        n = len(self.calib_points)
        mode_txt = "SÂN ĐÔI (4 góc ngoài)" if self.mode_var.get() == "doubles" else "SÂN ĐƠN (4 góc biên dọc trong)"
        if n < 4:
            self.guide_banner.configure(
                text=f"[{mode_txt}] Click {CORNER_PROMPTS[n]} trên video   |   Chuột phải: Hoàn tác",
                bg="#101827",
                fg=C_BLUE,
            )
            self.calib_badge_lbl.configure(text=f"Calibrate: {n}/4 góc", bg="#3b2a0b", fg=C_AMBER)
            return

        h_i2c, _, warnings = self._compute_homography_from_points()
        ref_str = f"Frame #{self.calib_frame_idx:,}" if self.calib_frame_idx is not None else "Frame hiện tại"
        if warnings or h_i2c is None:
            warn_msg = warnings[0] if warnings else "Lỗi tính Homography."
            self.guide_banner.configure(
                text=f"⚠ {warn_msg}  (Kéo các chấm đỏ hoặc bấm 'Chọn lại 4 góc')",
                bg="#3b1919",
                fg="#fca5a5",
            )
            self.calib_badge_lbl.configure(text="Cần chỉnh 4 góc", bg="#3f171c", fg="#f87171")
        else:
            self.guide_banner.configure(
                text=f"✓ Đã khớp 4 góc ({mode_txt} • {ref_str}) — Kéo chấm đỏ để chỉnh mịn hoặc bấm 'Chạy'!",
                bg="#0d2e22",
                fg="#34d399",
            )
            self.calib_badge_lbl.configure(text="✓ Sẵn sàng 4/4 góc", bg="#0d3326", fg="#34d399")

    # ------------------------------------------------------------------
    # Vẽ khung Video + Lưới BWF + 4 góc + Kính lúp 4x
    
    def _on_preview_resize(self, _event) -> None:
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(45, self._exec_preview_resize)

    def _exec_preview_resize(self) -> None:
        self._resize_job = None
        self._render_preview_frame()

    def _render_preview_frame(self) -> None:
        if not HAS_PREVIEW_LIBS or self.active_left_tab != "video":
            return
        c = self.preview_canvas
        cw = max(10, c.winfo_width())
        ch = max(10, c.winfo_height())

        if self._last_frame_bgr is None:
            c.delete("all")
            c.create_text(
                cw // 2,
                ch // 2 - 10,
                text="Chưa có video nào được mở",
                fill=C_MUTED,
                font=("Segoe UI", 12, "bold"),
            )
            c.create_text(
                cw // 2,
                ch // 2 + 16,
                text="Bấm 'Chọn...' ở mục Video bên phải để nạp trận cầu lông và chấm 4 góc sân",
                fill="#64748b",
                font=("Segoe UI", 9),
            )
            return

        frame = self._last_frame_bgr
        vh, vw = frame.shape[:2]
        scale = min(cw / float(vw), ch / float(vh))
        dw = max(1, int(round(vw * scale)))
        dh = max(1, int(round(vh * scale)))
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self._disp_info = {"ox": ox, "oy": oy, "dw": dw, "dh": dh, "vw": vw, "vh": vh}

        disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)

        # 1. Vẽ lưới BWF chiếu ngược
        if self.use_existing_calib.get():
            if self._ext_calib_data is not None:
                try:
                    h_c2i = np.array(self._ext_calib_data["H_court_m_to_img"], dtype=np.float64)
                    cal_w = float(self._ext_calib_data.get("image_width", vw))
                    cal_h = float(self._ext_calib_data.get("image_height", vh))
                    disp = _draw_court_overlay(disp, h_c2i, dw / max(1.0, cal_w), dh / max(1.0, cal_h))
                except Exception:
                    pass
        else:
            sx = dw / float(vw)
            sy = dh / float(vh)
            if len(self.calib_points) == 4:
                _, h_c2i, _ = self._compute_homography_from_points()
                if h_c2i is not None:
                    disp = _draw_court_overlay(disp, h_c2i, sx, sy)

            # 2. Vẽ các đỉnh góc 1..4 và đa giác nối
            pts_disp: list[tuple[int, int]] = []
            for i, (vx, vy) in enumerate(self.calib_points):
                px = int(round(vx * sx))
                py = int(round(vy * sy))
                pts_disp.append((px, py))

            for i in range(1, len(pts_disp)):
                cv2.line(disp, pts_disp[i - 1], pts_disp[i], (0, 185, 255), 1, cv2.LINE_AA)
            if len(pts_disp) == 4:
                cv2.line(disp, pts_disp[3], pts_disp[0], (0, 185, 255), 1, cv2.LINE_AA)

            for i, (px, py) in enumerate(pts_disp):
                is_drag = self._dragging_corner_idx == i
                cv2.circle(disp, (px, py), 8 if is_drag else 5, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(disp, (px, py), 11 if is_drag else 8, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(
                    disp,
                    str(i + 1),
                    (px + 10, max(16, py - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Kính lúp phóng to 4x quanh con trỏ khi đang chấm hoặc kéo góc
            if self._hover_canvas_xy is not None and (
                len(self.calib_points) < 4 or self._dragging_corner_idx is not None
            ):
                hx, hy = self._hover_canvas_xy
                pt_v = self._canvas_to_video_xy(hx, hy)
                if pt_v is not None:
                    loupe_sz = min(156, max(100, min(dw, dh) // 3))
                    _draw_loupe(
                        disp,
                        frame,
                        pt_v,
                        (int(hx - ox), int(hy - oy)),
                        zoom=4.0,
                        size=loupe_sz,
                    )

        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        self._preview_photo = ImageTk.PhotoImage(img_pil)
        c.delete("all")
        c.create_image(ox, oy, anchor=tk.NW, image=self._preview_photo)

    # ------------------------------------------------------------------
    # Xem kết quả Heatmap ngay trong giao diện
    
    def _load_results_into_gallery(
        self,
        heatmap_dir: Path,
        calib_dir: Path,
        calib_stem: str | None = None,
    ) -> None:
        self.last_heatmap_dir = heatmap_dir
        self.last_output_dir = heatmap_dir
        topdown_per_video = (calib_dir / f"{calib_stem}_topdown.jpg") if calib_stem else None
        topdown_path = (
            topdown_per_video
            if (topdown_per_video is not None and topdown_per_video.exists())
            else (calib_dir / "calibration_topdown.jpg")
        )
        self.result_files = {
            "combined": heatmap_dir / "heatmap_combined.png",
            "near": heatmap_dir / "heatmap_vdv_gan.png",
            "far": heatmap_dir / "heatmap_vdv_xa.png",
            "scatter": heatmap_dir / "scatter_positions.png",
            "stats": heatmap_dir / "thong_ke_tong_hop.png",
            "topdown": topdown_path,
        }

        # Đọc heatmap_stats.json để hiện số liệu thống kê đầy đủ
        stats_path = heatmap_dir / "heatmap_stats.json"
        if stats_path.exists():
            try:
                st = json.loads(stats_path.read_text(encoding="utf-8"))
                ng = st.get("vdv_gan", {})
                fa = st.get("vdv_xa", {})
                nz = ng.get("zones", {})
                fz = fa.get("zones", {})
                dur = float(st.get("valid_duration_sec", 0.0))
                win_m = float(st.get("window_duration_min", 0.0))
                ng_top = max(nz.get("grid_3x3_pct", {"-": 0}).items(), key=lambda kv: kv[1])[0]
                fa_top = max(fz.get("grid_3x3_pct", {"-": 0}).items(), key=lambda kv: kv[1])[0]
                txt = (
                    f"Cửa sổ: {win_m:.2f} phút  |  Bóng sống: {dur:.1f}s  |  Thư mục: {heatmap_dir}\n"
                    f"VĐV Gần: n={ng.get('samples', 0)} | {ng.get('total_distance_m', 0):.1f}m | "
                    f"TB {ng.get('avg_speed_mps', 0):.2f} / P95 {ng.get('p95_speed_mps', 0):.2f} m/s | "
                    f"Trong sân {nz.get('in_singles_pct', 0):.1f}% | Ô chính: {ng_top} | Nhảy neo: {ng.get('jump_corrected_samples', 0)}\n"
                    f"VĐV Xa : n={fa.get('samples', 0)} | {fa.get('total_distance_m', 0):.1f}m | "
                    f"TB {fa.get('avg_speed_mps', 0):.2f} / P95 {fa.get('p95_speed_mps', 0):.2f} m/s | "
                    f"Trong sân {fz.get('in_singles_pct', 0):.1f}% | Ô chính: {fa_top} | Nhảy neo: {fa.get('jump_corrected_samples', 0)}"
                )
                self.result_stats_lbl.configure(text=txt, fg=C_TEXT)
            except Exception:
                self.result_stats_lbl.configure(text=f"Đã xuất kết quả vào: {heatmap_dir}", fg=C_TEXT)
        else:
            self.result_stats_lbl.configure(text=f"Đã xuất kết quả vào: {heatmap_dir}", fg=C_TEXT)

        self._switch_left_tab("result")
        self._show_result_image("combined")

    def _show_result_image(self, key: str) -> None:
        self.active_result_key = key
        for k, btn in self.result_tab_btns.items():
            if k == key:
                btn.set_colors(C_BLUE_DARK, "#124066", C_BLUE)
            else:
                btn.set_colors(C_CARD_ALT, "#263248", C_TEXT)
        self._render_result_canvas()

    def _render_result_canvas(self) -> None:
        if not HAS_PREVIEW_LIBS or self.active_left_tab != "result":
            return
        c = self.result_canvas
        cw = max(10, c.winfo_width())
        ch = max(10, c.winfo_height())
        c.delete("all")

        p = self.result_files.get(self.active_result_key)
        if p is None or not p.exists():
            c.create_text(
                cw // 2,
                ch // 2,
                text="Chưa có ảnh kết quả Heatmap. Hãy bấm 'Chạy' để tạo.",
                fill=C_MUTED,
                font=("Segoe UI", 11),
            )
            return

        try:
            pil = Image.open(p)
            iw, ih = pil.size
            scale = min((cw - 12) / float(max(1, iw)), (ch - 12) / float(max(1, ih)))
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
            self._result_photo = ImageTk.PhotoImage(pil)
            c.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self._result_photo)
        except Exception as exc:
            c.create_text(cw // 2, ch // 2, text=f"Không hiển thị được ảnh: {exc}", fill=C_RED)

    def _open_heatmap_outputs(self) -> None:
        target = self.last_heatmap_dir if (self.last_heatmap_dir and self.last_heatmap_dir.exists()) else (ROOT_DIR / "outputs")
        open_folder(target)

    def _open_stats_txt(self) -> None:
        if self.last_heatmap_dir is None:
            messagebox.showinfo("Chưa có thống kê", "Hãy bấm 'Chạy' để tạo file thống kê trước.")
            return
        txt_p = self.last_heatmap_dir / "thong_ke_toa_do.txt"
        if not txt_p.exists():
            messagebox.showinfo("Chưa có file TXT", f"Chưa tìm thấy:\n{txt_p}")
            return
        if sys.platform.startswith("win"):
            os.startfile(str(txt_p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(txt_p)])
        else:
            subprocess.Popen(["xdg-open", str(txt_p)])

    # ------------------------------------------------------------------
    # Bước 1 tích hợp: Lưu Homography .json + Ảnh kiểm tra + Ảnh ref sạch
    
    def save_calibration_files(
        self,
        video_path: Path,
        calib_json_path: Path,
        ref_img_path: Path,
    ) -> tuple[bool, str]:
        """Lưu homography.json chuẩn calibrate.py cùng ảnh overlay/topdown và ảnh tham chiếu sạch."""
        if len(self.calib_points) != 4:
            return False, "Chưa chọn đủ 4 góc sân."
        h_img_to_court, h_court_to_img, warnings = self._compute_homography_from_points()
        if h_img_to_court is None or h_court_to_img is None:
            return False, warnings[0] if warnings else "Không tính được ma trận Homography hợp lệ."

        ref_frame = self.calib_frame_bgr if self.calib_frame_bgr is not None else self._last_frame_bgr
        if ref_frame is None:
            return False, "Không có khung hình tham chiếu để lưu hiệu chuẩn."

        orig_h, orig_w = ref_frame.shape[:2]
        used_idx = self.calib_frame_idx if self.calib_frame_idx is not None else self.current_frame_idx
        mode = self.mode_var.get()
        dst_pts_m = _get_target_corners_m(mode)

        out_dir = calib_json_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "source": str(video_path),
            "frame_index": int(used_idx),
            "image_width": int(orig_w),
            "image_height": int(orig_h),
            "click_mode": mode,
            "court_dimensions_m": _court_dims_dict(),
            "src_points_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.calib_points],
            "dst_points_m": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in dst_pts_m],
            "H_img_to_court_m": h_img_to_court.tolist(),
            "H_court_m_to_img": h_court_to_img.tolist(),
        }
        calib_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # Lưu ảnh tham chiếu sạch cho bộ lọc góc sân 3 lớp của process_video.py
        _save_image_unicode(ref_img_path, ref_frame, quality=94)

        # Lưu ảnh kiểm tra chiếu ngược & top-down (đồng bộ schema calibrate.py)
        overlay_img = _draw_court_overlay(ref_frame, h_court_to_img, 1.0, 1.0)
        for i, (vx, vy) in enumerate(self.calib_points):
            cv2.circle(overlay_img, (int(round(vx)), int(round(vy))), 7, (0, 0, 255), -1)
            cv2.putText(
                overlay_img,
                str(i + 1),
                (int(round(vx)) + 10, int(round(vy)) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        stem = calib_json_path.stem
        _save_image_unicode(out_dir / f"{stem}_overlay.jpg", overlay_img)
        _save_image_unicode(out_dir / "calibration_overlay.jpg", overlay_img)

        topdown_img = _render_topdown(ref_frame, h_img_to_court)
        _save_image_unicode(out_dir / f"{stem}_topdown.jpg", topdown_img)
        _save_image_unicode(out_dir / "calibration_topdown.jpg", topdown_img)

        self._calib_dirty = False
        self._loaded_calib_json_path = calib_json_path
        return True, str(calib_json_path)

    # ------------------------------------------------------------------
    # Thực thi Pipeline liên hoàn(Gộp các bước): Calibrate -> Process -> Tự auto xuất Heatmap cuối cùng
    
    def _validate_and_build_plan(self) -> dict | None:
        raw_video = self.video_var.get().strip().strip('"')
        raw_model = self.model_var.get().strip().strip('"')

        if not raw_video:
            messagebox.showwarning("Thiếu Video", "Vui lòng chọn file video trận cầu lông trước.")
            return None
        video_path = Path(raw_video)
        if not video_path.exists():
            messagebox.showerror("Không tìm thấy Video", f"File video không tồn tại:\n{video_path}")
            return None

        if not raw_model:
            messagebox.showwarning("Thiếu Model", "Vui lòng chọn file trọng số model (.pth).")
            return None
        model_path = Path(raw_model)
        if not model_path.exists():
            messagebox.showerror("Không tìm thấy Model", f"File model không tồn tại:\n{model_path}")
            return None

        # Kiểm tra hiệu chuẩn
        use_ext = self.use_existing_calib.get()
        if use_ext:
            raw_calib = self.calib_var.get().strip().strip('"')
            if not raw_calib or not Path(raw_calib).exists():
                messagebox.showerror("Thiếu file JSON", "Vui lòng chọn file Homography (.json) hợp lệ.")
                return None
            calib_json_path = Path(raw_calib)
        else:
            if len(self.calib_points) < 4:
                self._switch_left_tab("video")
                messagebox.showwarning(
                    "Chưa chấm đủ 4 góc sân",
                    f"Hiện mới chọn {len(self.calib_points)}/4 góc sân.\n\n"
                    "Hãy tua video đến khung hình thấy rõ toàn sân, sau đó click trực tiếp 4 góc theo thứ tự:\n"
                    "  1. Xa - Trái (TL)\n"
                    "  2. Xa - Phải (TR)\n"
                    "  3. Gần - Phải (BR)\n"
                    "  4. Gần - Trái (BL)\n\n"
                    "(Hoặc tick 'Dùng sẵn file Homography (.json) ngoài' ở mục 1.)",
                )
                return None
            _, _, quad_warns = self._compute_homography_from_points()
            if quad_warns:
                ok_go = messagebox.askyesno(
                    "Cảnh báo thứ tự 4 góc sân",
                    f"{quad_warns[0]}\n\nBạn vẫn muốn tiếp tục chạy hay dừng lại để chỉnh 4 góc?",
                )
                if not ok_go:
                    return None
            run_name_tmp = sanitize_name(video_path.stem)
            calib_json_path = ROOT_DIR / "outputs" / "calibration" / f"{run_name_tmp}.json"

        # Kiểm tra tham số số học
        try:
            start_sec = float(self.start_var.get().strip() or "0")
            if start_sec < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Tham số sai", "Start (s) phải là số >= 0.")
            return None

        end_raw = self.end_var.get().strip()
        end_sec: float | None = None
        if end_raw:
            try:
                end_sec = float(end_raw)
                if end_sec <= start_sec:
                    messagebox.showerror("Tham số sai", "End (s) phải lớn hơn Start (s).")
                    return None
            except ValueError:
                messagebox.showerror("Tham số sai", "End (s) phải là số hợp lệ hoặc để trống.")
                return None

        try:
            stride = int(self.stride_var.get().strip() or "6")
            if stride < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Tham số sai", "Stride phải là số nguyên >= 1.")
            return None

        try:
            score_thr = float(self.score_thr_var.get().strip() or "0.32")
            if not (0.05 <= score_thr <= 0.99):
                raise ValueError
        except ValueError:
            messagebox.showerror("Tham số sai", "Score phải nằm trong khoảng 0.05 .. 0.99.")
            return None

        run_name = sanitize_name(video_path.stem)
        outputs_root = ROOT_DIR / "outputs"
        ref_img_path = outputs_root / "calibration" / f"{run_name}_ref.jpg"
        csv_path = outputs_root / "positions" / f"{run_name}.csv"
        heatmap_dir = outputs_root / "heatmaps" / run_name
        preview_video_path = outputs_root / "preview" / f"{run_name}_preview.mp4"

        return {
            "run_name": run_name,
            "video_path": video_path,
            "model_path": model_path,
            "use_ext_calib": use_ext,
            "calib_json_path": calib_json_path,
            "ref_img_path": ref_img_path,
            "csv_path": csv_path,
            "heatmap_dir": heatmap_dir,
            "preview_video_path": preview_video_path,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "stride": stride,
            "score_thr": score_thr,
            "colormap": self.cmap_var.get(),
            "live_view": self.live_view_var.get(),
            "save_video": self.save_video_var.get(),
            "disable_filter": self.disable_filter_var.get(),
        }

    def build_process_cmd(self, plan: dict, ref_img_exists: bool) -> list[str]:
        cmd = [
            sys.executable,
            str(ROOT_DIR / "process_video.py"),
            "--video",
            str(plan["video_path"]),
            "--model",
            str(plan["model_path"]),
            "--calib",
            str(plan["calib_json_path"]),
            "--output_csv",
            str(plan["csv_path"]),
            "--stride",
            str(plan["stride"]),
            "--score_thr",
            f"{plan['score_thr']:.2f}",
            "--colormap",
            plan["colormap"],
            "--start_sec",
            f"{plan['start_sec']:.2f}",
        ]
        if plan["end_sec"] is not None:
            cmd.extend(["--end_sec", f"{plan['end_sec']:.2f}"])
        if ref_img_exists and not plan["use_ext_calib"]:
            cmd.extend(["--ref_image", str(plan["ref_img_path"])])
        if not plan["live_view"]:
            cmd.append("--no_show")
        if plan["save_video"]:
            cmd.extend(["--save_video", str(plan["preview_video_path"])])
        if plan["disable_filter"]:
            cmd.append("--disable_view_filter")
        return cmd

    def build_heatmap_cmd(self, plan: dict) -> list[str]:
        return [
            sys.executable,
            str(ROOT_DIR / "heatmap.py"),
            "--csv",
            str(plan["csv_path"]),
            "--calib",
            str(plan["calib_json_path"]),
            "--output_dir",
            str(plan["heatmap_dir"]),
            "--colormap",
            plan["colormap"],
        ]

    def _start_pipeline(self) -> None:
        if self.running:
            return
        plan = self._validate_and_build_plan()
        if plan is None:
            return

        # Bước 1: Thực hiện lưu Calibration ngay trên main thread (rất nhanh < 0.1s) trước khi đóng VideoCapture
        for s in (1, 2, 3):
            self._set_step_state(s, "idle")

        self._set_step_state(1, "active")
        self._log("\n" + "=" * 54, "dim")
        self._log("=== BƯỚC 1/3: HIỆU CHUẨN HOMOGRAPHY 4 GÓC ===", "step")

        ref_img_exists = False
        if plan["use_ext_calib"]:
            self._log(f"[OK] Dùng sẵn file hiệu chuẩn: {plan['calib_json_path']}", "ok")
        else:
            # Nếu file cũ đã tồn tại và user chưa sửa gì -> chỉ cần đảm bảo có ref_img sạch
            need_save = (
                self._calib_dirty
                or (not plan["calib_json_path"].exists())
                or (self._loaded_calib_json_path != plan["calib_json_path"])
            )
            if need_save:
                ok, info = self.save_calibration_files(
                    plan["video_path"], plan["calib_json_path"], plan["ref_img_path"]
                )
                if not ok:
                    self._set_step_state(1, "error")
                    self._log(f"[LỖI CALIBRATE] {info}", "err")
                    messagebox.showerror("Lỗi Calibrate", info)
                    return
                self._log(f"[OK] Đã lưu Homography: {plan['calib_json_path']}", "ok")
                self._log(f"     Ảnh kiểm tra: {plan['calib_json_path'].parent / 'calibration_overlay.jpg'}", "dim")
                ref_img_exists = plan["ref_img_path"].exists()
            else:
                if (not plan["ref_img_path"].exists()) and (self.calib_frame_bgr is not None):
                    _save_image_unicode(plan["ref_img_path"], self.calib_frame_bgr, quality=94)
                ref_img_exists = plan["ref_img_path"].exists()
                self._log(f"[OK] Dùng 4 góc đã nạp từ: {plan['calib_json_path']}", "ok")

        self._set_step_state(1, "done")

        # Giải phóng handle VideoCapture của preview trước khi gọi process_video.py
        self._release_video()

        self.running = True
        self.stop_requested = False
        self.run_btn.configure(state=tk.DISABLED, text="Đang chạy...")
        self.stop_btn.configure(state=tk.NORMAL)

        t = threading.Thread(target=self._run_worker, args=(plan, ref_img_exists), daemon=True)
        t.start()

    def _run_subprocess(self, cmd: list[str]) -> int:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

        creationflags = 0
        if sys.platform.startswith("win") and hasattr(subprocess, "CREATE_NO_WINDOW"):
            # Không hiện cửa sổ cmd đen phụ (cửa sổ OpenCV GUI vẫn hiện bình thường!)
            creationflags = subprocess.CREATE_NO_WINDOW

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )
        self.current_proc = proc
        if proc.stdout is not None:
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                if not txt:
                    continue
                low = txt.lower()
                if "[lỗi]" in low or "[loi]" in low or "traceback" in low or "error:" in low:
                    tag = "err"
                elif "[cảnh báo]" in low or "warning" in low:
                    tag = "warn"
                elif "[done]" in low or "[hoàn tất]" in low:
                    tag = "ok"
                else:
                    tag = "info"
                self._log(txt, tag)
        rc = proc.wait()
        self.current_proc = None
        return rc

    def _run_worker(self, plan: dict, ref_img_exists: bool) -> None:
        try:
            # --- BƯỚC 2/3: PROCESS VIDEO ---
            self.root.after(0, lambda: self._set_step_state(2, "active"))
            self._log("\n=== BƯỚC 2/3: NHẬN DIỆN VĐV & TRÍCH XUẤT TỌA ĐỘ ===", "step")
            if plan["live_view"]:
                self._log(
                    "[INFO] Đang mở cửa sổ Live 0-Lag (SPACE: dừng, A/D: ±5s, J/L: ±30s, Q: xong & xuất Heatmap)...",
                    "info",
                )
            else:
                self._log("[INFO] Đang chạy ngầm tốc độ cao (--no_show)...", "info")

            proc_cmd = self.build_process_cmd(plan, ref_img_exists)
            rc_proc = self._run_subprocess(proc_cmd)

            if self.stop_requested:
                self.root.after(0, lambda: self._set_step_state(2, "warn"))
                self._log("\n[ĐÃ DỪNG] Bạn đã hủy quá trình xử lý.", "warn")
                return

            if rc_proc != 0:
                self.root.after(0, lambda: self._set_step_state(2, "error"))
                self._log(f"\n[LỖI] process_video.py kết thúc với mã lỗi {rc_proc}.", "err")
                return

            self.root.after(0, lambda: self._set_step_state(2, "done"))

            # Kiểm tra dữ liệu CSV trước khi vẽ Heatmap
            total_rows, valid_rows = count_valid_csv_rows(plan["csv_path"])
            if valid_rows == 0:
                self.root.after(0, lambda: self._set_step_state(3, "warn"))
                self._log(
                    f"\n[CẢNH BÁO] File CSV ({total_rows} dòng) chưa có tọa độ VĐV hợp lệ nào để vẽ Heatmap.\n"
                    "  -> Hãy để video chạy qua đoạn có 2 VĐV trên sân rồi mới nhấn Q (hoặc chỉnh Start tới đoạn vào trận).",
                    "warn",
                )
                return

            # --- BƯỚC 3/3: TỰ ĐỘNG XUẤT HEATMAP RA OUTPUTS ---
            self.root.after(0, lambda: self._set_step_state(3, "active"))
            self._log(f"\n=== BƯỚC 3/3: TỰ ĐỘNG XUẤT HEATMAP ({valid_rows} mẫu hợp lệ) ===", "step")

            hm_cmd = self.build_heatmap_cmd(plan)
            rc_hm = self._run_subprocess(hm_cmd)

            if self.stop_requested:
                self.root.after(0, lambda: self._set_step_state(3, "warn"))
                self._log("\n[ĐÃ DỪNG] Đã hủy bước xuất Heatmap.", "warn")
                return

            if rc_hm != 0:
                self.root.after(0, lambda: self._set_step_state(3, "error"))
                self._log(f"\n[LỖI] heatmap.py kết thúc với mã lỗi {rc_hm}.", "err")
                return

            self.root.after(0, lambda: self._set_step_state(3, "done"))
            self._log("\n[HOÀN TẤT TOÀN BỘ] Đã lưu đầy đủ Heatmap & Thống kê vào outputs/:", "ok")
            self._log(f"  • Calibration: {plan['calib_json_path']}", "ok")
            self._log(f"  • Tọa độ CSV:  {plan['csv_path']}", "ok")
            self._log(f"  • Heatmap PNG: {plan['heatmap_dir']}", "ok")
            self._log(f"  • Thống kê:    thong_ke_tong_hop.png | thong_ke_toa_do.txt | thong_ke_vung_3x3.csv | heatmap_stats.json", "ok")
            if plan["save_video"] and plan["preview_video_path"].exists():
                self._log(f"  • Video MP4:   {plan['preview_video_path']}", "ok")

            self.root.after(
                0,
                lambda hdir=plan["heatmap_dir"], cdir=plan["calib_json_path"].parent, cstem=plan["calib_json_path"].stem: self._load_results_into_gallery(
                    hdir, cdir, cstem
                ),
            )
        except Exception as exc:
            self._log(f"\n[LỖI NGOẠI LỆ] {exc}", "err")
        finally:
            self.root.after(0, self._finish_pipeline_ui)

    def _finish_pipeline_ui(self) -> None:
        self.running = False
        self.run_btn.configure(state=tk.NORMAL, text="Chạy")
        self.stop_btn.configure(state=tk.DISABLED)

    def _stop_pipeline(self) -> None:
        if not self.running:
            return
        self.stop_requested = True
        proc = self.current_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            self.root.after(1500, lambda p=proc: self._force_kill_if_alive(p))
        self._log("[INFO] Đang gửi lệnh dừng tiến trình...", "warn")

    @staticmethod
    def _force_kill_if_alive(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

    def _on_close(self) -> None:
        if self.running:
            if not messagebox.askyesno("Đang chạy", "Tiến trình đang chạy. Bạn có muốn dừng & thoát không?"):
                return
            self._stop_pipeline()
        self._release_video()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    BadmintonStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
