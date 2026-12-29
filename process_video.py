#!/usr/bin/env python3
"""
Chạy suy luận video trận cầu lông đánh đơn với Faster R-CNN (MobileNetV3-Large-FPN)
đã fine-tune + Homography:
- Phát trực tiếp mượt trên CPU theo cơ chế Pipelined Double-Buffer (0 độ trễ khung bao):
  + Luồng nền suy luận khung đầu của đoạn kế tiếp trong lúc luồng chính phát đều đoạn hiện tại.
  + Giữa các khung AI, dùng FastPatchTracker (matchTemplate cục bộ <2ms) kéo khung bám sát VĐV.
- Lọc cảnh quay chặt 3 lớp (Màu HSV + Cấu trúc toàn khung + Khớp vạch trắng sân) + chỉ tích lũy
  khi là cảnh toàn sân có 2 VĐV đang thi đấu (bỏ qua replay, cận cảnh, nghỉ giải lao).
- Bản đồ Live Heatmap bên cạnh dựng đúng phong cách heatmap.py (colormap INFERNO, chuẩn hóa riêng
  từng VĐV, mặt sân BWF (70,122,42), lưới đỏ nét đứt, chấm điểm nóng F*/N*).
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import csv
import ctypes
import json
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

NUM_CLASSES = 3  # 0: background, 1: vdv_gan, 2: vdv_xa
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "plasma": cv2.COLORMAP_PLASMA,
    "magma": cv2.COLORMAP_MAGMA,
}


def format_mmss(sec: float) -> str:
    sec_i = max(0, int(sec))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


def load_image_unicode(path: Path) -> np.ndarray | None:
    """Đọc ảnh an toàn với đường dẫn Unicode trên Windows."""
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def build_model(
    num_classes: int = NUM_CLASSES,
    fast_cpu: bool = False,
    min_size: int | None = None,
    max_size: int | None = None,
) -> torch.nn.Module:
    """
    Khởi tạo đúng kiến trúc Faster R-CNN MobileNetV3-Large-FPN như train.py.
    Trên CPU dùng mặc định 600x1067 (khớp --fast_cpu của train.py),
    trên GPU tự ưu tiên độ phân giải từ split.json (nếu có) hoặc 800x1333.
    """
    kwargs: dict = {"weights": None, "weights_backbone": None}
    if fast_cpu:
        kwargs.update(
            min_size=min_size or 600,
            max_size=max_size or 1067,
            rpn_pre_nms_top_n_test=500,
            rpn_post_nms_top_n_test=250,
            box_detections_per_img=30,
        )
    else:
        if min_size is not None:
            kwargs["min_size"] = min_size
        if max_size is not None:
            kwargs["max_size"] = max_size

    model = fasterrcnn_mobilenet_v3_large_fpn(**kwargs)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_calibration(calib_path: Path) -> dict:
    """Đọc file homography.json từ calibrate.py."""
    if not calib_path.exists():
        sys.exit(f"[LỖI] Không tìm thấy file calibration: {calib_path}")
    with calib_path.open("r", encoding="utf-8") as f:
        calib = json.load(f)
    required = ["H_img_to_court_m", "H_court_m_to_img", "image_width", "image_height"]
    for key in required:
        if key not in calib:
            sys.exit(f"[LỖI] File calibration thiếu trường '{key}'. Hãy chạy lại calibrate.py.")
    return calib


def load_reference_frame(ref_image: Path | None, calib: dict) -> tuple[np.ndarray | None, str]:
    """Nạp khung hình gốc sạch để lọc cảnh cận/replay."""
    if ref_image is not None:
        img = load_image_unicode(ref_image)
        if img is None:
            print(f"[CẢNH BÁO] Không đọc được --ref_image ({ref_image}), bỏ qua lọc góc máy.")
            return None, "missing_ref_image"
        return img, str(ref_image)

    src_str = calib.get("source")
    if not src_str:
        return None, "no_source_in_calib"
    src_path = Path(src_str)
    if not src_path.exists():
        print(
            f"[CẢNH BÁO] Không tìm thấy file gốc '{src_path}' trong homography.json "
            "để làm khung tham chiếu. Có thể truyền --ref_image thủ công để bật lọc cảnh quay."
        )
        return None, "calib source not found"

    if src_path.suffix.lower() in IMAGE_EXTS:
        img = load_image_unicode(src_path)
        return img, str(src_path) if img is not None else "failed load ref image"

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return None, "failed_open_ref_video"
    frame_idx = int(calib.get("frame_index", 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None, "failed_read_ref_frame"
    return frame, f"{src_path}#frame={frame_idx}"


def get_court_lines_m(dims: dict) -> list[tuple[tuple[float, float], tuple[float, float], tuple[int, int, int]]]:
    dw = float(dims.get("doubles_width", 6.10))
    cl = float(dims.get("length", 13.40))
    alley = float(dims.get("side_alley", 0.46))
    net_y = float(dims.get("net_y", 6.70))
    ss_off = float(dims.get("short_service_from_net", 1.98))
    sx1, sx2 = alley, dw - alley
    return [
        ((0.0, 0.0), (dw, 0.0), (80, 220, 80)),
        ((0.0, cl), (dw, cl), (80, 220, 80)),
        ((0.0, 0.0), (0.0, cl), (80, 220, 80)),
        ((dw, 0.0), (dw, cl), (80, 220, 80)),
        ((sx1, 0.0), (sx1, cl), (0, 255, 255)),
        ((sx2, 0.0), (sx2, cl), (0, 255, 255)),
        ((0.0, net_y - ss_off), (dw, net_y - ss_off), (255, 220, 120)),
        ((0.0, net_y + ss_off), (dw, net_y + ss_off), (255, 220, 120)),
        ((0.0, net_y), (dw, net_y), (0, 0, 255)),
    ]


class CourtViewFilter:
    """
    Lọc cảnh toàn sân chặt 3 lớp (< 1 ms/frame) để loại triệt để cảnh cận mặt,
    replay quay chậm, góc camera ngang hoặc nghỉ giải lao:
      1. Tương quan màu HSV vùng mặt sân (hist_corr).
      2. Tương quan cấu trúc ảnh xám TOÀN KHUNG (struct_corr) — phát hiện ngay khi camera zoom/đổi góc.
      3. Tương quan độ sáng dọc theo đúng các vạch sân trắng đã hiệu chuẩn (line_corr) — không bị lừa
         bởi cảnh quay cận VĐV đứng trên nền thảm xanh.
    """

    def __init__(
        self,
        ref_frame: np.ndarray,
        h_court_to_img: np.ndarray,
        calib_w: int,
        calib_h: int,
        dims: dict,
        hist_thr: float = 0.65,
        struct_thr: float = 0.55,
        line_thr: float = 0.40,
        small_w: int = 320,
    ) -> None:
        self.hist_thr = hist_thr
        self.struct_thr = struct_thr
        self.line_thr = line_thr
        self.small_w = small_w
        self.small_h = max(64, int(round(small_w * (calib_h / float(calib_w)))))

        dw = float(dims.get("doubles_width", 6.10))
        cl = float(dims.get("length", 13.40))
        sx = self.small_w / float(calib_w)
        sy = self.small_h / float(calib_h)

        # 1. Mask vùng mặt sân (cho HSV histogram)
        court_corners_m = np.array(
            [[[0.0, 0.0]], [[dw, 0.0]], [[dw, cl]], [[0.0, cl]]],
            dtype=np.float32,
        )
        proj = cv2.perspectiveTransform(court_corners_m, h_court_to_img).reshape(-1, 2)
        proj[:, 0] *= sx
        proj[:, 1] *= sy
        poly = np.round(proj).astype(np.int32)

        self.court_mask = np.zeros((self.small_h, self.small_w), dtype=np.uint8)
        cv2.fillPoly(self.court_mask, [poly], 255)
        self.enabled = int(cv2.countNonZero(self.court_mask)) > 100
        if not self.enabled:
            print("[CẢNH BÁO] Mask vùng sân quá nhỏ, tạm tắt lọc góc máy.")
            return

        # 2. Mask cấu trúc toàn khung (bỏ 14% mép trên nơi bảng tỉ số hay bật/tắt)
        self.full_mask = np.full((self.small_h, self.small_w), 255, dtype=np.uint8)
        top_cut = int(round(self.small_h * 0.14))
        self.full_mask[:top_cut, :] = 0

        # 3. Mask dải hẹp quanh đúng các vạch trắng sân đã hiệu chuẩn
        self.line_band_mask = np.zeros((self.small_h, self.small_w), dtype=np.uint8)
        scale_mat = np.diag([sx, sy, 1.0])
        h_to_small = scale_mat @ h_court_to_img
        for p1_m, p2_m, color in get_court_lines_m(dims):
            if color == (0, 0, 255):
                continue
            pts = np.array([[p1_m], [p2_m]], dtype=np.float32)
            pr = cv2.perspectiveTransform(pts, h_to_small).reshape(-1, 2)
            if np.isfinite(pr).all():
                a = (int(round(pr[0, 0])), int(round(pr[0, 1])))
                b = (int(round(pr[1, 0])), int(round(pr[1, 1])))
                cv2.line(self.line_band_mask, a, b, 255, thickness=5)
        self.has_line_band = int(cv2.countNonZero(self.line_band_mask)) > 60

        ref_small = cv2.resize(ref_frame, (self.small_w, self.small_h), interpolation=cv2.INTER_AREA)
        self.ref_hist = self._compute_hs_hist(ref_small)
        self.ref_full_vec = self._compute_vec(ref_small, self.full_mask, blur_k=9)
        self.ref_line_vec = self._compute_vec(ref_small, self.line_band_mask, blur_k=3) if self.has_line_band else None

    def _compute_hs_hist(self, bgr_small: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], self.court_mask, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return hist

    def _compute_vec(self, bgr_small: np.ndarray, mask: np.ndarray, blur_k: int) -> np.ndarray | None:
        gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        if blur_k > 1:
            gray = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
        vec = gray[mask > 0].astype(np.float32)
        vec = vec - vec.mean()
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return vec / norm

    def check(self, frame_bgr: np.ndarray) -> tuple[bool, float, float, float]:
        if not self.enabled:
            return True, 1.0, 1.0, 1.0
        small = cv2.resize(frame_bgr, (self.small_w, self.small_h), interpolation=cv2.INTER_AREA)
        hist = self._compute_hs_hist(small)
        hist_corr = float(cv2.compareHist(self.ref_hist, hist, cv2.HISTCMP_CORREL))

        full_vec = self._compute_vec(small, self.full_mask, blur_k=9)
        if self.ref_full_vec is None or full_vec is None:
            struct_corr = 1.0
        else:
            struct_corr = float(np.dot(self.ref_full_vec, full_vec))

        if self.ref_line_vec is not None:
            line_vec = self._compute_vec(small, self.line_band_mask, blur_k=3)
            line_corr = float(np.dot(self.ref_line_vec, line_vec)) if line_vec is not None else 0.0
        else:
            line_corr = 1.0

        is_valid = (
            (hist_corr >= self.hist_thr)
            and (struct_corr >= self.struct_thr)
            and (line_corr >= self.line_thr)
        )
        return is_valid, hist_corr, struct_corr, line_corr


class FastPatchTracker:
    """
    Bộ bám khung siêu nhẹ (< 2 ms/frame bằng cv2.matchTemplate cục bộ trên ảnh xám thu nhỏ)
    giúp khung bao trượt mượt theo VĐV ở các khung hình xen giữa 2 lần quét Faster R-CNN,
    tránh tình trạng khung đứng im tại chỗ cũ khi VĐV đã di chuyển.
    """

    def __init__(self, track_scale: float = 0.25, search_pad_px: int = 20) -> None:
        self.s = float(track_scale)
        self.pad = int(search_pad_px)
        self.template: np.ndarray | None = None
        self.box: list[float] | None = None
        self.score: float = 0.0

    def reset(self) -> None:
        self.template = None
        self.box = None
        self.score = 0.0

    def init(self, gray_small: np.ndarray, det: dict | None) -> None:
        if det is None:
            self.reset()
            return
        h, w = gray_small.shape[:2]
        x1, y1, x2, y2 = det["box"]
        bw, bh = x2 - x1, y2 - y1
        tx1 = max(0, int(round((x1 + 0.15 * bw) * self.s)))
        ty1 = max(0, int(round((y1 + 0.12 * bh) * self.s)))
        tx2 = min(w, int(round((x2 - 0.15 * bw) * self.s)))
        ty2 = min(h, int(round((y2 - 0.12 * bh) * self.s)))
        if (tx2 - tx1) < 6 or (ty2 - ty1) < 8:
            self.reset()
            self.box = list(det["box"])
            self.score = float(det["score"])
            return
        self.template = gray_small[ty1:ty2, tx1:tx2].copy()
        self.box = list(det["box"])
        self.score = float(det["score"])

    def step(
        self,
        gray_small: np.ndarray,
        h_img_to_court: np.ndarray,
        sx_to_cal: float,
        sy_to_cal: float,
    ) -> dict | None:
        if self.box is None:
            return None
        x1, y1, x2, y2 = self.box
        if self.template is not None:
            h, w = gray_small.shape[:2]
            th, tw = self.template.shape[:2]
            bw, bh = x2 - x1, y2 - y1
            old_tx1 = int(round((x1 + 0.15 * bw) * self.s))
            old_ty1 = int(round((y1 + 0.12 * bh) * self.s))

            sx1 = max(0, old_tx1 - self.pad)
            sy1 = max(0, old_ty1 - self.pad)
            sx2 = min(w, old_tx1 + tw + self.pad)
            sy2 = min(h, old_ty1 + th + self.pad)
            if (sx2 - sx1) > tw and (sy2 - sy1) > th:
                roi = gray_small[sy1:sy2, sx1:sx2]
                res = cv2.matchTemplate(roi, self.template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= 0.62:
                    new_tx1 = sx1 + max_loc[0]
                    new_ty1 = sy1 + max_loc[1]
                    dx = float(np.clip((new_tx1 - old_tx1) / self.s, -25.0, 25.0))
                    dy = float(np.clip((new_ty1 - old_ty1) / self.s, -25.0, 25.0))
                    x1 += dx
                    x2 += dx
                    y1 += dy
                    y2 += dy
                    self.box = [x1, y1, x2, y2]

        u = 0.5 * (x1 + x2)
        v = y2
        pt_m = project_footpoint_m(u, v, h_img_to_court, sx_to_cal, sy_to_cal)
        if pt_m is None:
            return None
        return {
            "box": [x1, y1, x2, y2],
            "score": self.score,
            "u": u,
            "v": v,
            "x_m": pt_m[0],
            "y_m": pt_m[1],
            "tracked": True,
        }


def interp_det(
    det_a: dict | None,
    det_b: dict | None,
    alpha: float,
    h_img_to_court: np.ndarray,
    sx_to_cal: float,
    sy_to_cal: float,
    max_jump_m: float = 4.5,
) -> dict | None:
    """Nội suy mượt hộp bao giữa 2 khung AI liên tiếp (không bao giờ văng khung sang nền/vạch sân)."""
    if det_a is None and det_b is None:
        return None
    if det_a is None:
        return det_b if alpha >= 0.5 else None
    if det_b is None:
        return det_a
    if math.hypot(det_b["x_m"] - det_a["x_m"], det_b["y_m"] - det_a["y_m"]) > max_jump_m:
        return det_a if alpha < 0.5 else det_b

    w_a = 1.0 - alpha
    box = [det_a["box"][k] * w_a + det_b["box"][k] * alpha for k in range(4)]
    u = 0.5 * (box[0] + box[2])
    v = box[3]
    is_jump = bool(det_a.get("is_jump", False) or det_b.get("is_jump", False))
    if is_jump:
        x_m = det_a["x_m"] * w_a + det_b["x_m"] * alpha
        y_m = det_a["y_m"] * w_a + det_b["y_m"] * alpha
        anchor_v = det_a.get("anchor_v", det_a["v"]) * w_a + det_b.get("anchor_v", det_b["v"]) * alpha
    else:
        pt_m = project_footpoint_m(u, v, h_img_to_court, sx_to_cal, sy_to_cal)
        if pt_m is None:
            return det_a
        x_m, y_m = pt_m
        anchor_v = v
    return {
        "box": box,
        "score": det_a["score"] * w_a + det_b["score"] * alpha,
        "u": u,
        "v": v,
        "anchor_v": anchor_v,
        "x_m": x_m,
        "y_m": y_m,
        "is_jump": is_jump,
        "tracked": True,
    }


class LookaheadJumpDetector:
    """
    Phát hiện VĐV bật nhảy cho cả 2 VĐV (vdv_gan & vdv_xa) bằng phân tích đỉnh chữ V
    2 chiều (lookahead 1-2 mốc AI phía trước ~0.4-0.5s):
      - Khi chạy tiến lên lưới hoặc đứng dậy từ tư thế cúi: y2 biến thiên đơn điệu (không rơi ngược lại)
        -> 0% báo nhầm [JUMP] khi chạy!
      - Khi bật nhảy thật (kể cả nhảy co gối hoặc nhảy ngang): y2 & y1 cùng vọt lên cao hơn đường nối
        giữa mốc giậm nhảy (takeoff) và mốc tiếp đất (landing), rồi rơi ngược xuống -> bắt chuẩn xác
        và nội suy tọa độ mặt đất (x_m, y_m) thẳng từ giậm nhảy -> tiếp đất (0 trượt Heatmap).
    """

    def __init__(
        self,
        reset_sec: float = 1.5,
        max_span_sec: float = 1.12,
        lift_h_ratio: float = 0.13,
        head_h_ratio: float = 0.09,
        min_up_ratio: float = 0.12,
        min_dn_ratio: float = 0.11,
        model_only: bool = False,
        model_jump_thr: float = 0.50,
    ) -> None:
        self.reset_sec = float(reset_sec)
        self.max_span_sec = float(max_span_sec)
        self.lift_h_ratio = float(lift_h_ratio)
        self.head_h_ratio = float(head_h_ratio)
        self.min_up_ratio = float(min_up_ratio)
        self.min_dn_ratio = float(min_dn_ratio)
        self.model_only = bool(model_only)
        self.model_jump_thr = float(model_jump_thr)
        self.reset()

    def reset(self) -> None:
        self.ref_h: float | None = None
        self.last_gnd: dict | None = None
        self.just_jumped_t: float = -1e9

    def _is_model_jump(self, det: dict | None) -> bool:
        if det is None or not bool(det.get("model_jump", False)):
            return False
        j_score = float(det.get("jump_score", det.get("score", 0.0)))
        return j_score >= self.model_jump_thr

    def _is_edge_jump(self, det: dict | None, pre: dict, ref_h: float) -> bool:
        """Nhận diện khung rìa (mới nhấc chân / sắp chạm sàn) nằm sát khung [JUMP] thật."""
        if det is None:
            return False
        if float(det.get("edge_jump_score", 0.0)) >= 0.25:
            return True
        lift = (pre["y2"] - det["box"][3]) / max(ref_h, 1.0)
        return lift >= 0.06

    def _anchor_from_model_jump(
        self,
        pre: dict,
        cur_det: dict,
        cur_t: float,
        future_list: list[tuple[float, dict | None]],
        ref_h: float,
    ) -> tuple[float, float, float]:
        """Neo tọa độ mặt đất khi nhảy: nhảy tại chỗ (<=0.65m) -> khóa cứng tại pre; nhảy lao xa -> nội suy tới điểm tiếp đất thật."""
        for idx, (ft, fdet) in enumerate(future_list):
            if fdet is None:
                continue
            if self._is_model_jump(fdet) or float(fdet.get("edge_jump_score", 0.0)) >= 0.25:
                continue
            # Nếu khung ngay sau fdet có chân rơi thấp xuống rõ rệt (>=5% h) -> fdet vẫn đang rơi chưa chạm hẳn sàn
            still_falling = any(
                (nf is not None)
                and (not self._is_model_jump(nf))
                and ((nf["box"][3] - fdet["box"][3]) / max(ref_h, 1.0) >= 0.05)
                for _nt, nf in future_list[idx + 1 :]
            )
            if still_falling:
                continue
            span = ft - pre["t"]
            if 0.08 <= span <= self.max_span_sec:
                move_m = math.hypot(fdet["x_m"] - pre["x_m"], fdet["y_m"] - pre["y_m"])
                if move_m <= 0.65:
                    return pre["x_m"], pre["y_m"], pre["y2"]
                a = max(0.0, min(1.0, (cur_t - pre["t"]) / span))
                fx_m = pre["x_m"] * (1.0 - a) + fdet["x_m"] * a
                fy_m = pre["y_m"] * (1.0 - a) + fdet["y_m"] * a
                anc_v = pre["y2"] * (1.0 - a) + fdet["box"][3] * a
                return fx_m, fy_m, anc_v
        return pre["x_m"], pre["y_m"], pre["y2"]

    def _check_vpeak(
        self,
        pre: dict,
        cur_det: dict,
        cur_t: float,
        future_list: list[tuple[float, dict | None]],
        ref_h: float,
    ) -> tuple[bool, float, float, float]:
        """
        Phát hiện nhảy:
          - Chế độ model_only (dùng cho Model 5 lớp đã train đủ dữ liệu nhảy): tin nhãn vdv_gan_nhay / vdv_xa_nhay
            từ chính Faster R-CNN kèm đệm 1 khung rìa cất cánh/tiếp đất (0 báo nhầm khi chạy) rồi neo mặt đất.
          - Chế độ hybrid / model 3 lớp cũ: kết hợp nhãn model + kiểm chứng đỉnh chữ V 2 chiều.
        """
        cx1, cy1, cx2, cy2 = cur_det["box"]
        next_is_jump = any(
            (0.0 < (ft - cur_t) <= 0.45) and self._is_model_jump(fdet)
            for ft, fdet in future_list[:1]
        )
        prev_was_jump = 0.0 < (cur_t - self.just_jumped_t) <= 0.45
        is_edge_cushion = (next_is_jump or prev_was_jump) and self._is_edge_jump(cur_det, pre, ref_h)

        if self._is_model_jump(cur_det) or is_edge_cushion:
            fx_m, fy_m, anc_v = self._anchor_from_model_jump(pre, cur_det, cur_t, future_list, ref_h)
            return True, fx_m, fy_m, anc_v
        if self.model_only:
            return False, cur_det["x_m"], cur_det["y_m"], cy2

        cur_h = max(1.0, cy2 - cy1)
        up_v = (pre["y2"] - cy2) / max(ref_h, 1.0)
        up_h = (pre["y1"] - cy1) / max(ref_h, 1.0)
        h_grow = cur_h / max(pre["h"], 1.0)
        if up_v < 0.08:
            return False, cur_det["x_m"], cur_det["y_m"], cy2

        best_lift = 0.0
        best_res: tuple[float, float, float] | None = None

        for ft, fdet in future_list:
            if fdet is None:
                continue
            span = ft - pre["t"]
            if span <= 0.12 or span > self.max_span_sec:
                continue
            fy1, fy2 = fdet["box"][1], fdet["box"][3]
            dn_v = (fy2 - cy2) / max(ref_h, 1.0)
            dn_h = (fy1 - cy1) / max(ref_h, 1.0)
            lunge_drop = (fy1 - pre["y1"]) / max(ref_h, 1.0)

            alpha = (cur_t - pre["t"]) / span
            y2_base = pre["y2"] * (1.0 - alpha) + fy2 * alpha
            lift_v = (y2_base - cy2) / max(ref_h, 1.0)

            case_a = (up_v >= 0.18 and dn_v >= 0.10 and lift_v >= 0.14)
            case_b = (up_v >= 0.10 and dn_v >= 0.10 and lift_v >= 0.11 and lunge_drop < 0.24 and (up_h >= 0.04 or dn_h >= 0.06))
            case_c = (up_v >= 0.085 and dn_v >= 0.18 and lift_v >= 0.12 and up_h >= 0.08 and dn_h >= 0.10 and lunge_drop < 0.20)
            case_d = (up_v >= 0.09 and up_h >= 0.20 and dn_h >= 0.18 and h_grow >= 1.08 and lunge_drop < 0.22)

            if case_a or case_b or case_c or case_d:
                score_l = max(lift_v, up_v * 0.8)
                if score_l > best_lift:
                    best_lift = score_l
                    fx_m = pre["x_m"] * (1.0 - alpha) + fdet["x_m"] * alpha
                    fy_m = pre["y_m"] * (1.0 - alpha) + fdet["y_m"] * alpha
                    anc_v = y2_base
                    best_res = (fx_m, fy_m, anc_v)

        if best_res is not None:
            return True, best_res[0], best_res[1], best_res[2]

        return False, cur_det["x_m"], cur_det["y_m"], cy2

    def process(
        self,
        cur_det: dict | None,
        cur_t: float,
        future_list: list[tuple[float, dict | None]],
    ) -> dict | None:
        if cur_det is None:
            return None

        x1, y1, x2, y2 = cur_det["box"]
        bh = max(1.0, y2 - y1)

        if self.last_gnd is None or (cur_t - self.last_gnd["t"]) > self.reset_sec or cur_t < self.last_gnd["t"]:
            # Nếu ngay khung đầu sau reset mà AI báo VĐV đang bay trên không -> KHÔNG lấy làm mốc mặt đất
            if self._is_model_jump(cur_det):
                for ft, fdet in future_list:
                    if fdet is not None and not self._is_model_jump(fdet) and 0.0 < (ft - cur_t) <= self.max_span_sec:
                        cur_det["x_m"] = fdet["x_m"]
                        cur_det["y_m"] = fdet["y_m"]
                        cur_det["anchor_v"] = fdet["box"][3]
                        cur_det["is_jump"] = True
                        return cur_det
                cur_det["is_jump"] = True
                cur_det["anchor_v"] = y2
                return cur_det
            self.ref_h = bh if self.ref_h is None else (0.7 * self.ref_h + 0.3 * bh)
            self.last_gnd = {"t": cur_t, "y1": y1, "y2": y2, "h": bh, "x_m": cur_det["x_m"], "y_m": cur_det["y_m"]}
            cur_det["is_jump"] = False
            cur_det["anchor_v"] = y2
            return cur_det

        ref_h = self.ref_h if self.ref_h is not None else bh
        is_j, fx_m, fy_m, anc_v = self._check_vpeak(self.last_gnd, cur_det, cur_t, future_list, ref_h)

        if is_j:
            if self._is_model_jump(cur_det):
                self.just_jumped_t = cur_t
            cur_det["x_m"] = fx_m
            cur_det["y_m"] = fy_m
            cur_det["is_jump"] = True
            cur_det["anchor_v"] = anc_v
            return cur_det

        # Không nhảy: cập nhật mốc đứng mặt đất
        self.ref_h = 0.85 * ref_h + 0.15 * bh
        self.last_gnd = {"t": cur_t, "y1": y1, "y2": y2, "h": bh, "x_m": cur_det["x_m"], "y_m": cur_det["y_m"]}
        cur_det["is_jump"] = False
        cur_det["anchor_v"] = y2
        return cur_det

    def peek_next(
        self,
        next_det: dict | None,
        next_t: float,
        after_list: list[tuple[float, dict | None]],
    ) -> dict | None:
        """Xem trước (không đổi state) xem mốc next có đang nhảy không để interp_det không bị giật."""
        if next_det is None or self.last_gnd is None:
            return next_det
        ref_h = self.ref_h if self.ref_h is not None else max(1.0, next_det["box"][3] - next_det["box"][1])
        is_j, fx_m, fy_m, anc_v = self._check_vpeak(self.last_gnd, next_det, next_t, after_list, ref_h)
        if not is_j:
            return next_det
        out = dict(next_det)
        out["x_m"] = fx_m
        out["y_m"] = fy_m
        out["is_jump"] = True
        out["anchor_v"] = anc_v
        return out


def draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 10,
    gap_px: int = 6,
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


class LiveHeatmapPanel:
    """
    Bảng Live 2D Heatmap đặt SONG SONG bên phải video, dựng chuẩn theo phong cách
    của heatmap.py:
      - Nền sân BWF (70, 122, 42) + viền ngoài (44, 48, 52) + khung chữ (26, 28, 32).
      - Colormap INFERNO (tối -> tím -> cam rực -> vàng sáng), chuẩn hóa RIÊNG từng VĐV
        (per-player norm: np.maximum(near_norm, far_norm)) để cả 2 bên sân đều nổi rõ.
      - Vạch trắng chuẩn BWF, đường lưới đỏ nét đứt có 2 trụ lưới, điểm nóng F*/N*.
    """

    def __init__(
        self,
        dims: dict,
        panel_height: int,
        cmap_name: str = "inferno",
        sigma_m: float = 0.30,
        bin_size: float = 0.05,
    ) -> None:
        self.dw = float(dims.get("doubles_width", 6.10))
        self.cl = float(dims.get("length", 13.40))
        self.alley = float(dims.get("side_alley", 0.46))
        self.net_y = float(dims.get("net_y", 6.70))
        self.ss_off = float(dims.get("short_service_from_net", 1.98))
        self.ls_off = float(dims.get("doubles_long_service_from_baseline", 0.76))

        self.cmap_name = cmap_name
        self.cmap_code = COLORMAPS.get(cmap_name, cv2.COLORMAP_INFERNO)
        self.sigma_m = float(sigma_m)
        self.bin_size = float(bin_size)

        self.pad_m = 0.90
        self.x_min, self.x_max = -self.pad_m, self.dw + self.pad_m
        self.y_min, self.y_max = -self.pad_m, self.cl + self.pad_m
        total_w_m = self.x_max - self.x_min
        total_h_m = self.y_max - self.y_min

        self.panel_h = max(420, int(panel_height))
        self.header_h = 52
        self.footer_h = 116
        court_area_h = max(220, self.panel_h - self.header_h - self.footer_h)
        self.px_per_m = court_area_h / total_h_m
        self.court_h = int(round(total_h_m * self.px_per_m))
        self.court_w = int(round(total_w_m * self.px_per_m))
        self.panel_w = max(310, self.court_w + 24)
        self.court_x0 = (self.panel_w - self.court_w) // 2
        self.court_y0 = self.header_h

        # Lưới tích lũy riêng biệt cho 2 VĐV giống heatmap.py
        self.gw = max(24, int(round(total_w_m / self.bin_size)))
        self.gh = max(48, int(round(total_h_m / self.bin_size)))
        self.sigma_cells = max(0.8, self.sigma_m / self.bin_size)
        self.near_grid = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.far_grid = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.near_count = 0
        self.far_count = 0
        self.near_peak: tuple[float, float] | None = None
        self.far_peak: tuple[float, float] | None = None
        self._near_scale: float = 0.0
        self._far_scale: float = 0.0
        self.near_trail: deque[tuple[int, int]] = deque(maxlen=18)
        self.far_trail: deque[tuple[int, int]] = deque(maxlen=18)

        self.base_court = self._render_base_court()
        self._cached_heat_court: np.ndarray = self._draw_court_lines(self.base_court.copy())
        self._static_panel: np.ndarray = self._render_static_panel()
        self._heat_dirty = True

    def _render_static_panel(self) -> np.ndarray:
        """Dựng sẵn khung nền + tiêu đề + thanh màu 1 lần duy nhất để không tốn CPU mỗi frame."""
        panel = np.full((self.panel_h, self.panel_w, 3), (26, 28, 32), dtype=np.uint8)
        cv2.putText(
            panel,
            "LIVE PLAYER HEATMAP",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        sub = f"BWF 6.10x13.40m | {self.cmap_name} (per-player)"
        cv2.putText(panel, sub, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (185, 195, 205), 1, cv2.LINE_AA)

        fy = self.court_y0 + self.court_h + 18
        bar_y = fy + 28
        bar_w = self.panel_w - 28
        bar_h = 12
        if bar_y + bar_h + 14 < self.panel_h:
            grad = np.repeat(np.linspace(0, 255, max(2, bar_w), dtype=np.uint8)[None, :], bar_h, axis=0)
            panel[bar_y : bar_y + bar_h, 14 : 14 + bar_w] = cv2.applyColorMap(grad, self.cmap_code)
            cv2.rectangle(panel, (14, bar_y), (14 + bar_w, bar_y + bar_h), (210, 210, 210), 1)
            cv2.putText(panel, "Low", (14, bar_y + bar_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 200, 205), 1, cv2.LINE_AA)
            cv2.putText(panel, "Peak (*)", (14 + bar_w - 48, bar_y + bar_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 200, 205), 1, cv2.LINE_AA)
        return panel

    def m_to_px(self, x_m: float, y_m: float) -> tuple[int, int]:
        px = int(round((x_m - self.x_min) * self.px_per_m))
        py = int(round((y_m - self.y_min) * self.px_per_m))
        return px, py

    def _render_base_court(self) -> np.ndarray:
        canvas = np.full((self.court_h, self.court_w, 3), (44, 48, 52), dtype=np.uint8)
        p1 = self.m_to_px(0.0, 0.0)
        p2 = self.m_to_px(self.dw, self.cl)
        cv2.rectangle(canvas, p1, p2, (70, 122, 42), -1)
        return canvas

    def _draw_court_lines(self, img: np.ndarray) -> np.ndarray:
        overlay = img.copy()
        white = (248, 248, 248)
        cx = self.dw / 2.0
        segs = [
            ((0.0, 0.0), (self.dw, 0.0)),
            ((0.0, self.cl), (self.dw, self.cl)),
            ((0.0, 0.0), (0.0, self.cl)),
            ((self.dw, 0.0), (self.dw, self.cl)),
            ((self.alley, 0.0), (self.alley, self.cl)),
            ((self.dw - self.alley, 0.0), (self.dw - self.alley, self.cl)),
            ((0.0, self.net_y - self.ss_off), (self.dw, self.net_y - self.ss_off)),
            ((0.0, self.net_y + self.ss_off), (self.dw, self.net_y + self.ss_off)),
            ((0.0, self.ls_off), (self.dw, self.ls_off)),
            ((0.0, self.cl - self.ls_off), (self.dw, self.cl - self.ls_off)),
            ((cx, 0.0), (cx, self.net_y - self.ss_off)),
            ((cx, self.net_y + self.ss_off), (cx, self.cl)),
        ]
        for a, b in segs:
            cv2.line(overlay, self.m_to_px(*a), self.m_to_px(*b), white, 1, cv2.LINE_AA)

        p_l = self.m_to_px(-0.20, self.net_y)
        p_r = self.m_to_px(self.dw + 0.20, self.net_y)
        draw_dashed_line(overlay, p_l, p_r, (40, 60, 255), thickness=2, dash_px=8, gap_px=5)
        cv2.circle(overlay, p_l, 4, (40, 60, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, p_r, 4, (40, 60, 255), -1, cv2.LINE_AA)
        return cv2.addWeighted(overlay, 0.88, img, 0.12, 0.0)

    def clear_trails(self) -> None:
        self.near_trail.clear()
        self.far_trail.clear()

    def reset_heat(self) -> None:
        self.near_grid.fill(0.0)
        self.far_grid.fill(0.0)
        self.near_count = 0
        self.far_count = 0
        self.near_peak = None
        self.far_peak = None
        self._near_scale = 0.0
        self._far_scale = 0.0
        self.clear_trails()
        self._heat_dirty = True

    def _draw_fading_trail(
        self,
        court: np.ndarray,
        trail: deque[tuple[int, int]],
        cur_det: dict | None,
        color_bgr: tuple[int, int, int],
    ) -> None:
        """Vẽ đường line di chuyển mờ dần từ vị trí VĐV ra đuôi rồi biến mất hẳn."""
        pts = list(trail)
        if cur_det is not None:
            cpx, cpy = self.m_to_px(cur_det["x_m"], cur_det["y_m"])
            if 0 <= cpx < self.court_w and 0 <= cpy < self.court_h:
                if not pts or math.hypot(cpx - pts[-1][0], cpy - pts[-1][1]) <= self.px_per_m * 3.0:
                    pts.append((cpx, cpy))
        n = len(pts)
        if n < 2:
            return

        max_jump_px = self.px_per_m * 3.2
        num_segs = n - 1
        for idx in range(1, n):
            p1, p2 = pts[idx - 1], pts[idx]
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > max_jump_px:
                continue
            prog = idx / float(num_segs)
            alpha = (prog ** 1.8) * 0.85
            if alpha < 0.04:
                continue
            thickness = 1 if prog < 0.55 else 2
            pad = thickness + 2
            x0 = max(0, min(p1[0], p2[0]) - pad)
            y0 = max(0, min(p1[1], p2[1]) - pad)
            x1 = min(self.court_w, max(p1[0], p2[0]) + pad + 1)
            y1 = min(self.court_h, max(p1[1], p2[1]) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = court[y0:y1, x0:x1]
            overlay = roi.copy()
            cv2.line(
                overlay,
                (p1[0] - x0, p1[1] - y0),
                (p2[0] - x0, p2[1] - y0),
                color_bgr,
                thickness,
                cv2.LINE_AA,
            )
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def add_points(self, near_det: dict | None, far_det: dict | None) -> None:
        changed = False
        if near_det is not None:
            ix = int(math.floor((near_det["x_m"] - self.x_min) / self.bin_size))
            iy = int(math.floor((near_det["y_m"] - self.y_min) / self.bin_size))
            if 0 <= ix < self.gw and 0 <= iy < self.gh:
                self.near_grid[iy, ix] += 1.0
                self.near_count += 1
                changed = True
            px, py = self.m_to_px(near_det["x_m"], near_det["y_m"])
            if 0 <= px < self.court_w and 0 <= py < self.court_h:
                self.near_trail.append((px, py))
        elif self.near_trail:
            self.near_trail.popleft()
        if far_det is not None:
            ix = int(math.floor((far_det["x_m"] - self.x_min) / self.bin_size))
            iy = int(math.floor((far_det["y_m"] - self.y_min) / self.bin_size))
            if 0 <= ix < self.gw and 0 <= iy < self.gh:
                self.far_grid[iy, ix] += 1.0
                self.far_count += 1
                changed = True
            px, py = self.m_to_px(far_det["x_m"], far_det["y_m"])
            if 0 <= px < self.court_w and 0 <= py < self.court_h:
                self.far_trail.append((px, py))
        elif self.far_trail:
            self.far_trail.popleft()
        if changed:
            self._heat_dirty = True

    def _rebuild_heat_layer(self) -> None:
        near_norm = np.zeros_like(self.near_grid)
        far_norm = np.zeros_like(self.far_grid)

        # Đỉnh Gaussian chuẩn của 1 mẫu là 1/(2*pi*sigma^2); đặt sàn = ~2.2 mẫu để lên màu rõ nét ngay từ đầu
        single_pt_peak = 1.0 / (2.0 * math.pi * (self.sigma_cells ** 2))
        peak_floor = 2.2 * single_pt_peak

        if self.near_count > 0:
            ns = cv2.GaussianBlur(
                self.near_grid, (0, 0), sigmaX=self.sigma_cells, sigmaY=self.sigma_cells, borderType=cv2.BORDER_CONSTANT
            )
            raw_max = max(float(ns.max()), peak_floor)
            self._near_scale = raw_max if self._near_scale <= 0.0 else (0.75 * self._near_scale + 0.25 * raw_max)
            near_norm = np.clip(ns / self._near_scale, 0.0, 1.0)
            if self.near_count >= 5:
                py, px = np.unravel_index(int(np.argmax(ns)), ns.shape)
                self.near_peak = (self.x_min + (px + 0.5) * self.bin_size, self.y_min + (py + 0.5) * self.bin_size)

        if self.far_count > 0:
            fs = cv2.GaussianBlur(
                self.far_grid, (0, 0), sigmaX=self.sigma_cells, sigmaY=self.sigma_cells, borderType=cv2.BORDER_CONSTANT
            )
            raw_max = max(float(fs.max()), peak_floor)
            self._far_scale = raw_max if self._far_scale <= 0.0 else (0.75 * self._far_scale + 0.25 * raw_max)
            far_norm = np.clip(fs / self._far_scale, 0.0, 1.0)
            if self.far_count >= 5:
                py, px = np.unravel_index(int(np.argmax(fs)), fs.shape)
                self.far_peak = (self.x_min + (px + 0.5) * self.bin_size, self.y_min + (py + 0.5) * self.bin_size)

        comb = np.maximum(near_norm, far_norm)
        up = np.clip(cv2.resize(comb, (self.court_w, self.court_h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        up_vis = np.power(up, 0.78)  # Tăng độ rực & tách khối điểm nóng sắc nét hơn
        heat = cv2.applyColorMap((up_vis * 255.0).astype(np.uint8), self.cmap_code)
        alpha = (np.clip((up - 0.04) / 0.36, 0.0, 1.0) * 0.92)[..., None]
        blended = np.clip(
            heat.astype(np.float32) * alpha + self.base_court.astype(np.float32) * (1.0 - alpha),
            0,
            255,
        ).astype(np.uint8)

        court = self._draw_court_lines(blended)
        for tag, peak, col in [("F*", self.far_peak, (255, 220, 80)), ("N*", self.near_peak, (80, 255, 255))]:
            if peak is not None:
                px, py = self.m_to_px(peak[0], peak[1])
                if 0 <= px < self.court_w and 0 <= py < self.court_h:
                    cv2.circle(court, (px, py), 5, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(court, (px, py), 3, col, -1, cv2.LINE_AA)
                    cv2.putText(court, tag, (min(self.court_w - 22, px + 6), max(12, py + 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

        self._cached_heat_court = court
        self._heat_dirty = False

    def render(
        self,
        near_det: dict | None,
        far_det: dict | None,
        is_active_rally: bool,
        view_filter_on: bool,
        score_thr: float,
    ) -> np.ndarray:
        if self._heat_dirty:
            self._rebuild_heat_layer()

        panel = self._static_panel.copy()

        court = self._cached_heat_court.copy()
        if is_active_rally:
            self._draw_fading_trail(court, self.far_trail, far_det, (255, 210, 0))
            self._draw_fading_trail(court, self.near_trail, near_det, (0, 145, 255))
            for det, fill_col, tag in [
                (far_det, (255, 195, 40), "XA"),
                (near_det, (50, 125, 255), "GAN"),
            ]:
                if det is not None:
                    px, py = self.m_to_px(det["x_m"], det["y_m"])
                    if 0 <= px < self.court_w and 0 <= py < self.court_h:
                        cv2.circle(court, (px, py), 6, fill_col, -1, cv2.LINE_AA)
                        cv2.circle(court, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.putText(
                            court,
                            tag,
                            (min(self.court_w - 30, px + 8), max(13, py + 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

        panel[
            self.court_y0 : self.court_y0 + self.court_h,
            self.court_x0 : self.court_x0 + self.court_w,
        ] = court

        fy = self.court_y0 + self.court_h + 18
        xa_txt = (
            f"XA:  ({far_det['x_m']:.2f}m, {far_det['y_m']:.2f}m) | n={self.far_count}"
            if (is_active_rally and far_det is not None)
            else f"XA:  --- | n={self.far_count}"
        )
        gan_txt = (
            f"GAN: ({near_det['x_m']:.2f}m, {near_det['y_m']:.2f}m) | n={self.near_count}"
            if (is_active_rally and near_det is not None)
            else f"GAN: --- | n={self.near_count}"
        )
        cv2.putText(panel, xa_txt, (14, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 220, 120), 1, cv2.LINE_AA)
        cv2.putText(panel, gan_txt, (14, fy + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (110, 255, 220), 1, cv2.LINE_AA)

        meta_y = self.panel_h - 10
        vf_str = "ON" if view_filter_on else "OFF"
        cv2.putText(
            panel,
            f"Filter(V):{vf_str} | Thr([ ]):{score_thr:.2f} | C:Reset",
            (14, meta_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            (155, 165, 175),
            1,
            cv2.LINE_AA,
        )
        return panel


def box_iou_single(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def project_footpoint_m(
    u_vid: float,
    v_vid: float,
    h_img_to_court: np.ndarray,
    sx_to_cal: float,
    sy_to_cal: float,
) -> tuple[float, float] | None:
    pt = np.array([[[u_vid * sx_to_cal, v_vid * sy_to_cal]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, h_img_to_court).reshape(2)
    if not np.isfinite(mapped).all():
        return None
    return float(mapped[0]), float(mapped[1])


def select_best_for_class(
    candidates: list[dict],
    prev_state: dict | None,
    time_sec: float,
    max_speed_mps: float,
    jump_base_tol_m: float,
    reset_sec: float,
) -> dict | None:
    """Chọn ứng viên tốt nhất vượt qua kiểm tra bước nhảy vật lý."""
    if not candidates:
        return None
    use_gate = (prev_state is not None) and (0.0 <= (time_sec - prev_state["time_sec"]) <= reset_sec)
    if use_gate:
        dt = max(0.0, time_sec - prev_state["time_sec"])
        max_dist = max_speed_mps * dt + jump_base_tol_m
        px, py = prev_state["x_m"], prev_state["y_m"]
        prev_u = prev_state.get("u")
        prev_y1 = prev_state.get("y1")
        prev_y2 = prev_state.get("y2")
        prev_h = max(prev_state.get("h", 0.0), 1.0)
        kept = []
        for c in candidates:
            if math.hypot(c["x_m"] - px, c["y_m"] - py) <= max_dist:
                kept.append(c)
            elif prev_u is not None and prev_y1 is not None and prev_y2 is not None and dt <= 0.65:
                # Cho phép VĐV nhảy thẳng đứng đi qua gate để PlayerJumpFilter neo tọa độ sân
                cy1, cy2 = c["box"][1], c["box"][3]
                if (
                    abs(c["u"] - prev_u) <= 1.25 * prev_h
                    and 0.0 < (prev_y2 - cy2) <= 0.65 * prev_h
                    and (prev_y1 - cy1) > 0.0
                ):
                    kept.append(c)
        candidates = kept
        if not candidates:
            return None
    return max(candidates, key=lambda c: c["rank_score"])


def draw_video_overlay(
    frame_disp: np.ndarray,
    disp_scale_x: float,
    disp_scale_y: float,
    h_court_to_disp: np.ndarray,
    court_lines: list,
    status_label: str,
    status_color: tuple[int, int, int],
    show_court_overlay: bool,
    near_det: dict | None,
    far_det: dict | None,
    time_sec: float,
    total_sec: float,
    paused: bool,
) -> np.ndarray:
    canvas = frame_disp.copy()
    h, w = canvas.shape[:2]

    if show_court_overlay:
        for p1_m, p2_m, color in court_lines:
            pts = np.array([[p1_m], [p2_m]], dtype=np.float32)
            proj = cv2.perspectiveTransform(pts, h_court_to_disp).reshape(-1, 2)
            if not np.isfinite(proj).all():
                continue
            p1 = (int(round(proj[0, 0])), int(round(proj[0, 1])))
            p2 = (int(round(proj[1, 0])), int(round(proj[1, 1])))
            if abs(p1[0]) < w * 5 and abs(p1[1]) < h * 5 and abs(p2[0]) < w * 5 and abs(p2[1]) < h * 5:
                cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)

        for label, det, color in [
            ("vdv_gan", near_det, (0, 95, 255)),
            ("vdv_xa", far_det, (255, 195, 0)),
        ]:
            if det is None:
                continue
            is_jump = bool(det.get("is_jump", False))
            draw_col = (235, 70, 235) if is_jump else color
            x1 = int(round(det["box"][0] * disp_scale_x))
            y1 = int(round(det["box"][1] * disp_scale_y))
            x2 = int(round(det["box"][2] * disp_scale_x))
            y2 = int(round(det["box"][3] * disp_scale_y))
            u = int(round(det["u"] * disp_scale_x))
            v = int(round(det["v"] * disp_scale_y))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), draw_col, 2)
            if is_jump:
                av = int(round(det.get("anchor_v", det["v"]) * disp_scale_y))
                draw_dashed_line(canvas, (u, v), (u, av), (235, 70, 235), thickness=2, dash_px=5, gap_px=4)
                cv2.circle(canvas, (u, av), 5, (0, 255, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, (u, v), 4, (235, 70, 235), -1, cv2.LINE_AA)
                tag = f"{label} [JUMP] {det['score']:.2f} ({det['x_m']:.2f}m,{det['y_m']:.2f}m)"
            else:
                cv2.circle(canvas, (u, v), 5, (0, 255, 0), -1, cv2.LINE_AA)
                tag = f"{label} {det['score']:.2f} ({det['x_m']:.2f}m,{det['y_m']:.2f}m)"
            cv2.putText(
                canvas,
                tag,
                (max(4, x1), max(42, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                draw_col,
                2,
                cv2.LINE_AA,
            )

    play_str = "PAUSED" if paused else "PLAY"
    cv2.rectangle(canvas, (0, 0), (w, 34), (18, 20, 24), -1)
    t_str = f"{format_mmss(time_sec)}/{format_mmss(total_sec)}" if total_sec > 0 else f"{time_sec:.1f}s"
    hud = f"[{t_str}] {play_str} | {status_label} | SPACE:Dung  A/D:+-5s  J/L:+-30s  Q:Thoat"
    cv2.putText(canvas, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)
    return canvas


def fmt_det_csv(det: dict | None) -> list:
    if det is None:
        return [0, "", "", "", "", "", "", "", "", ""]
    x1, y1, x2, y2 = det["box"]
    return [
        1,
        f"{det['score']:.4f}",
        f"{x1:.2f}",
        f"{y1:.2f}",
        f"{x2:.2f}",
        f"{y2:.2f}",
        f"{det['u']:.2f}",
        f"{det['v']:.2f}",
        f"{det['x_m']:.4f}",
        f"{det['y_m']:.4f}",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phát trực tiếp video cầu lông nhận diện 2 VĐV + Live Heatmap chuẩn INFERNO."
    )
    parser.add_argument("--video", type=Path, required=True, help="Đường dẫn video trận cầu.")
    parser.add_argument("--model", type=Path, default=Path("outputs/model/best_model.pth"), help="File trọng số .pth.")
    parser.add_argument("--calib", type=Path, default=Path("outputs/calibration/homography.json"), help="File homography.json.")
    parser.add_argument("--output_csv", type=Path, default=Path("outputs/positions/positions.csv"), help="File CSV đầu ra.")
    parser.add_argument("--save_video", type=Path, default=None, help="Tùy chọn: lưu video side-by-side.")
    parser.add_argument("--show", action="store_true", default=True, help="Mặc định BẬT: phát trực tiếp song song.")
    parser.add_argument("--no_show", action="store_true", help="Chạy ngầm tốc độ cao để xuất CSV/video.")
    parser.add_argument("--ref_image", type=Path, default=None, help="Ảnh sân chuẩn để lọc góc máy.")
    parser.add_argument("--disable_view_filter", action="store_true", help="Tắt lọc cảnh quay.")
    parser.add_argument("--stride", type=int, default=6, help="Chạy AI 1 lần mỗi N frame (khung xen giữa dùng FastPatchTracker kéo mượt).")
    parser.add_argument("--score_thr", type=float, default=0.32, help="Ngưỡng confidence detection (chỉnh nóng bằng phím [ và ]).")
    parser.add_argument("--colormap", choices=sorted(COLORMAPS.keys()), default="inferno", help="Bảng màu Live Heatmap (mặc định: inferno giống heatmap.py).")
    parser.add_argument("--sigma_m", type=float, default=0.30, help="Độ mịn Gaussian (mét) của Live Heatmap (mặc định 0.30 cho vùng nóng sắc nét).")
    parser.add_argument("--min_size", type=int, default=None, help="Độ phân giải nhỏ model (CPU=480, GPU=800).")
    parser.add_argument("--max_size", type=int, default=None, help="Độ phân giải lớn model (CPU=854, GPU=1333).")
    parser.add_argument("--display_width", type=int, default=1280, help="Chiều rộng khung video bên trái (mặc định 920px).")
    parser.add_argument("--allow_single_player", action="store_true", help="Nếu bật, vẫn xử lý khi chỉ thấy 1 VĐV (mặc định: yêu cầu 2 VĐV toàn sân).")
    parser.add_argument("--start_sec", type=float, default=0.0, help="Giây bắt đầu.")
    parser.add_argument("--end_sec", type=float, default=None, help="Giây kết thúc.")
    parser.add_argument("--max_frames", type=int, default=None, help="Giới hạn số mẫu trích xuất (dùng ở --no_show).")
    parser.add_argument("--court_margin_x", type=float, default=1.6, help="Biên nới ngoài sân đôi theo trục X (mét).")
    parser.add_argument("--court_margin_y", type=float, default=2.4, help="Biên nới sau đường cuối sân theo trục Y (mét).")
    parser.add_argument("--max_speed_mps", type=float, default=12.0, help="Vận tốc tối đa hợp lý để lọc nhảy nhiễu (m/s).")
    parser.add_argument("--jump_base_tol_m", type=float, default=1.4, help="Sai số nền cho bộ lọc bước nhảy (mét).")
    parser.add_argument("--reset_sec", type=float, default=1.5, help="Sau thời gian mất dấu này sẽ reset bộ lọc bước nhảy.")
    parser.add_argument("--hist_thr", type=float, default=0.65, help="Ngưỡng tương quan màu HSV vùng sân.")
    parser.add_argument("--struct_thr", type=float, default=0.55, help="Ngưỡng tương quan cấu trúc toàn khung.")
    parser.add_argument("--line_thr", type=float, default=0.40, help="Ngưỡng khớp vạch trắng sân.")
    parser.add_argument("--disable_jump_filter", action="store_true", help="Tắt bộ phát hiện VĐV bật nhảy và neo tọa độ mặt sân.")
    parser.add_argument(
        "--jump_mode",
        choices=["auto", "model_only", "hybrid"],
        default="auto",
        help="Chế độ phát hiện nhảy: auto (model 5 lớp -> chỉ tin nhãn AI; model 3 lớp -> lọc chữ V), model_only, hoặc hybrid.",
    )
    parser.add_argument("--jump_score_thr", type=float, default=0.40, help="Ngưỡng điểm tin cậy cho lớp nhảy (vdv_gan_nhay / vdv_xa_nhay) từ Model AI.")
    parser.add_argument("--no_amp", action="store_true", help="Tắt AMP fp16 trên GPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.video.exists():
        sys.exit(f"[LỖI] Không tìm thấy video: {args.video}")
    if not args.model.exists():
        sys.exit(f"[LỖI] Không tìm thấy file trọng số model: {args.model}")
    if args.stride < 1:
        sys.exit("[LỖI] --stride phải >= 1.")

    calib = load_calibration(args.calib)
    h_img_to_court = np.array(calib["H_img_to_court_m"], dtype=np.float64)
    h_court_to_img = np.array(calib["H_court_m_to_img"], dtype=np.float64)
    calib_w = int(calib["image_width"])
    calib_h = int(calib["image_height"])
    dims = calib.get("court_dimensions_m", {})
    doubles_w = float(dims.get("doubles_width", 6.10))
    court_l = float(dims.get("length", 13.40))
    net_y = float(dims.get("net_y", 6.70))

    show_live = args.show and (not args.no_show)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    fast_cpu = device.type == "cpu"

    if fast_cpu:
        n_cpu = os.cpu_count() or 4
        torch.set_num_threads(max(1, n_cpu - 2))  # Chừa 2 luồng CPU cho hiển thị video mượt
        cv2.setNumThreads(2)

    # Tự khớp độ phân giải suy luận theo metadata lúc train (split.json cạnh file model) nếu người dùng không ép --min_size/--max_size
    eff_min_size = args.min_size
    eff_max_size = args.max_size
    model_split_path = args.model.parent / "split.json"
    if (eff_min_size is None or eff_max_size is None) and model_split_path.exists():
        try:
            sp_meta = json.loads(model_split_path.read_text(encoding="utf-8"))
            if eff_min_size is None and isinstance(sp_meta.get("min_size"), int):
                eff_min_size = int(sp_meta["min_size"])
            if eff_max_size is None and isinstance(sp_meta.get("max_size"), int):
                eff_max_size = int(sp_meta["max_size"])
        except Exception:
            pass

    infer_max_w = eff_max_size or (1067 if fast_cpu else 1333)
    print(
        f"[INFO] Thiết bị: {device} | fast_cpu: {fast_cpu} | infer_size: {eff_min_size or (600 if fast_cpu else 800)}x{infer_max_w} | "
        f"stride: {args.stride} | score_thr: {args.score_thr} | mode: {'PIPELINED LIVE' if show_live else 'HEADLESS'}"
    )

    try:
        state_dict = torch.load(args.model, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(args.model, map_location=device)
    cls_w = state_dict.get("roi_heads.box_predictor.cls_score.weight")
    model_num_classes = int(cls_w.shape[0]) if cls_w is not None else NUM_CLASSES
    model = build_model(
        model_num_classes,
        fast_cpu=fast_cpu,
        min_size=eff_min_size,
        max_size=eff_max_size,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    cls_note = "5 lớp (có nhận diện nhảy trực tiếp)" if model_num_classes >= 5 else "3 lớp (vdv_gan/vdv_xa + lọc nhảy động học)"
    print(f"[INFO] Đã nạp model ({cls_note}): {args.model}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"[LỖI] Không mở được video: {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = (total_frames / fps) if total_frames > 0 else 0.0
    total_sec_int = max(1, int(duration_sec))
    print(
        f"[INFO] Video: {args.video.name} | {vid_w}x{vid_h} | fps={fps:.2f} | "
        f"frames={total_frames} (~{duration_sec:.1f}s)"
    )

    disp_w = min(vid_w, max(480, int(args.display_width)))
    disp_h = int(round(vid_h * (disp_w / float(vid_w))))
    disp_scale_x = disp_w / float(vid_w)
    disp_scale_y = disp_h / float(vid_h)

    sx_to_cal = calib_w / float(vid_w)
    sy_to_cal = calib_h / float(vid_h)
    scale_cal_to_disp = np.diag([disp_w / float(calib_w), disp_h / float(calib_h), 1.0])
    h_court_to_disp = scale_cal_to_disp @ h_court_to_img
    court_lines = get_court_lines_m(dims)

    view_filter: CourtViewFilter | None = None
    ref_frame, ref_source_note = load_reference_frame(args.ref_image, calib)
    if ref_frame is not None:
        view_filter = CourtViewFilter(
            ref_frame=ref_frame,
            h_court_to_img=h_court_to_img,
            calib_w=calib_w,
            calib_h=calib_h,
            dims=dims,
            hist_thr=args.hist_thr,
            struct_thr=args.struct_thr,
            line_thr=args.line_thr,
        )
    view_filter_active = (not args.disable_view_filter) and (view_filter is not None and view_filter.enabled)
    print(
        f"[INFO] Lọc cảnh toàn sân 3 lớp: {'BẬT' if view_filter_active else 'TẮT'} "
        f"(hist>={args.hist_thr}, struct>={args.struct_thr}, line>={args.line_thr} | ref={ref_source_note})"
    )

    heat_panel: LiveHeatmapPanel | None = None
    writer: cv2.VideoWriter | None = None
    if show_live or (args.save_video is not None):
        heat_panel = LiveHeatmapPanel(dims, panel_height=disp_h, cmap_name=args.colormap, sigma_m=args.sigma_m)
        comp_w = disp_w + heat_panel.panel_w
        comp_h = disp_h
        if args.save_video is not None:
            args.save_video.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(args.save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (comp_w, comp_h)
            )
            if not writer.isOpened():
                sys.exit(f"[LỖI] Không tạo được video đầu ra: {args.save_video}")
            print(f"[INFO] Sẽ lưu video side-by-side tại: {args.save_video} ({comp_w}x{comp_h})")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_header = [
        "frame_idx", "time_sec", "is_valid_view", "hist_corr", "struct_corr",
        "near_found", "near_score", "near_x1", "near_y1", "near_x2", "near_y2", "near_u", "near_v", "near_x_m", "near_y_m",
        "far_found", "far_score", "far_x1", "far_y1", "far_x2", "far_y2", "far_u", "far_v", "far_x_m", "far_y_m",
        "near_is_jump", "far_is_jump",
    ]

    x_min = -args.court_margin_x
    x_max = doubles_w + args.court_margin_x
    y_min = -args.court_margin_y
    y_max = court_l + args.court_margin_y

    start_frame = max(0, int(round(args.start_sec * fps)))
    if total_frames > 0:
        start_frame = min(start_frame, total_frames - 1)
    end_frame = int(round(args.end_sec * fps)) if args.end_sec is not None else None
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    stats = {
        "sampled_frames": 0,
        "valid_view_frames": 0,
        "skipped_view_frames": 0,
        "near_detected_frames": 0,
        "far_detected_frames": 0,
        "both_detected_frames": 0,
        "rejected_jump_near": 0,
        "rejected_jump_far": 0,
        "near_jump_frames": 0,
        "far_jump_frames": 0,
    }

    prev_near_gate: dict | None = None
    prev_far_gate: dict | None = None
    last_both_seen_sec: float = -1e9
    require_both = not args.allow_single_player
    jump_filter_active = not args.disable_jump_filter
    use_model_only_jump = (args.jump_mode == "model_only") or (args.jump_mode == "auto" and model_num_classes >= 5)
    near_jump_flt = LookaheadJumpDetector(
        reset_sec=args.reset_sec,
        model_only=use_model_only_jump,
        model_jump_thr=args.jump_score_thr,
    )
    far_jump_flt = LookaheadJumpDetector(
        reset_sec=args.reset_sec,
        model_only=use_model_only_jump,
        model_jump_thr=args.jump_score_thr,
    )
    if jump_filter_active:
        j_mode_str = "MODEL AI 5 LỚP (chỉ tin nhãn nhảy AI, 0 đoán mò y2)" if use_model_only_jump else "HYBRID / ĐỈNH CHỮ V (model 3 lớp)"
        print(f"[INFO] Chế độ phát hiện nhảy: {j_mode_str} (thr={args.jump_score_thr:.2f})")

    @torch.inference_mode()
    def infer_keyframe(
        frame_bgr: np.ndarray,
        vf_on: bool,
        score_thr: float,
    ) -> dict:
        """Kiểm tra góc toàn sân 3 lớp -> CHỈ chạy Faster R-CNN khi đúng cảnh toàn sân."""
        t0 = time.perf_counter()
        if vf_on and view_filter is not None:
            is_valid, hist_c, struct_c, line_c = view_filter.check(frame_bgr)
        else:
            is_valid, hist_c, struct_c, line_c = True, 1.0, 1.0, 1.0

        if not is_valid:
            return {
                "is_valid": False,
                "hist": hist_c,
                "struct": struct_c,
                "line": line_c,
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty((0,), dtype=np.float32),
                "labels": np.empty((0,), dtype=np.int64),
                "inf_sec": time.perf_counter() - t0,
            }

        fh, fw = frame_bgr.shape[:2]
        if fw > infer_max_w:
            s = infer_max_w / float(fw)
            small = cv2.resize(frame_bgr, (infer_max_w, int(round(fh * s))), interpolation=cv2.INTER_LINEAR)
            inv_sx = fw / float(small.shape[1])
            inv_sy = fh / float(small.shape[0])
        else:
            small = frame_bgr
            inv_sx = inv_sy = 1.0

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model([tensor])[0]

        boxes = out["boxes"].float().cpu().numpy()
        scores = out["scores"].float().cpu().numpy()
        labels = out["labels"].cpu().numpy()

        keep = scores >= score_thr
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if inv_sx != 1.0 or inv_sy != 1.0:
            boxes[:, [0, 2]] *= inv_sx
            boxes[:, [1, 3]] *= inv_sy

        return {
            "is_valid": True,
            "hist": hist_c,
            "struct": struct_c,
            "line": line_c,
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "inf_sec": time.perf_counter() - t0,
        }

    def resolve_players(
        res: dict,
        f_idx: int,
        t_sec: float,
        csv_writer=None,
    ) -> tuple[bool, bool, dict | None, dict | None]:
        """
        Phân sân gần/xa theo tọa độ thực Y so với lưới (không mất khung khi model lộn nhãn 1/2),
        kiểm tra điều kiện 2 VĐV đánh toàn sân. (Việc lọc nhảy lookahead & ghi CSV được thực hiện
        ngay trước khi phát/xuất để dùng chính xác 2 mốc tương lai tránh báo nhầm khi chạy.)
        """
        nonlocal prev_near_gate, prev_far_gate, last_both_seen_sec
        stats["sampled_frames"] += 1

        if not res["is_valid"]:
            stats["skipped_view_frames"] += 1
            prev_near_gate = None
            prev_far_gate = None
            last_both_seen_sec = -1e9
            if csv_writer is not None:
                csv_writer.writerow([
                    f_idx, f"{t_sec:.3f}", 0, f"{res['hist']:.4f}", f"{res['struct']:.4f}",
                    *fmt_det_csv(None), *fmt_det_csv(None), 0, 0,
                ])
            return False, False, None, None

        stats["valid_view_frames"] += 1
        near_cands: list[dict] = []
        far_cands: list[dict] = []

        for box, score, label in zip(res["boxes"], res["scores"], res["labels"]):
            cls_id = int(label)
            if cls_id not in (1, 2, 3, 4):
                continue
            is_model_jump = cls_id in (3, 4)
            is_near_cls = cls_id in (1, 3)
            x1, y1, x2, y2 = [float(v) for v in box]
            bh = y2 - y1
            if bh < 0.045 * vid_h or bh > 0.72 * vid_h:
                continue
            u = 0.5 * (x1 + x2)
            v = y2
            pt_m = project_footpoint_m(u, v, h_img_to_court, sx_to_cal, sy_to_cal)
            if pt_m is None:
                continue
            x_m, y_m = pt_m
            if not (x_min <= x_m <= x_max and y_min <= y_m <= y_max):
                continue

            net_pad = 0.85  # Vùng đệm ±0.85m quanh lưới để không ném nhầm vdv_xa sát lưới sang vdv_gan
            if y_m >= net_y + net_pad:
                is_near = True
            elif y_m <= net_y - net_pad:
                is_near = False
            else:
                is_near = is_near_cls

            if is_near:
                bonus = 0.08 if is_near_cls else 0.0
                near_cands.append({
                    "box": [x1, y1, x2, y2], "score": float(score), "rank_score": float(score) + bonus,
                    "u": u, "v": v, "x_m": x_m, "y_m": y_m, "model_jump": is_model_jump,
                })
            else:
                bonus = 0.08 if (not is_near_cls) else 0.0
                far_cands.append({
                    "box": [x1, y1, x2, y2], "score": float(score), "rank_score": float(score) + bonus,
                    "u": u, "v": v, "x_m": x_m, "y_m": y_m, "model_jump": is_model_jump,
                })

        near_det = select_best_for_class(
            near_cands, prev_near_gate, t_sec, args.max_speed_mps, args.jump_base_tol_m, args.reset_sec
        )
        far_det = select_best_for_class(
            far_cands, prev_far_gate, t_sec, args.max_speed_mps, args.jump_base_tol_m + 0.4, args.reset_sec
        )

        # Dual-box handling: Faster R-CNN chạy NMS riêng từng lớp nên cùng 1 VĐV đang nhảy có thể ra cả box đứng & box nhảy.
        # Nếu box nhảy trùng vị trí (IoU >= 0.50), vượt ngưỡng jump_score_thr và sát điểm box đứng -> giữ cờ model_jump=True.
        for det, cands in ((near_det, near_cands), (far_det, far_cands)):
            if det is not None and not det.get("model_jump", False):
                overlap_jumps = [
                    c for c in cands
                    if c.get("model_jump", False) and box_iou_single(c["box"], det["box"]) >= 0.50
                ]
                if overlap_jumps:
                    top_j = max(overlap_jumps, key=lambda c: c["score"])
                    det["edge_jump_score"] = float(top_j["score"])
                    if top_j["score"] >= args.jump_score_thr and top_j["score"] >= det["score"] - 0.15:
                        det["model_jump"] = True
                        det["jump_score"] = float(top_j["score"])

        if near_cands and near_det is None:
            stats["rejected_jump_near"] += 1
        if far_cands and far_det is None:
            stats["rejected_jump_far"] += 1

        if near_det is not None and far_det is not None:
            if box_iou_single(near_det["box"], far_det["box"]) > 0.65:
                if near_det["score"] >= far_det["score"]:
                    far_det = None
                else:
                    near_det = None

        if near_det is not None and far_det is not None:
            last_both_seen_sec = t_sec
            stats["both_detected_frames"] += 1

        # Yêu cầu có đủ 2 VĐV trên sân (cho phép hụt thoáng 1 bên <= 1.5s khi 2 người chồng hình ở lưới)
        if require_both:
            in_rally_grace = (0.0 <= (t_sec - last_both_seen_sec) <= 1.5)
            is_active_rally = (near_det is not None and far_det is not None) or (
                in_rally_grace and (near_det is not None or far_det is not None)
            )
        else:
            is_active_rally = (near_det is not None) or (far_det is not None)

        if is_active_rally:
            if near_det is not None:
                prev_near_gate = {
                    "x_m": near_det["x_m"], "y_m": near_det["y_m"], "time_sec": t_sec,
                    "u": near_det["u"], "y1": near_det["box"][1], "y2": near_det["box"][3],
                    "h": max(1.0, near_det["box"][3] - near_det["box"][1]),
                }
                stats["near_detected_frames"] += 1
            if far_det is not None:
                prev_far_gate = {
                    "x_m": far_det["x_m"], "y_m": far_det["y_m"], "time_sec": t_sec,
                    "u": far_det["u"], "y1": far_det["box"][1], "y2": far_det["box"][3],
                    "h": max(1.0, far_det["box"][3] - far_det["box"][1]),
                }
                stats["far_detected_frames"] += 1
            if csv_writer is not None:
                csv_writer.writerow([
                    f_idx, f"{t_sec:.3f}", 1, f"{res['hist']:.4f}", f"{res['struct']:.4f}",
                    *fmt_det_csv(near_det), *fmt_det_csv(far_det),
                    1 if (near_det and near_det.get("is_jump")) else 0,
                    1 if (far_det and far_det.get("is_jump")) else 0,
                ])
        else:
            if csv_writer is not None:
                csv_writer.writerow([
                    f_idx, f"{t_sec:.3f}", 0, f"{res['hist']:.4f}", f"{res['struct']:.4f}",
                    *fmt_det_csv(None), *fmt_det_csv(None), 0, 0,
                ])

        return True, is_active_rally, near_det, far_det

    def finalize_with_lookahead(
        f_idx: int,
        t_sec: float,
        res: dict,
        state: tuple[bool, bool, dict | None, dict | None],
        future_entries: list[tuple[float, tuple[bool, bool, dict | None, dict | None]]],
        csv_writer,
    ) -> tuple[bool, bool, dict | None, dict | None]:
        """Áp dụng LookaheadJumpDetector (nhìn trước 1-2 mốc) rồi ghi dòng CSV chuẩn."""
        is_valid_v, is_active_r, nd, fd = state
        if not is_valid_v or not is_active_r:
            near_jump_flt.reset()
            far_jump_flt.reset()
            csv_writer.writerow([
                f_idx, f"{t_sec:.3f}", 0, f"{res['hist']:.4f}", f"{res['struct']:.4f}",
                *fmt_det_csv(None), *fmt_det_csv(None), 0, 0,
            ])
            return is_valid_v, False, None, None

        if jump_filter_active:
            fut_near = [(ft, fst[2]) for ft, fst in future_entries if fst[1]]
            fut_far = [(ft, fst[3]) for ft, fst in future_entries if fst[1]]
            nd = near_jump_flt.process(nd, t_sec, fut_near)
            fd = far_jump_flt.process(fd, t_sec, fut_far)
            if nd is not None and nd.get("is_jump"):
                stats["near_jump_frames"] += 1
            if fd is not None and fd.get("is_jump"):
                stats["far_jump_frames"] += 1

        csv_writer.writerow([
            f_idx, f"{t_sec:.3f}", 1, f"{res['hist']:.4f}", f"{res['struct']:.4f}",
            *fmt_det_csv(nd), *fmt_det_csv(fd),
            1 if (nd and nd.get("is_jump")) else 0,
            1 if (fd and fd.get("is_jump")) else 0,
        ])
        return True, True, nd, fd

    def read_chunk(start_idx: int, chunk_len: int) -> tuple[list[tuple[int, float, np.ndarray]], int]:
        """Đọc 1 đoạn ngắn chunk_len khung hình liên tiếp (luôn chạy trên main thread an toàn)."""
        frames: list[tuple[int, float, np.ndarray]] = []
        idx = start_idx
        for _ in range(chunk_len):
            if end_frame is not None and idx >= end_frame:
                break
            ok_ret, fr = cap.read()
            if not ok_ret or fr is None:
                break
            frames.append((idx, idx / fps, fr))
            idx += 1
        return frames, idx

    t_start = time.time()

    # ==========================================================================
    # CHẾ ĐỘ 1: PIPELINED LIVE (KHUNG BÁM 0 LAG + KHÔNG GIẬT + LIVE HEATMAP INFERNO)
    # ==========================================================================
    if show_live:
        win_name = "Badminton Live Tracking & INFERNO Heatmap (SPACE/A/D/J/L/V/C/[/]/Q)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, disp_w + heat_panel.panel_w, disp_h)

        seek_req: list[int | None] = [None]
        updating_bar = [False]
        last_bar_sec = -1

        def on_trackbar(sec_val: int) -> None:
            if not updating_bar[0]:
                seek_req[0] = int(round(sec_val * fps))

        cv2.createTrackbar("Tua (giay)", win_name, 0, total_sec_int, on_trackbar)
        init_sec = min(int(start_frame / fps), total_sec_int)
        updating_bar[0] = True
        cv2.setTrackbarPos("Tua (giay)", win_name, init_sec)
        updating_bar[0] = False
        last_bar_sec = init_sec

        chunk_len = max(1, int(args.stride))
        vf_on = view_filter_active
        cur_thr = float(args.score_thr)
        paused = False
        stop_flag = False

        print(
            "[INFO] Đang mở cửa sổ Live (0-lag Pipelined)! Phím tắt (tắt gõ tiếng Việt):\n"
            "  SPACE: Dừng/Chạy | A/D: Tua ±5s | J/L: Tua ±30s | Thanh kéo: Tua bất kỳ\n"
            "  V: Bật/Tắt lọc cảnh | [ / ]: Giảm/Tăng ngưỡng tin cậy | C: Xóa Heatmap | Q: Thoát"
        )

        job_in_ev = threading.Event()
        job_done_ev = threading.Event()
        stop_worker_ev = threading.Event()
        worker_box: dict = {"frame": None, "vf_on": vf_on, "thr": cur_thr, "result": None}

        def bg_infer_loop() -> None:
            while not stop_worker_ev.is_set():
                if not job_in_ev.wait(timeout=0.05):
                    continue
                job_in_ev.clear()
                if stop_worker_ev.is_set():
                    break
                fr = worker_box["frame"]
                if fr is not None:
                    worker_box["result"] = infer_keyframe(fr, worker_box["vf_on"], worker_box["thr"])
                job_done_ev.set()

        bg_thread = threading.Thread(target=bg_infer_loop, daemon=True)
        bg_thread.start()

        def start_bg_job(frame_bgr: np.ndarray) -> None:
            job_done_ev.clear()
            worker_box["frame"] = frame_bgr
            worker_box["vf_on"] = vf_on
            worker_box["thr"] = cur_thr
            worker_box["result"] = None
            job_in_ev.set()

        def wait_bg_job() -> dict:
            while not job_done_ev.is_set():
                job_done_ev.wait(timeout=0.02)
            return worker_box["result"]

        inf_hist: deque[float] = deque(maxlen=10)
        target_dt = 1.0 / max(fps, 1.0)
        frame_cursor = start_frame

        last_composite: np.ndarray | None = None
        cur_frame_idx_shown = start_frame
        cur_raw_shown: np.ndarray | None = None
        cur_time_shown = start_frame / fps

        def sync_bar(sec_f: float) -> None:
            nonlocal last_bar_sec
            sec_i = max(0, min(int(sec_f), total_sec_int))
            if sec_i != last_bar_sec:
                updating_bar[0] = True
                cv2.setTrackbarPos("Tua (giay)", win_name, sec_i)
                updating_bar[0] = False
                last_bar_sec = sec_i

        def handle_key(wait_ms: int) -> str:
            nonlocal paused, stop_flag, vf_on, cur_thr
            key = cv2.waitKey(max(1, wait_ms)) & 0xFF
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
                stop_flag = True
                return "quit"
            if seek_req[0] is not None:
                return "seek"
            if key == 32:
                paused = not paused
            elif key in (ord("d"), ord("D")):
                seek_req[0] = cur_frame_idx_shown + int(round(5.0 * fps))
                return "seek"
            elif key in (ord("a"), ord("A")):
                seek_req[0] = cur_frame_idx_shown - int(round(5.0 * fps))
                return "seek"
            elif key in (ord("l"), ord("L")):
                seek_req[0] = cur_frame_idx_shown + int(round(30.0 * fps))
                return "seek"
            elif key in (ord("j"), ord("J")):
                seek_req[0] = cur_frame_idx_shown - int(round(30.0 * fps))
                return "seek"
            elif key in (ord("c"), ord("C")):
                if heat_panel is not None:
                    heat_panel.reset_heat()
                return "recheck"
            elif key in (ord("v"), ord("V")):
                if view_filter is not None and view_filter.enabled:
                    vf_on = not vf_on
                    print(f"[INFO] Lọc cảnh toàn sân -> {'BẬT' if vf_on else 'TẮT'}")
                return "recheck"
            elif key == ord("["):
                cur_thr = max(0.10, round(cur_thr - 0.05, 2))
                print(f"[INFO] score_thr -> {cur_thr:.2f}")
                return "recheck"
            elif key == ord("]"):
                cur_thr = min(0.90, round(cur_thr + 0.05, 2))
                print(f"[INFO] score_thr -> {cur_thr:.2f}")
                return "recheck"
            return ""

        winmm_active = False
        if sys.platform.startswith("win"):
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                winmm_active = True
            except Exception:
                pass

        try:
            with args.output_csv.open("w", encoding="utf-8", newline="") as f_csv:
                csv_writer = csv.writer(f_csv)
                csv_writer.writerow(csv_header)

                def prime_pipe_chunks(n_slots: int = 4) -> deque:
                    """Nạp sẵn 4 đoạn liên tiếp [cur, next1, next2, next3] để khóa trọn cả khung rìa cất cánh & tiếp đất."""
                    nonlocal frame_cursor
                    q: deque = deque()
                    for _ in range(n_slots):
                        ch, frame_cursor = read_chunk(frame_cursor, chunk_len)
                        if not ch:
                            break
                        res_i = infer_keyframe(ch[0][2], vf_on, cur_thr)
                        if res_i["is_valid"]:
                            inf_hist.append(res_i["inf_sec"])
                        st_i = resolve_players(res_i, ch[0][0], ch[0][1], csv_writer=None)
                        q.append((ch, res_i, st_i))
                    return q

                pipe_q = prime_pipe_chunks(4)
                future_chunk: list[tuple[int, float, np.ndarray]] = []
                bg_running = False
                last_good_near: tuple[float, dict] | None = None
                last_good_far: tuple[float, dict] | None = None
                next_deadline = time.perf_counter()

                while not stop_flag:
                    # 1. Xử lý yêu cầu tua video
                    if seek_req[0] is not None:
                        if bg_running:
                            wait_bg_job()
                            bg_running = False
                        target = seek_req[0]
                        target = max(0, min(target, total_frames - 1)) if total_frames > 0 else max(0, target)
                        seek_req[0] = None

                        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                        frame_cursor = target
                        prev_near_gate = None
                        prev_far_gate = None
                        last_both_seen_sec = -1e9
                        near_jump_flt.reset()
                        far_jump_flt.reset()
                        last_good_near = None
                        last_good_far = None
                        if heat_panel is not None:
                            heat_panel.clear_trails()

                        pipe_q = prime_pipe_chunks(4)
                        future_chunk = []
                        next_deadline = time.perf_counter()
                        if not pipe_q:
                            paused = True
                        continue

                    # 2. Hết video -> giữ cửa sổ mở để xem Heatmap / tua lại
                    if not pipe_q:
                        paused = True
                        if last_composite is not None:
                            cv2.imshow(win_name, last_composite)
                        handle_key(25)
                        continue

                    # 3. Lấy cur từ đầu hàng đợi và dùng 2 mốc tương lai (next1, next2) kiểm chứng nhảy chữ V
                    cur_chunk, cur_res, raw_cur_state = pipe_q.popleft()
                    f0_idx, f0_sec, _ = cur_chunk[0]
                    fut_for_cur = [(it[0][0][1], it[2]) for it in list(pipe_q)[:3]]
                    cur_state = finalize_with_lookahead(f0_idx, f0_sec, cur_res, raw_cur_state, fut_for_cur, csv_writer)
                    is_valid_view, is_active_rally, near_det, far_det = cur_state

                    if is_active_rally:
                        if near_det is not None:
                            last_good_near = (f0_sec, near_det)
                        if far_det is not None:
                            last_good_far = (f0_sec, far_det)
                        if heat_panel is not None:
                            heat_panel.add_points(near_det, far_det)
                    else:
                        last_good_near = None
                        last_good_far = None
                        if heat_panel is not None:
                            heat_panel.clear_trails()

                    # Nếu 1 VĐV bị che thoáng 1 mẫu trong rally, tạm giữ vị trí gần nhất (<= 0.75s)
                    near_start = near_det
                    if near_start is None and is_active_rally and last_good_near is not None and (f0_sec - last_good_near[0]) <= 0.75:
                        near_start = last_good_near[1]
                    far_start = far_det
                    if far_start is None and is_active_rally and last_good_far is not None and (f0_sec - last_good_far[0]) <= 0.75:
                        far_start = last_good_far[1]

                    # Xem trước next1 (đã neo nhảy nếu next1 sắp bật nhảy) để chấm Live Heatmap không bị giật
                    if pipe_q and pipe_q[0][2][1]:
                        n1_t = pipe_q[0][0][0][1]
                        n1_st = pipe_q[0][2]
                        after_n1_n = [(it[0][0][1], it[2][2]) for it in list(pipe_q)[1:4] if it[2][1]]
                        after_n1_f = [(it[0][0][1], it[2][3]) for it in list(pipe_q)[1:4] if it[2][1]]
                        if jump_filter_active:
                            near_end = near_jump_flt.peek_next(n1_st[2], n1_t, after_n1_n)
                            far_end = far_jump_flt.peek_next(n1_st[3], n1_t, after_n1_f)
                        else:
                            near_end, far_end = n1_st[2], n1_st[3]
                    else:
                        near_end, far_end = None, None

                    # Đọc trước future_chunk và chạy AI nền song song trong lúc phát cur_chunk
                    future_chunk, frame_cursor = read_chunk(frame_cursor, chunk_len)
                    if future_chunk:
                        start_bg_job(future_chunk[0][2])
                        bg_running = True
                    else:
                        bg_running = False

                    # Canh nhịp bám đúng 1.0x tốc độ gốc theo đồng hồ thực (chỉ giãn nhẹ khi AI vượt ngưỡng)
                    if is_valid_view and inf_hist:
                        avg_inf = sum(inf_hist) / len(inf_hist)
                        pace_dt = max(target_dt, min(0.065, avg_inf / float(max(1, len(cur_chunk)))))
                    else:
                        pace_dt = target_dt

                    # 4. Phát mượt cur_chunk (nội suy tuyến tính thẳng từ AI đầu đoạn -> AI cuối đoạn, 0 văng khung!)
                    interrupted = False
                    n_cur = max(1, len(cur_chunk))
                    for ci, (f_idx, t_sec, fr_bgr) in enumerate(cur_chunk):
                        while paused and not stop_flag:
                            if last_composite is not None:
                                cv2.imshow(win_name, last_composite)
                            ev = handle_key(25)
                            next_deadline = time.perf_counter()
                            if ev in ("quit", "seek"):
                                interrupted = True
                                break
                            if ev == "recheck" and cur_raw_shown is not None:
                                tmp_res = infer_keyframe(cur_raw_shown, vf_on, cur_thr)
                                iv, ia, nd_t, fd_t = resolve_players(tmp_res, cur_frame_idx_shown, cur_time_shown, csv_writer=None)
                                st_txt, st_col = (
                                    (f"ACTIVE 2P (h={tmp_res['hist']:.2f},s={tmp_res['struct']:.2f},l={tmp_res['line']:.2f})", (0, 220, 80))
                                    if ia else
                                    (f"SKIP: {'CHO 2 VDV' if iv else 'NON-COURT'} (h={tmp_res['hist']:.2f},s={tmp_res['struct']:.2f},l={tmp_res['line']:.2f})", (0, 120, 255))
                                )
                                d_fr = cv2.resize(cur_raw_shown, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                                lv = draw_video_overlay(d_fr, disp_scale_x, disp_scale_y, h_court_to_disp, court_lines,
                                                        st_txt, st_col, ia, nd_t, fd_t, cur_time_shown, duration_sec, paused=True)
                                rp = heat_panel.render(nd_t, fd_t, ia, vf_on, cur_thr)
                                last_composite = np.hstack([lv, rp])
                        if interrupted or stop_flag:
                            break

                        cur_frame_idx_shown = f_idx
                        cur_time_shown = t_sec
                        cur_raw_shown = fr_bgr

                        if is_active_rally:
                            alpha = ci / float(n_cur)
                            nd_show = interp_det(near_start, near_end, alpha, h_img_to_court, sx_to_cal, sy_to_cal)
                            fd_show = interp_det(far_start, far_end, alpha, h_img_to_court, sx_to_cal, sy_to_cal)
                        else:
                            nd_show, fd_show = None, None

                        if is_active_rally:
                            st_txt = f"ACTIVE 2P (h={cur_res['hist']:.2f},s={cur_res['struct']:.2f},l={cur_res['line']:.2f})"
                            st_col = (0, 220, 80)
                        elif is_valid_view:
                            st_txt = f"SKIP: CHO 2 VDV (h={cur_res['hist']:.2f},s={cur_res['struct']:.2f},l={cur_res['line']:.2f})"
                            st_col = (0, 190, 255)
                        else:
                            st_txt = f"SKIP: NON-COURT (h={cur_res['hist']:.2f},s={cur_res['struct']:.2f},l={cur_res['line']:.2f})"
                            st_col = (0, 95, 255)

                        disp_fr = (
                            fr_bgr
                            if (vid_w == disp_w and vid_h == disp_h)
                            else cv2.resize(fr_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                        )
                        left_vis = draw_video_overlay(
                            disp_fr,
                            disp_scale_x,
                            disp_scale_y,
                            h_court_to_disp,
                            court_lines,
                            st_txt,
                            st_col,
                            is_active_rally,
                            nd_show,
                            fd_show,
                            t_sec,
                            duration_sec,
                            paused=paused,
                        )
                        right_panel = heat_panel.render(nd_show, fd_show, is_active_rally, vf_on, cur_thr)
                        composite = np.hstack([left_vis, right_panel])
                        last_composite = composite

                        if writer is not None:
                            writer.write(composite)
                        cv2.imshow(win_name, composite)
                        sync_bar(t_sec)

                        next_deadline += pace_dt
                        remain_ms = int(round((next_deadline - time.perf_counter()) * 1000.0))
                        if remain_ms < -150:
                            next_deadline = time.perf_counter()
                            remain_ms = 1
                        ev = handle_key(max(1, remain_ms))
                        if ev in ("quit", "seek"):
                            interrupted = True
                            break

                    if interrupted or stop_flag:
                        continue

                    # 5. Đẩy kết quả AI nền (future_chunk) vào cuối hàng đợi 3-slot lookahead
                    if bg_running and future_chunk:
                        fut_res = wait_bg_job()
                        bg_running = False
                        if fut_res is not None:
                            if fut_res["is_valid"]:
                                inf_hist.append(fut_res["inf_sec"])
                            fut_state = resolve_players(fut_res, future_chunk[0][0], future_chunk[0][1], csv_writer=None)
                            pipe_q.append((future_chunk, fut_res, fut_state))
                    else:
                        bg_running = False
        finally:
            if winmm_active:
                try:
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass
            stop_worker_ev.set()
            job_in_ev.set()
            bg_thread.join(timeout=2.0)
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

    # ==========================================================================
    # CHẾ ĐỘ 2: HEADLESS (--no_show) — CHẠY NGẦM XUẤT CSV / VIDEO (CÓ LOOKAHEAD NHẢY)
    # ==========================================================================
    else:
        frame_cursor = start_frame
        hl_q: deque = deque()
        last_good_near_hl: tuple[float, dict] | None = None
        last_good_far_hl: tuple[float, dict] | None = None
        chunk_len = max(1, int(args.stride))

        def flush_one_headless(csv_writer) -> None:
            nonlocal last_good_near_hl, last_good_far_hl
            cur_chunk, cur_res, raw_st = hl_q.popleft()
            f0_idx, f0_sec, _ = cur_chunk[0]
            fut_entries = [(it[0][0][1], it[2]) for it in list(hl_q)[:3]]
            is_valid_v, is_active_r, nd, fd = finalize_with_lookahead(
                f0_idx, f0_sec, cur_res, raw_st, fut_entries, csv_writer
            )
            if is_active_r:
                if nd is not None:
                    last_good_near_hl = (f0_sec, nd)
                if fd is not None:
                    last_good_far_hl = (f0_sec, fd)
                if heat_panel is not None:
                    heat_panel.add_points(nd, fd)
            else:
                last_good_near_hl = None
                last_good_far_hl = None
                if heat_panel is not None:
                    heat_panel.clear_trails()

            if writer is not None and heat_panel is not None:
                near_start = nd
                if near_start is None and is_active_r and last_good_near_hl is not None and (f0_sec - last_good_near_hl[0]) <= 0.75:
                    near_start = last_good_near_hl[1]
                far_start = fd
                if far_start is None and is_active_r and last_good_far_hl is not None and (f0_sec - last_good_far_hl[0]) <= 0.75:
                    far_start = last_good_far_hl[1]

                if hl_q and hl_q[0][2][1]:
                    n1_t = hl_q[0][0][0][1]
                    n1_st = hl_q[0][2]
                    after_n1_n = [(it[0][0][1], it[2][2]) for it in list(hl_q)[1:4] if it[2][1]]
                    after_n1_f = [(it[0][0][1], it[2][3]) for it in list(hl_q)[1:4] if it[2][1]]
                    if jump_filter_active:
                        near_end = near_jump_flt.peek_next(n1_st[2], n1_t, after_n1_n)
                        far_end = far_jump_flt.peek_next(n1_st[3], n1_t, after_n1_f)
                    else:
                        near_end, far_end = n1_st[2], n1_st[3]
                else:
                    near_end, far_end = None, None

                if is_active_r:
                    st_txt, st_col = f"ACTIVE 2P (h={cur_res['hist']:.2f},s={cur_res['struct']:.2f})", (0, 220, 80)
                elif is_valid_v:
                    st_txt, st_col = "SKIP: CHO 2 VDV", (0, 190, 255)
                else:
                    st_txt, st_col = "SKIP: NON-COURT", (0, 95, 255)

                n_cur = max(1, len(cur_chunk))
                for ci, (_fi, ts, fr_bgr) in enumerate(cur_chunk):
                    if is_active_r:
                        alpha = ci / float(n_cur)
                        nd_s = interp_det(near_start, near_end, alpha, h_img_to_court, sx_to_cal, sy_to_cal)
                        fd_s = interp_det(far_start, far_end, alpha, h_img_to_court, sx_to_cal, sy_to_cal)
                    else:
                        nd_s, fd_s = None, None
                    disp_fr = (
                        fr_bgr
                        if (vid_w == disp_w and vid_h == disp_h)
                        else cv2.resize(fr_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
                    )
                    left_vis = draw_video_overlay(
                        disp_fr, disp_scale_x, disp_scale_y, h_court_to_disp, court_lines,
                        st_txt, st_col, is_active_r, nd_s, fd_s, ts, duration_sec, paused=False
                    )
                    right_panel = heat_panel.render(nd_s, fd_s, is_active_r, view_filter_active, args.score_thr)
                    writer.write(np.hstack([left_vis, right_panel]))

        try:
            with args.output_csv.open("w", encoding="utf-8", newline="") as f_csv:
                csv_writer = csv.writer(f_csv)
                csv_writer.writerow(csv_header)

                while True:
                    if end_frame is not None and frame_cursor >= end_frame:
                        break
                    if args.max_frames is not None and stats["sampled_frames"] >= args.max_frames:
                        break

                    if writer is not None:
                        ch, frame_cursor = read_chunk(frame_cursor, chunk_len)
                        if not ch:
                            break
                        f_idx0, t_sec0, frame0 = ch[0]
                    else:
                        ok_ret, frame0 = cap.read()
                        if not ok_ret or frame0 is None:
                            break
                        f_idx0 = frame_cursor
                        t_sec0 = f_idx0 / fps
                        ch = [(f_idx0, t_sec0, None)]
                        frame_cursor += 1
                        # Bỏ qua nhanh các frame trung gian bằng grab() khi không xuất video
                        for _ in range(chunk_len - 1):
                            if end_frame is not None and frame_cursor >= end_frame:
                                break
                            if not cap.grab():
                                frame_cursor = end_frame if end_frame is not None else (total_frames or frame_cursor)
                                break
                            frame_cursor += 1

                    res = infer_keyframe(frame0, view_filter_active, args.score_thr)
                    st = resolve_players(res, f_idx0, t_sec0, csv_writer=None)
                    hl_q.append((ch, res, st))

                    if len(hl_q) >= 4:
                        flush_one_headless(csv_writer)

                    if stats["sampled_frames"] % 50 == 0 or stats["sampled_frames"] == 1:
                        elapsed = max(time.time() - t_start, 1e-6)
                        print(
                            f"  ... processed {stats['sampled_frames']} samples "
                            f"(t={t_sec0:.1f}s) | valid={stats['valid_view_frames']} | "
                            f"{stats['sampled_frames'] / elapsed:.1f} samples/s"
                        )

                while hl_q:
                    flush_one_headless(csv_writer)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

    elapsed_total = max(time.time() - t_start, 1e-6)
    valid_n = max(stats["valid_view_frames"], 1)
    summary = {
        "video": str(args.video),
        "model": str(args.model),
        "calib": str(args.calib),
        "output_csv": str(args.output_csv),
        "save_video": str(args.save_video) if args.save_video else None,
        "device": str(device),
        "fast_cpu": fast_cpu,
        "model_num_classes": model_num_classes,
        "jump_mode": ("disabled" if not jump_filter_active else ("model_only" if use_model_only_jump else "hybrid")),
        "fps": round(fps, 3),
        "stride": args.stride,
        "score_thr": args.score_thr,
        "start_sec": args.start_sec,
        "end_sec": args.end_sec,
        "view_filter_source": ref_source_note,
        "elapsed_sec": round(elapsed_total, 2),
        "throughput_samples_per_sec": round(stats["sampled_frames"] / elapsed_total, 2),
        **stats,
        "near_detect_rate_on_valid": round(stats["near_detected_frames"] / valid_n, 4),
        "far_detect_rate_on_valid": round(stats["far_detected_frames"] / valid_n, 4),
        "both_detect_rate_on_valid": round(stats["both_detected_frames"] / valid_n, 4),
    }
    summary_path = args.output_csv.with_name(f"{args.output_csv.stem}_summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n[DONE]")
    print(f"  - Elapsed: {elapsed_total:.1f}s ({summary['throughput_samples_per_sec']} samples/s)")
    print(
        f"  - Valid / sampled: {stats['valid_view_frames']}/{stats['sampled_frames']} "
        f"(skipped non-court: {stats['skipped_view_frames']})"
    )
    print(
        f"  - Detect rate (on valid): "
        f"vdv_gan={summary['near_detect_rate_on_valid']*100:.1f}%, "
        f"vdv_xa={summary['far_detect_rate_on_valid']*100:.1f}%, "
        f"both={summary['both_detect_rate_on_valid']*100:.1f}%"
    )
    print(f"  - Rejected jumps: gan={stats['rejected_jump_near']}, xa={stats['rejected_jump_far']}")
    print(f"  - Detected airborne jumps (anchored): gan={stats['near_jump_frames']}, xa={stats['far_jump_frames']}")
    print(f"  - CSV:     {args.output_csv}")
    print(f"  - Summary: {summary_path}")
    if args.save_video:
        print(f"  - Preview video: {args.save_video}")


if __name__ == "__main__":
    main()