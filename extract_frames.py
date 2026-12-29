#!/usr/bin/env python3
"""
Trích xuất ngẫu nhiên khung hình từ video cầu lông truyền hình.
- Hỗ trợ truyền vào 1 file video hoặc 1 thư mục chứa nhiều trận.
- Lưu ảnh theo từng thư mục trận, tên file duy nhất để tiện gán nhãn COCO
  và chia train/val/test theo trận ở bước train.py.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import sys
from pathlib import Path

import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def sanitize_match_id(stem: str, fallback: str, max_len: int = 40) -> str:
    """Chuẩn hóa tên trận thành chuỗi ASCII an toàn và ngắn gọn cho Windows."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_-")
    return cleaned if cleaned else fallback


def find_videos(input_path: Path) -> list[Path]:
    """Tìm tất cả video hợp lệ từ 1 file hoặc 1 thư mục."""
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn đầu vào: {input_path}")

    if input_path.is_file():
        return [input_path]

    videos = [
        p for p in sorted(input_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return videos


def count_frames_fallback(cap: cv2.VideoCapture) -> int:
    """Đếm khung hình bằng grab() (không giải mã pixel) khi metadata video trả về 0."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    count = 0
    while cap.grab():
        count += 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return count


def save_jpg(path: Path, frame, quality: int = 95) -> bool:
    """Lưu ảnh JPG an toàn với cả đường dẫn chứa ký tự Unicode trên Windows."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def extract_from_video(
    video_path: Path,
    match_id: str,
    output_dir: Path,
    num_frames: int,
    skip_start_sec: float,
    skip_end_sec: float,
    jpg_quality: int,
    rng: random.Random,
) -> list[dict]:
    """Trích ngẫu nhiên tối đa num_frames ảnh từ một video trận đấu."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[LỖI] Không mở được video: {video_path}", file=sys.stderr)
        return []

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 0.0
            print(f"[CẢNH BÁO] {match_id}: FPS không xác định, time_sec sẽ ghi -1.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            print(f"[INFO] {match_id}: Metadata không có tổng số khung, đang đếm lại...")
            total_frames = count_frames_fallback(cap)

        if total_frames <= 0:
            print(f"[LỖI] {match_id}: Không đọc được khung hình nào.", file=sys.stderr)
            return []

        start_idx = int(round(skip_start_sec * fps)) if fps > 0 else 0
        end_offset = int(round(skip_end_sec * fps)) if fps > 0 else 0
        end_idx = total_frames - end_offset

        start_idx = max(0, min(start_idx, total_frames))
        end_idx = max(start_idx, min(end_idx, total_frames))
        available = end_idx - start_idx

        if available <= 0:
            print(
                f"[CẢNH BÁO] {match_id}: Khoảng khung hợp lệ rỗng "
                f"(total={total_frames}, skip_start={skip_start_sec}s, skip_end={skip_end_sec}s).",
                file=sys.stderr,
            )
            return []

        target_count = min(num_frames, available)
        if target_count < num_frames:
            print(
                f"[CẢNH BÁO] {match_id}: Chỉ có {available} khung khả dụng, "
                f"sẽ trích {target_count} ảnh thay vì {num_frames}."
            )

        match_dir = output_dir / match_id
        match_dir.mkdir(parents=True, exist_ok=True)

        records: list[dict] = []
        tried: set[int] = set()
        current_end = end_idx
        near_eof_threshold = start_idx + int(0.9 * available)

        # Lượt đầu lấy mẫu đúng target_count; nếu một số seek lỗi gần cuối video thì bù thêm
        initial_indices = sorted(rng.sample(range(start_idx, current_end), target_count))
        pending = initial_indices
        tried.update(initial_indices)

        max_rounds = 4
        for round_idx in range(max_rounds):
            if not pending or len(records) >= target_count:
                break

            for frame_idx in pending:
                if len(records) >= target_count:
                    break

                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    if frame_idx >= near_eof_threshold:
                        current_end = min(current_end, frame_idx)
                    continue

                filename = f"{match_id}__f{frame_idx:06d}.jpg"
                out_path = match_dir / filename
                if not save_jpg(out_path, frame, quality=jpg_quality):
                    print(f"[CẢNH BÁO] Lưu ảnh thất bại: {out_path}", file=sys.stderr)
                    continue

                h, w = frame.shape[:2]
                time_sec = round(frame_idx / fps, 3) if fps > 0 else -1.0
                records.append(
                    {
                        "image_path": f"{match_id}/{filename}",
                        "match_id": match_id,
                        "video_file": video_path.name,
                        "frame_idx": frame_idx,
                        "time_sec": time_sec,
                        "width": w,
                        "height": h,
                    }
                )

            deficit = target_count - len(records)
            if deficit <= 0 or current_end <= start_idx:
                break

            # Bù thêm ngẫu nhiên ở các lượt sau nếu có frame bị lỗi seek
            if round_idx < max_rounds - 1:
                new_indices: list[int] = []
                attempts = 0
                max_attempts = max(deficit * 10, 50)
                while len(new_indices) < deficit and attempts < max_attempts:
                    attempts += 1
                    cand = rng.randint(start_idx, current_end - 1)
                    if cand not in tried:
                        tried.add(cand)
                        new_indices.append(cand)
                pending = sorted(new_indices)

        records.sort(key=lambda r: r["frame_idx"])
        dur_str = f"{total_frames / fps:.1f}s" if fps > 0 else "N/A"
        print(
            f"[OK] {match_id} ({video_path.name}): "
            f"fps={fps:.2f}, total={total_frames}, duration={dur_str} "
            f"-> đã trích {len(records)}/{target_count} ảnh."
        )
        return records
    finally:
        cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất ngẫu nhiên khoảng N khung hình mỗi trận cầu lông."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Đường dẫn tới 1 file video hoặc thư mục chứa các video trận đấu.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/frames"),
        help="Thư mục lưu ảnh và file chỉ mục frames_index.csv (mặc định: data/frames).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=250,
        help="Số lượng ảnh ngẫu nhiên mỗi trận (mặc định: 250).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên để tái lập kết quả (mặc định: 42).",
    )
    parser.add_argument(
        "--skip_start_sec",
        type=float,
        default=0.0,
        help="Bỏ qua N giây đầu video (ví dụ intro/khởi động).",
    )
    parser.add_argument(
        "--skip_end_sec",
        type=float,
        default=0.0,
        help="Bỏ qua N giây cuối video (ví dụ phỏng vấn/trao giải).",
    )
    parser.add_argument(
        "--jpg_quality",
        type=int,
        default=95,
        help="Chất lượng ảnh JPG từ 1 đến 100 (mặc định: 95).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.num_frames <= 0:
        sys.exit("[LỖI] --num_frames phải > 0.")
    if args.skip_start_sec < 0 or args.skip_end_sec < 0:
        sys.exit("[LỖI] --skip_start_sec và --skip_end_sec phải >= 0.")
    if not (1 <= args.jpg_quality <= 100):
        sys.exit("[LỖI] --jpg_quality phải nằm trong khoảng [1, 100].")

    videos = find_videos(args.input)
    if not videos:
        sys.exit(f"[LỖI] Không tìm thấy file video nào trong: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    all_records: list[dict] = []
    used_ids: set[str] = set()

    for idx, video_path in enumerate(videos, start=1):
        base_id = sanitize_match_id(video_path.stem, fallback=f"match_{idx:02d}")
        match_id = base_id
        suffix = 2
        while match_id in used_ids:
            match_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(match_id)

        records = extract_from_video(
            video_path=video_path,
            match_id=match_id,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            skip_start_sec=args.skip_start_sec,
            skip_end_sec=args.skip_end_sec,
            jpg_quality=args.jpg_quality,
            rng=rng,
        )
        all_records.extend(records)

    index_path = args.output_dir / "frames_index.csv"
    fieldnames = [
        "image_path",
        "match_id",
        "video_file",
        "frame_idx",
        "time_sec",
        "width",
        "height",
    ]
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
