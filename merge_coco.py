#!/usr/bin/env python3
"""
Chuẩn hóa và gộp nhiều file nhãn COCO JSON từ CVAT (hỗ trợ cả 2 lớp đứng cũ lẫn 4 lớp có nhảy):
  1: vdv_gan
  2: vdv_xa
  3: vdv_gan_nhay  (tùy chọn, tự động bật nếu có trong dữ liệu)
  4: vdv_xa_nhay   (tùy chọn, tự động bật nếu có trong dữ liệu)

Ví dụ chạy gộp thêm dữ liệu nhảy:
  python merge_coco.py \
    --inputs data/annotations/instances_160.json data/annotations/instances_493.json data/annotations/instances_jumps.json \
    --output data/annotations/instances_merged_jump.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

NAME_TO_STD_ID = {
    "vdv_gan": 1,
    "near": 1,
    "player_near": 1,
    "gan": 1,
    "vdv_xa": 2,
    "far": 2,
    "player_far": 2,
    "xa": 2,
    "vdv_gan_nhay": 3,
    "near_jump": 3,
    "jump_near": 3,
    "gan_nhay": 3,
    "player_near_jump": 3,
    "vdv_xa_nhay": 4,
    "far_jump": 4,
    "jump_far": 4,
    "xa_nhay": 4,
    "player_far_jump": 4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gộp các file nhãn COCO JSON từ CVAT (2 hoặc 4 lớp).")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=[
            ROOT / "data/annotations/instances_160.json",
            ROOT / "data/annotations/instances_493.json",
        ],
        help="Danh sách file COCO JSON cần gộp.",
    )
    parser.add_argument(
        "--frames_root",
        type=Path,
        default=ROOT / "data/frames",
        help="Thư mục gốc chứa ảnh khung hình để đối chiếu đường dẫn tương đối.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/annotations/instances_merged.json",
        help="File COCO JSON đầu ra sau khi gộp.",
    )
    parser.add_argument(
        "--keep_missing_images",
        action="store_true",
        help="Giữ lại mục ảnh trong JSON ngay cả khi file ảnh chưa tải về máy cục bộ (dùng khi gộp để train trên Colab).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    file_lookup = (
        {p.name: p.relative_to(args.frames_root).as_posix() for p in args.frames_root.rglob("*.jpg")}
        if args.frames_root.exists()
        else {}
    )

    used_std_ids: set[int] = set()
    raw_images: list[dict] = []
    raw_anns: list[dict] = []
    seen_file_names: set[str] = set()
    next_img_id = 1
    next_ann_id = 1

    for jf in args.inputs:
        if not jf.exists():
            print(f"[CẢNH BÁO] Bỏ qua file không tồn tại: {jf}")
            continue
        with jf.open("r", encoding="utf-8") as f:
            data = json.load(f)

        old_cat_to_std = {
            int(cat["id"]): NAME_TO_STD_ID[str(cat["name"]).strip().lower()]
            for cat in data.get("categories", [])
            if str(cat["name"]).strip().lower() in NAME_TO_STD_ID
        }

        old_img_to_new: dict[int, int] = {}
        for img in data.get("images", []):
            orig_rel = str(img["file_name"]).replace("\\", "/")
            base_name = Path(orig_rel).name
            if base_name in file_lookup:
                resolved_rel = file_lookup[base_name]
            elif args.keep_missing_images:
                resolved_rel = orig_rel
            else:
                print(f"[CẢNH BÁO] Không tìm thấy ảnh: {base_name} (thêm --keep_missing_images nếu train trên Colab)")
                continue

            if resolved_rel in seen_file_names:
                continue
            seen_file_names.add(resolved_rel)

            new_img = dict(img)
            new_img["id"] = next_img_id
            new_img["file_name"] = resolved_rel
            raw_images.append(new_img)
            old_img_to_new[int(img["id"])] = next_img_id
            next_img_id += 1

        for ann in data.get("annotations", []):
            old_img_id = int(ann["image_id"])
            std_cat_id = old_cat_to_std.get(int(ann["category_id"]))
            if old_img_id not in old_img_to_new or std_cat_id is None:
                continue
            used_std_ids.add(std_cat_id)
            new_ann = dict(ann)
            new_ann["id"] = next_ann_id
            new_ann["image_id"] = old_img_to_new[old_img_id]
            new_ann["category_id"] = std_cat_id
            raw_anns.append(new_ann)
            next_ann_id += 1

    categories = [
        {"id": 1, "name": "vdv_gan", "supercategory": ""},
        {"id": 2, "name": "vdv_xa", "supercategory": ""},
    ]
    if 3 in used_std_ids or 4 in used_std_ids:
        categories.extend([
            {"id": 3, "name": "vdv_gan_nhay", "supercategory": ""},
            {"id": 4, "name": "vdv_xa_nhay", "supercategory": ""},
        ])

    merged = {
        "licenses": [],
        "info": {},
        "categories": categories,
        "images": raw_images,
        "annotations": raw_anns,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    counts = {c["name"]: sum(1 for a in raw_anns if a["category_id"] == c["id"]) for c in categories}
    print(f"[HOÀN TẤT] Đã gộp {len(raw_images)} ảnh và {len(raw_anns)} hộp bao -> {args.output}")
    print(f"  - Phân bố theo lớp: {counts}")


if __name__ == "__main__":
    main()
