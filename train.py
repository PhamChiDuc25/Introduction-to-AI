#!/usr/bin/env python3
"""
Fine-tune Faster R-CNN (MobileNetV3-Large-FPN) trên nhãn định dạng COCO.
- Lớp: 0 = background (nền), 1 = vdv_gan, 2 = vdv_xa.
- Chia train/val/test THEO TRẬN (tránh rò rỉ dữ liệu giữa các khung hình cùng trận).
- Lưu file trọng số state_dict (best_model.pth, last_model.pth) và file split.json
  để evaluate.py tái sử dụng đúng tập test.
- Hỗ trợ Mixed Precision (AMP) chạy nhanh và nhẹ VRAM trên Google Colab GPU T4.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms import functional as F

# Ánh xạ cố định nhãn của bài toán (hỗ trợ cả 2 lớp đứng lẫn 4 lớp có bật nhảy)
CLASS_NAMES_3 = ["background", "vdv_gan", "vdv_xa"]
CLASS_NAMES_5 = ["background", "vdv_gan", "vdv_xa", "vdv_gan_nhay", "vdv_xa_nhay"]
CLASS_NAMES = CLASS_NAMES_5
NUM_CLASSES = len(CLASS_NAMES_5)  # mặc định tối đa 5; tự co về 3 nếu COCO chỉ có 2 lớp

# Cho phép linh hoạt tên category trong file COCO JSON (không phân biệt hoa/thường)
CATEGORY_ALIASES = {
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_match_id(file_name: str) -> str:
    """
    Suy ra match_id từ đường dẫn hoặc tên file ảnh mà extract_frames.py đã tạo.
    Ví dụ:
      - 'match_01/match_01__f001234.jpg' -> 'match_01'
      - 'match_01__f001234.jpg'          -> 'match_01'
      - 'match_01_f001234.jpg'           -> 'match_01'
    """
    p = Path(file_name.replace("\\", "/"))
    if len(p.parts) >= 2:
        return p.parts[-2]
    stem = p.stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-1].lstrip("f").isdigit():
        return "_".join(parts[:-1])
    return stem


def infer_frame_idx(file_name: str) -> int | None:
    """Trích chỉ số frame từ tên file (vd 'hello__f013745.jpg' -> 13745) để gom cụm chống rò rỉ frame kề nhau."""
    stem = Path(file_name.replace("\\", "/")).stem
    parts = stem.split("_")
    if parts:
        last = parts[-1].lstrip("fF")
        if last.isdigit():
            return int(last)
    return None


def group_temporal_clusters(imgs: list[dict], max_frame_gap: int = 150) -> list[list[dict]]:
    """
    Gom các ảnh cùng trận có chỉ số frame cách nhau <= max_frame_gap (~3-5 giây) vào 1 cụm nguyên tử
    để tránh việc 2 khung hình liền kề cùng một pha nhảy/rally bị tách vào cả Train và Val/Test.
    """
    by_match: dict[str, list[dict]] = defaultdict(list)
    for im in imgs:
        mid = im.get("match_id") or infer_match_id(im["file_name"])
        by_match[mid].append(im)

    clusters: list[list[dict]] = []
    for mid in sorted(by_match.keys()):
        items = by_match[mid]
        with_idx: list[tuple[int, dict]] = []
        without_idx: list[dict] = []
        for im in items:
            fidx = infer_frame_idx(im["file_name"])
            if fidx is not None:
                with_idx.append((fidx, im))
            else:
                without_idx.append(im)
        with_idx.sort(key=lambda z: z[0])
        cur_cluster: list[dict] = []
        prev_fidx: int | None = None
        for fidx, im in with_idx:
            if prev_fidx is not None and (fidx - prev_fidx) > max_frame_gap and cur_cluster:
                clusters.append(cur_cluster)
                cur_cluster = []
            cur_cluster.append(im)
            prev_fidx = fidx
        if cur_cluster:
            clusters.append(cur_cluster)
        for im in without_idx:
            clusters.append([im])
    return clusters


def resolve_image_path(images_dir: Path, file_name: str) -> Path:
    """Tìm đường dẫn thực tế của ảnh (hỗ trợ cả cấu trúc có thư mục con và thư mục phẳng)."""
    rel = Path(file_name.replace("\\", "/"))
    candidate = images_dir / rel
    if candidate.exists():
        return candidate
    flat = images_dir / rel.name
    if flat.exists():
        return flat
    return candidate


def build_category_map(coco_data: dict) -> dict[int, int]:
    """Ánh xạ category_id trong COCO JSON sang nhãn chuẩn của model (1..4)."""
    cat_map: dict[int, int] = {}
    for cat in coco_data.get("categories", []):
        cid = int(cat["id"])
        cname = str(cat.get("name", "")).strip().lower()
        if cname in CATEGORY_ALIASES:
            cat_map[cid] = CATEGORY_ALIASES[cname]
        elif cname in ("background", "nen", "nền"):
            continue
        elif cid in (1, 2, 3, 4):
            cat_map[cid] = cid
            print(
                f"[CẢNH BÁO] Category '{cat.get('name')}' (id={cid}) không nằm trong "
                f"danh sách chuẩn, tạm ánh xạ -> lớp {cid} ({CLASS_NAMES_5[cid]})."
            )
    if not cat_map:
        sys.exit(
            "[LỖI] Không ánh xạ được category nào từ file COCO. "
            "Đảm bảo tên lớp là 'vdv_gan', 'vdv_xa' (và tùy chọn 'vdv_gan_nhay', 'vdv_xa_nhay')."
        )
    return cat_map


def split_by_match(
    images: list[dict],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    class_names: list[str] | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Chia danh sách ảnh COCO thành train / val / test theo match_id."""
    by_match: dict[str, list[dict]] = defaultdict(list)
    for img in images:
        mid = img.get("match_id") or infer_match_id(img["file_name"])
        by_match[mid].append(img)

    match_ids = sorted(by_match.keys())
    rng = random.Random(seed)
    rng.shuffle(match_ids)

    n_matches = len(match_ids)
    if n_matches >= 3:
        n_test = max(1, int(round(n_matches * test_ratio)))
        n_val = max(1, int(round(n_matches * val_ratio)))
        if n_test + n_val >= n_matches:
            n_test = 1
            n_val = 1
        test_matches = sorted(match_ids[:n_test])
        val_matches = sorted(match_ids[n_test : n_test + n_val])
        train_matches = sorted(match_ids[n_test + n_val :])

        train_imgs = [im for m in train_matches for im in by_match[m]]
        val_imgs = [im for m in val_matches for im in by_match[m]]
        test_imgs = [im for m in test_matches for im in by_match[m]]
        mode = "by_match"
    elif n_matches == 2:
        print(
            "[CẢNH BÁO] Chỉ có 2 trận: dùng trận 1 cho train, chia đôi trận 2 cho val/test. "
            "Khi train thật nên có >= 3 trận để chia chuẩn theo trận."
        )
        m1, m2 = match_ids
        train_matches, val_matches, test_matches = [m1], [m2], [m2]
        train_imgs = list(by_match[m1])
        m2_imgs = list(by_match[m2])
        rng.shuffle(m2_imgs)
        mid_pt = max(1, len(m2_imgs) // 2)
        val_imgs, test_imgs = m2_imgs[:mid_pt], m2_imgs[mid_pt:]
        mode = "by_match_2_fallback"
    else:
        print(
            "[CẢNH BÁO] Chỉ có 1 trận trong dữ liệu: tạm chia ngẫu nhiên theo ảnh để chạy thử. "
            "KHÔNG dùng cách này cho kết quả báo cáo cuối (cần >= 3 trận)."
        )
        all_imgs = list(images)
        rng.shuffle(all_imgs)
        n = len(all_imgs)
        n_test = max(1, int(round(n * test_ratio))) if n >= 5 else 0
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        test_imgs = all_imgs[:n_test]
        val_imgs = all_imgs[n_test : n_test + n_val]
        train_imgs = all_imgs[n_test + n_val :]
        train_matches = val_matches = test_matches = match_ids
        mode = "single_match_random_fallback"

    meta = {
        "mode": mode,
        "seed": seed,
        "classes": class_names or CLASS_NAMES_3,
        "train_matches": train_matches,
        "val_matches": val_matches,
        "test_matches": test_matches,
        "train_images": [im["file_name"] for im in train_imgs],
        "val_images": [im["file_name"] for im in val_imgs],
        "test_images": [im["file_name"] for im in test_imgs],
    }
    return train_imgs, val_imgs, test_imgs, meta


class BadmintonCOCODataset(Dataset):
    """Dataset đọc ảnh và bounding box COCO, hỗ trợ lật ngang và hoán đổi nhãn khi cần."""

    def __init__(
        self,
        images_dir: Path,
        images_info: list[dict],
        anns_by_img: dict[int, list[dict]],
        cat_map: dict[int, int],
        train: bool = True,
    ) -> None:
        self.images_dir = images_dir
        self.images_info = images_info
        self.anns_by_img = anns_by_img
        self.cat_map = cat_map
        self.train = train

    def __len__(self) -> int:
        return len(self.images_info)

    def __getitem__(self, idx: int):
        info = self.images_info[idx]
        img_path = resolve_image_path(self.images_dir, info["file_name"])
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        boxes: list[list[float]] = []
        labels: list[int] = []
        area: list[float] = []
        iscrowd: list[int] = []

        for ann in self.anns_by_img.get(info["id"], []):
            cid = int(ann["category_id"])
            if cid not in self.cat_map:
                continue
            x, y, bw, bh = ann["bbox"]
            x1 = max(0.0, min(float(x), w - 1.0))
            y1 = max(0.0, min(float(y), h - 1.0))
            x2 = max(0.0, min(float(x + bw), float(w)))
            y2 = max(0.0, min(float(y + bh), float(h)))
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_map[cid])
            area.append((x2 - x1) * (y2 - y1))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            area_t = torch.tensor(area, dtype=torch.float32)
            iscrowd_t = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        # Tăng cường dữ liệu nhẹ khi train: lật ngang không đổi vdv_gan/vdv_xa
        if self.train and random.random() < 0.5:
            image = F.hflip(image)
            if boxes_t.numel() > 0:
                new_x1 = w - boxes_t[:, 2]
                new_x2 = w - boxes_t[:, 0]
                boxes_t[:, 0] = new_x1
                boxes_t[:, 2] = new_x2

        img_tensor = F.to_tensor(image)
        if self.train and random.random() < 0.3:
            img_tensor = F.adjust_brightness(img_tensor, random.uniform(0.85, 1.15))
            img_tensor = F.adjust_contrast(img_tensor, random.uniform(0.85, 1.15))

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([info["id"]], dtype=torch.int64),
            "area": area_t,
            "iscrowd": iscrowd_t,
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int = 3, pretrained: bool = True, fast_cpu: bool = False):
    """Khởi tạo Faster R-CNN MobileNetV3-Large-FPN và thay classification head."""
    kwargs: dict = {}
    if fast_cpu:
        kwargs.update(min_size=600, max_size=1067)
    if pretrained:
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT, **kwargs
        )
    else:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, **kwargs)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_init_weights_smart(
    model: torch.nn.Module,
    weights_path: Path,
    device: torch.device,
) -> None:
    """
    Kế thừa trọng số trực tiếp từ best_model.pth (ví dụ mở rộng từ 3 lớp -> 5 lớp có nhảy):
    - Nạp toàn bộ backbone + RPN + box_head nguyên vẹn từ checkpoint cũ.
    - Với cls_score & bbox_pred: copy nguyên trọng số các lớp cũ (0: bg, 1: vdv_gan, 2: vdv_xa),
      đồng thời khởi tạo thông minh lớp 3 (vdv_gan_nhay) từ lớp 1 và lớp 4 (vdv_xa_nhay) từ lớp 2
      (+ nhiễu Gaussian 1e-3) để giữ nguyên độ chính xác cũ và hội tụ cực nhanh.
    """
    if not weights_path.exists():
        sys.exit(f"[LỖI] Không tìm thấy file --init_weights: {weights_path}")
    try:
        src_sd = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        src_sd = torch.load(weights_path, map_location=device)

    dst_sd = model.state_dict()
    dst_classes = int(dst_sd["roi_heads.box_predictor.cls_score.weight"].shape[0])
    src_classes = int(src_sd["roi_heads.box_predictor.cls_score.weight"].shape[0])

    if src_classes == dst_classes:
        model.load_state_dict(src_sd, strict=True)
        print(f"[INFO] Đã nạp trực tiếp toàn bộ trọng số ({dst_classes} lớp) từ: {weights_path}")
        return

    merged_sd = dict(dst_sd)
    copied_keys = 0
    for k, v in src_sd.items():
        if k in merged_sd and merged_sd[k].shape == v.shape:
            merged_sd[k] = v.clone()
            copied_keys += 1

    # Phẫu thuật trọng số cho lớp dự đoán cuối (cls_score & bbox_pred)
    n_common = min(src_classes, dst_classes)
    with torch.no_grad():
        for name in ("roi_heads.box_predictor.cls_score.weight", "roi_heads.box_predictor.cls_score.bias"):
            w_src = src_sd[name].to(merged_sd[name].dtype)
            w_dst = merged_sd[name].clone()
            w_dst[:n_common] = w_src[:n_common]
            if dst_classes >= 5 and src_classes >= 3:
                w_dst[3] = w_src[1] + torch.randn_like(w_src[1]) * 1e-3
                w_dst[4] = w_src[2] + torch.randn_like(w_src[2]) * 1e-3
            merged_sd[name] = w_dst

        for name in ("roi_heads.box_predictor.bbox_pred.weight", "roi_heads.box_predictor.bbox_pred.bias"):
            w_src = src_sd[name].to(merged_sd[name].dtype)
            w_dst = merged_sd[name].clone()
            w_dst[: n_common * 4] = w_src[: n_common * 4]
            if dst_classes >= 5 and src_classes >= 3:
                w_dst[12:16] = w_src[4:8] + torch.randn_like(w_src[4:8]) * 1e-3
                w_dst[16:20] = w_src[8:12] + torch.randn_like(w_src[8:12]) * 1e-3
            merged_sd[name] = w_dst

    model.load_state_dict(merged_sd, strict=True)
    print(
        f"[INFO] Weight Surgery hoàn tất ({src_classes} -> {dst_classes} lớp) từ {weights_path.name}: "
        f"kế thừa {copied_keys} tensor backbone/RPN + copy nguyên 3 lớp cũ + khởi tạo thông minh lớp nhảy."
    )


def set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """Tính AP theo tích phân đường cong Precision-Recall (all-point interpolation)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_map50(
    model,
    data_loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    iou_thr: float = 0.5,
):
    """Tính mAP@0.5 cho tất cả các lớp đối tượng có trong tập kiểm định (1..len-1)."""
    model.eval()
    fg_ids = list(range(1, len(class_names)))
    gt_by_cls_img: dict[int, dict[int, dict]] = {cid: {} for cid in fg_ids}
    preds_by_cls: dict[int, list[tuple[float, int, torch.Tensor]]] = {cid: [] for cid in fg_ids}

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"].item())
            gt_boxes = tgt["boxes"]
            gt_labels = tgt["labels"]
            for cls_id in fg_ids:
                mask = gt_labels == cls_id
                cls_gt = gt_boxes[mask]
                if cls_gt.numel() > 0:
                    gt_by_cls_img[cls_id][img_id] = {
                        "boxes": cls_gt,
                        "matched": torch.zeros(len(cls_gt), dtype=torch.bool),
                    }

            p_boxes = out["boxes"].cpu()
            p_scores = out["scores"].cpu()
            p_labels = out["labels"].cpu()
            for box, score, label in zip(p_boxes, p_scores, p_labels):
                cid = int(label.item())
                if cid in preds_by_cls:
                    preds_by_cls[cid].append((float(score.item()), img_id, box))

    aps: dict[str, float] = {}
    active_aps: list[float] = []
    for cls_id in fg_ids:
        cname = class_names[cls_id]
        total_gt = sum(len(v["boxes"]) for v in gt_by_cls_img[cls_id].values())
        preds = sorted(preds_by_cls[cls_id], key=lambda x: x[0], reverse=True)
        if total_gt == 0:
            aps[cname] = 0.0
            continue
        if not preds:
            aps[cname] = 0.0
            active_aps.append(0.0)
            continue

        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        for i, (_, img_id, box) in enumerate(preds):
            entry = gt_by_cls_img[cls_id].get(img_id)
            if entry is None:
                fp[i] = 1.0
                continue
            ious = box_iou(box.unsqueeze(0), entry["boxes"]).squeeze(0)
            best_iou, best_j = torch.max(ious, dim=0)
            if best_iou.item() >= iou_thr and not entry["matched"][best_j]:
                tp[i] = 1.0
                entry["matched"][best_j] = True
            else:
                fp[i] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / float(total_gt)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        ap_val = compute_ap(rec, prec)
        aps[cname] = ap_val
        active_aps.append(ap_val)

    map50 = float(np.mean(active_aps)) if active_aps else 0.0
    return map50, aps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune fasterrcnn_mobilenet_v3_large_fpn cho bài toán đánh đơn cầu lông."
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        required=True,
        help="Thư mục chứa ảnh (ví dụ: data/frames).",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Đường dẫn file nhãn COCO JSON (ví dụ: data/annotations/instances.json).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/model"),
        help="Thư mục lưu checkpoint state_dict và split.json.",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Số epoch huấn luyện.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size (T4 hợp 4–8).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate AdamW.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Tỉ lệ trận cho val.")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Tỉ lệ trận cho test.")
    default_workers = 0 if sys.platform.startswith("win") else 2
    parser.add_argument("--num_workers", type=int, default=default_workers, help="Số worker DataLoader (Windows mặc định 0).")
    parser.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên.")
    parser.add_argument(
        "--fast_cpu",
        action="store_true",
        help="Giảm kích thước ảnh đầu vào xuống 600x1067 để train nhanh hơn ~2.5x trên máy chỉ có CPU.",
    )
    parser.add_argument(
        "--jump_oversample",
        type=int,
        default=4,
        help="Nhân bản ảnh chứa lớp nhảy trong tập Train (mặc định 4x) để cân bằng dữ liệu khi train 5 lớp.",
    )
    parser.add_argument(
        "--init_weights",
        type=Path,
        default=None,
        help="Kế thừa trọng số từ model cũ (vd: outputs/model/best_model.pth) để fine-tune tiếp lên lớp nhảy.",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        choices=[3, 5],
        default=None,
        help="Số lớp đầu ra (3: đứng; 5: đứng + nhảy). Mặc định tự nhận theo file COCO JSON.",
    )
    parser.add_argument(
        "--freeze_backbone_epochs",
        type=int,
        default=0,
        help="Số epoch đầu đóng băng backbone khi fine-tune nối tiếp từ --init_weights (khuyên 2).",
    )
    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Tắt mixed precision (AMP) khi chạy trên GPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.annotations.exists():
        sys.exit(f"[LỖI] Không tìm thấy file COCO JSON: {args.annotations}")
    if not args.images_dir.exists():
        sys.exit(f"[LỖI] Không tìm thấy thư mục ảnh: {args.images_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    print(f"[INFO] Thiết bị: {device} | AMP fp16: {use_amp}")

    with args.annotations.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_map = build_category_map(coco)
    has_jump_cats = any(std_id in (3, 4) for std_id in cat_map.values())
    if args.num_classes is not None:
        num_classes = args.num_classes
    else:
        num_classes = 5 if has_jump_cats else 3
    class_names = CLASS_NAMES_5 if num_classes == 5 else CLASS_NAMES_3
    print(f"[INFO] Số lớp huấn luyện: {num_classes} -> {class_names}")

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    cls_counts: dict[int, int] = defaultdict(int)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)
        std_cid = cat_map.get(int(ann["category_id"]))
        if std_cid is not None:
            cls_counts[std_cid] += 1
    print("[INFO] Phân bố hộp bao theo lớp:", {class_names[k]: cls_counts[k] for k in range(1, num_classes)})

    raw_images = coco.get("images", [])
    if not raw_images:
        sys.exit("[LỖI] File COCO JSON không có ảnh nào.")

    # Chỉ giữ các ảnh thực sự tồn tại trên ổ đĩa để tránh lỗi FileNotFoundError khi train cục bộ
    images = [im for im in raw_images if resolve_image_path(args.images_dir, im["file_name"]).exists()]
    missing_cnt = len(raw_images) - len(images)
    if missing_cnt > 0:
        print(f"[CẢNH BÁO] Bỏ qua {missing_cnt}/{len(raw_images)} ảnh chưa có file trên máy; giữ lại {len(images)} ảnh hiện có.")
    if not images:
        sys.exit(f"[LỖI] Không tìm thấy bất kỳ ảnh nào trong thư mục {args.images_dir}.")

    # Đếm phân bố lớp thực tế trên các ảnh hiện có
    valid_img_ids = {int(im["id"]) for im in images}
    cls_counts = defaultdict(int)
    jump_img_ids: set[int] = set()
    for img_id, anns in anns_by_img.items():
        if img_id not in valid_img_ids:
            continue
        for ann in anns:
            std_cid = cat_map.get(int(ann["category_id"]))
            if std_cid is not None:
                cls_counts[std_cid] += 1
                if std_cid in (3, 4):
                    jump_img_ids.add(img_id)
    print("[INFO] Phân bố hộp bao trên ảnh hiện có:", {class_names[k]: cls_counts[k] for k in range(1, num_classes)})

    # Nếu đang train 5 lớp (có nhãn nhảy), gom cụm theo thời gian cùng trận (chống rò rỉ frame liền kề)
    # rồi tách phân tầng theo từng lớp nhảy vào ĐỦ cả Train / Val / Test
    if num_classes == 5 and jump_img_ids:
        rng = random.Random(args.seed)
        all_clusters = group_temporal_clusters(images, max_frame_gap=150)

        gan_clusters: list[list[dict]] = []
        xa_clusters: list[list[dict]] = []
        stand_clusters: list[list[dict]] = []

        for cl in all_clusters:
            cl_cids = {
                cat_map.get(int(a["category_id"]))
                for im in cl
                for a in anns_by_img.get(int(im["id"]), [])
            }
            if 3 in cl_cids:
                gan_clusters.append(cl)
            elif 4 in cl_cids:
                xa_clusters.append(cl)
            else:
                stand_clusters.append(cl)

        def split_clusters(
            cls_list: list[list[dict]], val_frac: float, test_frac: float
        ) -> tuple[list[dict], list[dict], list[dict]]:
            buf = list(cls_list)
            rng.shuffle(buf)
            n = len(buf)
            if n >= 5:
                n_test = max(1, int(round(n * test_frac)))
                n_val = max(1, int(round(n * val_frac)))
                if n_test + n_val >= n:
                    n_test = 1
                    n_val = 1
            elif n >= 3:
                n_test = 1
                n_val = 1
            elif n == 2:
                n_test = 0
                n_val = 1
            else:
                n_test = 0
                n_val = 0
            c_test = buf[:n_test]
            c_val = buf[n_test : n_test + n_val]
            c_train = buf[n_test + n_val :]
            return (
                [im for c in c_train for im in c],
                [im for c in c_val for im in c],
                [im for c in c_test for im in c],
            )

        g_tr, g_va, g_te = split_clusters(gan_clusters, args.val_ratio, args.test_ratio)
        x_tr, x_va, x_te = split_clusters(xa_clusters, args.val_ratio, args.test_ratio)
        s_tr, s_va, s_te = split_clusters(stand_clusters, args.val_ratio, args.test_ratio)

        # Chỉ oversample các ảnh thực sự có nhãn nhảy trong tập Train (giữ nguyên các ảnh đứng đi kèm trong cụm)
        j_train_all = g_tr + x_tr
        j_train_only = [im for im in j_train_all if int(im["id"]) in jump_img_ids]
        j_train_neighbors = [im for im in j_train_all if int(im["id"]) not in jump_img_ids]

        ov = max(1, int(args.jump_oversample))
        train_imgs = s_tr + j_train_neighbors + (j_train_only * ov)
        val_imgs = s_va + g_va + x_va
        test_imgs = s_te + g_te + x_te

        def _count_jump_imgs(lst: list[dict]) -> tuple[int, int]:
            g_cnt = sum(1 for im in lst if any(cat_map.get(int(a["category_id"])) == 3 for a in anns_by_img.get(int(im["id"]), [])))
            x_cnt = sum(1 for im in lst if any(cat_map.get(int(a["category_id"])) == 4 for a in anns_by_img.get(int(im["id"]), [])))
            return g_cnt, x_cnt

        va_g, va_x = _count_jump_imgs(val_imgs)
        te_g, te_x = _count_jump_imgs(test_imgs)
        split_meta = {
            "mode": "temporal_cluster_stratified_jump_split",
            "seed": args.seed,
            "jump_oversample": ov,
            "classes": class_names,
            "train_matches": sorted({infer_match_id(im["file_name"]) for im in train_imgs}),
            "val_matches": sorted({infer_match_id(im["file_name"]) for im in val_imgs}),
            "test_matches": sorted({infer_match_id(im["file_name"]) for im in test_imgs}),
            "train_images": [im["file_name"] for im in (s_tr + j_train_all)],
            "val_images": [im["file_name"] for im in val_imgs],
            "test_images": [im["file_name"] for im in test_imgs],
        }
        print(
            f"[INFO] Chia cụm thời gian phân tầng lớp nhảy (oversample={ov}x, chống rò rỉ frame kề nhau): "
            f"Train có {len(j_train_only)} ảnh nhảy (x{ov}={len(j_train_only)*ov}) + {len(s_tr) + len(j_train_neighbors)} ảnh đứng | "
            f"Val có {va_g} gan_nhay, {va_x} xa_nhay + {len(val_imgs)} tổng | "
            f"Test có {te_g} gan_nhay, {te_x} xa_nhay + {len(test_imgs)} tổng."
        )
    else:
        train_imgs, val_imgs, test_imgs, split_meta = split_by_match(
            images=images,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            class_names=class_names,
        )

    split_meta["fast_cpu"] = bool(args.fast_cpu)
    split_meta["min_size"] = 600 if args.fast_cpu else 800
    split_meta["max_size"] = 1067 if args.fast_cpu else 1333

    split_path = args.output_dir / "split.json"
    with split_path.open("w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2, ensure_ascii=False)

    print(
        f"[INFO] Chia dữ liệu ({split_meta['mode']}): "
        f"train={len(train_imgs)} ảnh ({len(split_meta['train_matches'])} trận), "
        f"val={len(val_imgs)} ảnh ({len(split_meta['val_matches'])} trận), "
        f"test={len(test_imgs)} ảnh ({len(split_meta['test_matches'])} trận)."
    )

    train_ds = BadmintonCOCODataset(args.images_dir, train_imgs, anns_by_img, cat_map, train=True)
    val_ds = BadmintonCOCODataset(args.images_dir, val_imgs, anns_by_img, cat_map, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    use_pretrained_coco = args.init_weights is None
    model = build_model(num_classes=num_classes, pretrained=use_pretrained_coco, fast_cpu=args.fast_cpu).to(device)
    if args.init_weights is not None:
        load_init_weights_smart(model, args.init_weights, device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_map50 = -1.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if args.freeze_backbone_epochs > 0:
            if epoch == 1:
                set_backbone_trainable(model, False)
                print(f"[INFO] Đóng băng backbone trong {args.freeze_backbone_epochs} epoch đầu để ổn định đầu dự đoán.")
            elif epoch == args.freeze_backbone_epochs + 1:
                set_backbone_trainable(model, True)
                print("[INFO] Mở khóa toàn bộ backbone để fine-tune mịn.")

        model.train()
        running_loss = 0.0
        n_batches = 0

        for images_b, targets_b in train_loader:
            images_b = [img.to(device) for img in images_b]
            targets_b = [{k: v.to(device) for k, v in t.items()} for t in targets_b]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images_b, targets_b)
                losses = sum(loss for loss in loss_dict.values())

            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(losses.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)

        val_map50, aps = (
            evaluate_map50(model, val_loader, device, class_names)
            if len(val_ds) > 0
            else (0.0, {cname: 0.0 for cname in class_names[1:]})
        )
        elapsed = time.time() - t0
        ap_str = ", ".join(f"{k}={v:.4f}" for k, v in aps.items())
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"loss={avg_loss:.4f} | val_mAP@0.5={val_map50:.4f} "
            f"({ap_str}) | "
            f"{elapsed:.1f}s"
        )

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_map50": round(val_map50, 5),
        }
        for cname, ap_v in aps.items():
            rec[f"ap_{cname}"] = round(ap_v, 5)
        history.append(rec)

        # Lưu state_dict thuần theo đúng yêu cầu
        torch.save(model.state_dict(), args.output_dir / "last_model.pth")
        if val_map50 >= best_map50:
            best_map50 = val_map50
            torch.save(model.state_dict(), args.output_dir / "best_model.pth")

    with (args.output_dir / "train_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(
        f"\n[HOÀN TẤT] Best val mAP@0.5 = {best_map50:.4f}. "
        f"Đã lưu state_dict tại: {args.output_dir / 'best_model.pth'} "
        f"và split tại: {split_path}"
    )


if __name__ == "__main__":
    main()