# Badminton Player Heatmap

Hệ thống phát hiện 2 vận động viên cầu lông đánh đơn (bao gồm trạng thái đứng và bật nhảy đập cầu: `vdv_gan`, `vdv_xa`, `vdv_gan_nhay`, `vdv_xa_nhay`), quy đổi tọa độ bàn chân từ góc camera truyền hình về tọa độ thực trên mặt phẳng sân chuẩn BWF (`6.10 m × 13.40 m`) bằng phép biến đổi phối cảnh (**Homography**) và thống kê sinh **bản đồ nhiệt (Heatmap)** cùng các chỉ số di chuyển chiến thuật.

- **Mô hình suy luận chính:** **Faster R-CNN (`MobileNetV3-Large-FPN`)** tự fine-tune 2 giai đoạn (5 lớp đầu ra: `background`, `vdv_gan`, `vdv_xa`, `vdv_gan_nhay`, `vdv_xa_nhay`).
- **Xử lý bật nhảy & lọc cảnh quay:** Tích hợp bộ lọc góc máy 3 lớp (`CourtViewFilter`: màu HSV + cấu trúc toàn khung + khớp vạch trắng sân) để loại bỏ cảnh quay cận/replay, kết hợp `LookaheadJumpDetector` neo tọa độ mặt sân khi VĐV bật nhảy trên không để chống trượt Heatmap.
- **Tuân thủ yêu cầu đề bài:** Không sử dụng các thư viện ước lượng tư thế dựng sẵn như MediaPipe, OpenPose. (`yolov8m.pt` trong `label.py` chỉ được dùng ở bước tiền gán nhãn tạo hộp bao nháp trước khi kiểm duyệt và chỉnh sửa thủ công trên CVAT, không dùng khi suy luận.)

---

## Cấu trúc thư mục

```text
badminton_heatmap/
├── run_video_final.py       # Giao diện hợp nhất (GUI): Tua video + Chấm 4 góc + Chạy Live + Tự xuất Heatmap & Thống kê
├── calibrate.py             # Chọn 4 góc sân (kính lúp 4×) và tính ma trận Homography chuẩn BWF
├── process_video.py         # Lọc góc quay 3 lớp + Faster R-CNN 5 lớp + Nội suy mượt + Neo bật nhảy + Live Heatmap
├── heatmap.py               # Sinh bản đồ nhiệt 2D (Gaussian), lưới chiến thuật 3×3 và bộ báo cáo thống kê (PNG/TXT/CSV/JSON)
├── train.py                 # Fine-tune Faster R-CNN (hỗ trợ 3 lớp & mở rộng 5 lớp bằng Weight Surgery)
├── extract_frames.py        # Trích xuất khung hình ngẫu nhiên theo trận đấu
├── extract_jump_frames.py   # Trích lọc khung hình VĐV bật nhảy và xuất nhãn nháp COCO 1.0 nạp lên CVAT
├── label.py                 # Hỗ trợ tiền gán nhãn nháp chuẩn YOLO 1.1 để nạp lên CVAT
├── merge_coco.py            # Chuẩn hóa và gộp các file nhãn COCO JSON từ CVAT (2 hoặc 4 lớp đối tượng)
├── requirements.txt         # Danh sách thư viện cần thiết
├── data/
│   ├── annotations/
│   │   ├── instances_merged.json          # Bộ nhãn 2 lớp đối tượng (653 ảnh)
│   │   └── instances_merged_jump_v3.json  # Bộ nhãn 4 lớp đối tượng có bật nhảy (543 ảnh)
│   └── videos/              # Đặt video trận đấu (.mp4) tại đây
└── outputs/
    ├── model/
    │   ├── best_model.pth   # Trọng số mô hình Faster R-CNN 5 lớp đã huấn luyện (~76 MB)
    │   ├── split.json       # Thông tin chia tập Train/Val/Test và độ phân giải suy luận
    │   └── train_history.json
    ├── calibration/         # File homography.json và ảnh kiểm chứng overlay/topdown
    ├── positions/           # File CSV tọa độ chân (x_m, y_m) và thống kê suy luận (*_summary.json)
    ├── heatmaps/            # Ảnh heatmap, dashboard thống kê và file JSON/TXT/CSV theo từng trận
    └── preview/             # Video preview kèm Minimap 2D Live Heatmap
```

---

## Cài đặt

Yêu cầu Python 3.10+ (chạy được trên cả CPU lẫn GPU CUDA).

```bash
python -m venv .venv

# Windows (PowerShell / CMD)
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Hướng dẫn chạy nhanh (Suy luận & Tạo Heatmap trên video mới)

Đảm bảo đã có file trọng số tại `outputs/model/best_model.pth`.

### Cách 1: Chạy bằng giao diện hợp nhất `run_video_final.py` (Khuyên dùng)

```bash
python run_video_final.py
```

1. Bấm **Chọn...** ở mục **Video** để nạp video trận đấu cầu lông bất kỳ (`.mp4`, `.mkv`, `.avi`…).
2. Kéo thanh tua đến khung hình thấy rõ toàn bộ mặt sân, chọn chế độ góc sân (`doubles` — 4 góc biên ngoài cùng, hoặc `singles` — 4 góc biên dọc đánh đơn) rồi **click trực tiếp 4 góc sân** theo thứ tự `1. Xa-Trái (TL) → 2. Xa-Phải (TR) → 3. Gần-Phải (BR) → 4. Gần-Trái (BL)`. Giao diện tự phóng kính lúp 4× và vẽ lưới BWF chiếu ngược để kiểm tra độ khớp.
3. Thiết lập khoảng thời gian thống kê (ví dụ 10 phút: `Start = 0`, `End = 600` hoặc chọn đoạn bất kỳ) và bấm **`Chạy`**: hệ thống tự lưu Homography, mở cửa sổ phát trực tiếp nhận diện 2 VĐV kèm Live Heatmap song song, và ngay khi kết thúc (hoặc nhấn `Q`) sẽ **tự động xuất toàn bộ bản đồ nhiệt & thống kê 3×3** vào `outputs/heatmaps/<ten_video>/`.

### Cách 2: Chạy từng bước qua dòng lệnh (CLI)

#### Bước 1: Hiệu chuẩn 4 góc sân (Homography)

```bash
python calibrate.py \
  --input data/videos/hello.mp4 \
  --output outputs/calibration/homography.json \
  --mode singles
```

- Click lần lượt 4 góc sân theo thứ tự: **1. Xa-Trái (TL) → 2. Xa-Phải (TR) → 3. Gần-Phải (BR) → 4. Gần-Trái (BL)** (dùng `--mode singles` nếu click 4 góc biên dọc đánh đơn, hoặc `--mode doubles` nếu click 4 góc biên ngoài cùng).
- Kiểm tra lưới sân chiếu ngược khớp với vạch trắng thực tế, nhấn `S` hoặc `Enter` để lưu `homography.json`, `calibration_overlay.jpg`, `calibration_topdown.jpg`.

#### Bước 2: Phát hiện VĐV & Trích xuất tọa độ thực trên sân (10 phút)

Chạy suy luận trên đoạn 10 phút (`600s`) và tùy chọn lưu video preview kèm Live Heatmap 2D:

```bash
python process_video.py \
  --video data/videos/hello.mp4 \
  --model outputs/model/best_model.pth \
  --calib outputs/calibration/homography.json \
  --output_csv outputs/positions/positions_10m.csv \
  --start_sec 60 \
  --end_sec 660 \
  --stride 5 \
  --save_video outputs/preview/demo_2dmap.mp4
```

*(Thêm `--no_show` để chạy ngầm tốc độ cao, hoặc bỏ `--save_video` nếu chỉ cần xuất nhanh file CSV tọa độ.)*

#### Bước 3: Sinh bản đồ nhiệt (Heatmap) & Thống kê chiến thuật

```bash
python heatmap.py \
  --csv outputs/positions/positions_10m.csv \
  --calib outputs/calibration/homography.json \
  --output_dir outputs/heatmaps/match_10m \
  --colormap inferno \
  --sigma_m 0.40
```

Đầu ra trong `outputs/heatmaps/match_10m/`:
- `heatmap_combined.png`: Bản đồ nhiệt toàn sân của cả 2 VĐV kèm điểm nóng cực đại (`F*`, `N*`).
- `heatmap_vdv_gan.png` & `heatmap_vdv_xa.png`: Bản đồ nhiệt từng nửa sân kèm lưới chiến thuật 3×3 (%).
- `scatter_positions.png`: Biểu đồ phân tán tọa độ bàn chân trên sân BWF.
- `thong_ke_tong_hop.png`: Bảng dashboard trực quan tổng hợp chỉ số di chuyển & phân bố vùng cho cả 2 VĐV.
- `thong_ke_toa_do.txt`, `thong_ke_vung_3x3.csv`, `heatmap_stats.json`: Dữ liệu thống kê quãng đường (m), vận tốc trung bình & P95 (m/s), tỷ lệ đứng trong sân đơn, số khung bật nhảy đã neo và phân bố lưới 3×3.

---

## Hướng dẫn huấn luyện lại mô hình (Tùy chọn)

### Giai đoạn 1: Huấn luyện mô hình nền 2 lớp (`vdv_gan`, `vdv_xa`)

```bash
# 1. Trích khung hình ngẫu nhiên từ video
python extract_frames.py --input data/videos --output_dir data/frames --num_frames 250

# 2. (Tùy chọn) Tạo nhãn nháp nạp lên CVAT để kiểm duyệt thủ công, sau đó gộp COCO JSON
python label.py
python merge_coco.py

# 3. Fine-tune Faster R-CNN 3 lớp (background + vdv_gan + vdv_xa)
python train.py \
  --images_dir data/frames \
  --annotations data/annotations/instances_merged.json \
  --output_dir outputs/model_org \
  --epochs 20 \
  --batch_size 4 \
  --lr 1e-4
```

### Giai đoạn 2: Mở rộng lên 5 lớp (bổ sung `vdv_gan_nhay`, `vdv_xa_nhay`)

```bash
# 1. Trích lọc khung hình bật nhảy từ video/CSV và xuất nhãn nháp COCO 1.0 để duyệt tay trên CVAT
python extract_jump_frames.py --video data/videos/match.mp4 --csv outputs/positions/match.csv --match_id match_jumps

# 2. Gộp các file nhãn đứng + nhảy từ CVAT
python merge_coco.py \
  --inputs data/annotations/instances_493.json data/annotations/instances_jumps.json \
  --output data/annotations/instances_merged_jump_v3.json

# 3. Kế thừa trọng số từ Giai đoạn 1 (Weight Surgery) và fine-tune tiếp 5 lớp
python train.py \
  --images_dir data/frames \
  --annotations data/annotations/instances_merged_jump_v3.json \
  --init_weights outputs/model_org/best_model.pth \
  --output_dir outputs/model \
  --epochs 6 \
  --batch_size 4 \
  --lr 1e-4 \
  --jump_oversample 3 \
  --fast_cpu
```

---

## Tóm tắt kết quả thực nghiệm

### 1. Huấn luyện mô hình (2 giai đoạn)
- **Giai đoạn 1 — Base model 3 lớp (`vdv_gan`, `vdv_xa`):**
  - Tập dữ liệu: 653 ảnh (`1920 × 1080`), 1,306 boxes cân bằng (`653 vdv_gan`, `653 vdv_xa`), tách theo trận (`Train: 160`, `Val: 246`, `Test: 247`).
  - Huấn luyện 20 epochs (AdamW + CosineAnnealingLR + AMP fp16): `train_loss` giảm từ `1.3722` xuống `0.1302`; `val_mAP@0.5` đạt `1.0000`.
- **Giai đoạn 2 — Model cuối 5 lớp (`outputs/model/best_model.pth`, bổ sung lớp bật nhảy):**
  - Kế thừa toàn bộ backbone/RPN và 3 lớp đầu từ Giai đoạn 1 bằng *Weight Surgery*, fine-tune thêm 6 epochs (`min_size=600, max_size=1067`) trên **543 ảnh** (1,056 boxes: `507 vdv_gan`, `496 vdv_xa`, `23 vdv_gan_nhay`, `30 vdv_xa_nhay`) từ 7 nguồn trận đấu.
  - Vì 2 lớp bật nhảy có tần suất xuất hiện hiếm, dữ liệu được chia theo chế độ **gom cụm thời gian phân tầng** (`temporal_cluster_stratified_jump_split`, `max_frame_gap = 150` frame ≈ 3–5 giây, `jump_oversample = 3×`) để tránh trùng khung hình liền kề giữa các tập và đảm bảo Val/Test đều có mẫu nhảy (`Train: 304`, `Val: 97`, `Test: 142`).
  - Kết quả tốt nhất trên tập Val (`outputs/model/train_history.json`): **`val_mAP@0.5 = 0.9465`** (`ap_vdv_gan = 0.9998`, `ap_vdv_xa = 0.9864`, `ap_vdv_gan_nhay = 1.0000`, `ap_vdv_xa_nhay = 0.8000`).

### 2. Kiểm chứng suy luận thực tế trên video trận đấu
Chạy kiểm thử trực tiếp mô hình 5 lớp (`outputs/model/best_model.pth`, `jump_mode=model_only`, `score_thr=0.32`) trên các trận đấu thực tế với góc camera và màu áo khác nhau:

| Trận đấu kiểm thử | Khung hợp lệ / Tổng mẫu | Tỷ lệ bắt `vdv_gan` | Tỷ lệ bắt `vdv_xa` | Tỷ lệ bắt đủ 2 VĐV | Khung bật nhảy đã neo (Gần / Xa) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Lee Zii Jia vs Viktor Axelsen | 311 / 457 | 99.68% | 95.50% | 95.50% | 7 / 12 |
| Lee Chong Wei vs Chen Long | 222 / 352 | 98.65% | 98.65% | 97.30% | 11 / 9 |
| Kento Momota vs Viktor Axelsen | 240 / 267 | 99.58% | 100.00% | 99.58% | 2 / 2 |

- Trên video phát sóng dài đầy đủ (`hello.mp4`), `CourtViewFilter` 3 lớp tự động lọc bỏ **~68%** khung hình quay chậm / cận cảnh / nghỉ giải lao, tỷ lệ phát hiện đồng thời cả 2 VĐV trên các khung toàn sân hợp lệ đạt **99.27%**.
- Tốc độ xử lý đạt **~4.5 – 5.0 samples/s** trên CPU (`fast_cpu`, tương ứng phát Live mượt 1.0× realtime ở tần suất ~5 Hz) và **~43.9 samples/s** trên GPU CUDA.

### 3. Hạn chế hiện tại
- Hệ thống thiết kế cho **cầu lông đánh đơn** (2 VĐV) và giả định **camera cố định** (chấm 4 góc sân 1 lần cho mỗi trận).
- Tọa độ bàn chân được xấp xỉ tại điểm giữa cạnh đáy bounding box `(u = (x1 + x2)/2, v = y2)` và được neo mặt đất khi VĐV bật nhảy.
- Số mẫu gán nhãn cho 2 lớp bật nhảy còn ít (`23` và `30` boxes), vì vậy các chỉ số AP lớp nhảy trên tập Val mang tính tham khảo ban đầu và cần tiếp tục bổ sung dữ liệu đa dạng hơn nếu mở rộng dự án.
