import os
import zipfile
from ultralytics import YOLO

# 1. Đường dẫn thư mục ảnh và nơi lưu file nhãn
image_dir = r"D:\badminton_heatmap\data\frames\hello"
output_dir = r"D:\badminton_heatmap\data\annotations_yolo"
os.makedirs(output_dir, exist_ok=True)

# 2. Tải model YOLOv8 (dùng bản medium để bắt chính xác người ở xa)
model = YOLO("yolov8m.pt")

# 3. Nhận diện người (classes=[0] là person)
results = model.predict(
    source=image_dir,
    classes=[0],
    conf=0.40,
    save=False
)

# 4. Xuất tọa độ và phân loại nhãn vdv_xa / vdv_gan
txt_files = []
for r in results:
    img_name = os.path.basename(r.path)
    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(output_dir, txt_name)
    
    with open(txt_path, "w") as f:
        for box in r.boxes:
            # Tọa độ chuẩn hóa từ 0.0 đến 1.0
            x, y, w, h = box.xywhn[0].tolist()
            
            # Lọc bỏ người ở quá sát mép trái/phải hoặc quá sát đáy ảnh (khán giả/trọng tài)
            if x < 0.18 or x > 0.82 or y < 0.22 or y > 0.92:
                continue
            
            # Phân loại dựa trên vị trí đường lưới giữa sân (khoảng y = 0.52)
            if y < 0.52:
                class_id = 0  # vdv_xa
            else:
                class_id = 1  # vdv_gan
                
            f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
    txt_files.append(txt_path)

# 5. Tạo các file cấu hình chuẩn định dạng YOLO 1.1 cho CVAT
obj_names_path = os.path.join(output_dir, "obj.names")
with open(obj_names_path, "w") as f:
    f.write("vdv_xa\n")
    f.write("vdv_gan\n")

train_txt_path = os.path.join(output_dir, "train.txt")
with open(train_txt_path, "w") as f:
    for r in results:
        img_name = os.path.basename(r.path)
        f.write(f"data/obj_train_data/{img_name}\n")

obj_data_path = os.path.join(output_dir, "obj.data")
with open(obj_data_path, "w") as f:
    f.write("classes = 2\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")

# 6. Nén thành file zip để tải lên CVAT
zip_path = r"D:\badminton_heatmap\data\cvat_yolo_vdv.zip"
with zipfile.ZipFile(zip_path, "w") as zf:
    zf.write(obj_names_path, "obj.names")
    zf.write(obj_data_path, "obj.data")
    zf.write(train_txt_path, "train.txt")
    for txt_p in txt_files:
        zf.write(txt_p, f"obj_train_data/{os.path.basename(txt_p)}")

print(f"Hoàn tất! File zip tải lên CVAT nằm tại: {zip_path}")
