"""
make_train_frames.py - trích frame từ video TRAIN bổ sung và gán NHÃN NHÁP bằng model hiện tại,
để sửa lại trên Roboflow rồi train lại.

Chạy từ thư mục gốc HTGSGT:
    python src/make_train_frames.py --videos data/videos/train_extra --every 2.0 --max-per-video 25

QUAN TRỌNG: KHÔNG dùng 3 video test (vn_day_light_gt, vn_day_medium, vn_night_light) hoặc video cùng
địa điểm / cùng tác giả với chúng; nếu không, kết quả kiểm thử sẽ bị thổi phồng (rò rỉ dữ liệu).

Đầu ra: data/train_extra_yolo/
    images/*.jpg       ảnh đã KÉO GIÃN về 640x640, giống hệt cách tạo dataset cũ và cách hệ thống suy luận
    labels/*.txt       nhãn nháp YOLO (class cx cy w h, chuẩn hóa) theo id: 0 car, 1 motorcycle, 2 bus, 3 truck
    data.yaml          để upload lên Roboflow (định dạng YOLOv8)
    sources.csv        frame nào lấy từ video nào, giây thứ mấy
Ngưỡng conf thấp (0.15) có chủ đích: XÓA box sai thì nhanh hơn VẼ box bị thiếu.
"""
import argparse
import csv
import glob
import os

import cv2
from ultralytics import YOLO

NAMES = ["car", "motorcycle", "bus", "truck"]
# Video dùng để TEST (có đếm tay) và video cùng địa điểm với chúng -> không được dùng để train.
# (vn_night_dense / 13602683 đã chuyển sang TRAIN vì không có đếm tay; xem ghi chú trong báo cáo)
TEST_VIDEOS = {"vn_day_light_gt", "vn_day_medium", "vn_night_light",
               "16630374_3840_2160_25fps", "16630352_3840_2160_25fps", "20079154-uhd_3840_2160_24fps",
               "self_day_test", "self_dusk_test", "IMG_4723", "IMG_4724", "IMG_4716"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/videos/train_extra")
    ap.add_argument("--out", default="data/train_extra_yolo")
    ap.add_argument("--model", default="models/yolov8n_ft_ua_vn.pt")
    ap.add_argument("--every", type=float, default=2.0, help="lấy 1 frame mỗi N giây")
    ap.add_argument("--max-per-video", type=int, default=25)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args()

    # Windows không phân biệt hoa/thường: *.mp4 và *.MP4 trả về cùng file -> khử trùng lặp
    found = {}
    for ext in ("mp4", "mov", "MOV", "MP4", "avi", "mkv"):
        for f in glob.glob(os.path.join(a.videos, f"*.{ext}")):
            found.setdefault(os.path.normcase(os.path.abspath(f)), f)
    vids = sorted(found.values())
    if not vids:
        raise SystemExit(f"Không có video trong {a.videos}")
    for v in vids:
        if os.path.splitext(os.path.basename(v))[0] in TEST_VIDEOS:
            raise SystemExit(f"DỪNG: {v} là video TEST, không được dùng để train")

    os.makedirs(f"{a.out}/images", exist_ok=True)
    os.makedirs(f"{a.out}/labels", exist_ok=True)
    model = YOLO(a.model)
    rows, total_boxes = [], 0
    for v in vids:
        stem = os.path.splitext(os.path.basename(v))[0].replace(" ", "_")
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(a.every * fps)))
        idxs = list(range(step // 2, n, step))[: a.max_per_video]
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                continue
            img = cv2.resize(frame, (a.size, a.size))            # kéo giãn như dữ liệu train cũ
            name = f"{stem}_f{i:06d}"
            cv2.imwrite(f"{a.out}/images/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            r = model.predict(img, imgsz=a.size, conf=a.conf, verbose=False)[0]
            lines = []
            for (cx, cy, w, h), c in zip(r.boxes.xywhn.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            open(f"{a.out}/labels/{name}.txt", "w").write("\n".join(lines))
            total_boxes += len(lines)
            rows.append(dict(image=f"{name}.jpg", video=os.path.basename(v), frame=i,
                             time_s=round(i / fps, 2), n_boxes_nhap=len(lines)))
        cap.release()
        print(f"{os.path.basename(v)}: {sum(1 for r_ in rows if r_['video'] == os.path.basename(v))} frame")

    open(f"{a.out}/data.yaml", "w").write(
        "train: images\nval: images\nnc: 4\nnames: ['car', 'motorcycle', 'bus', 'truck']\n")
    with open(f"{a.out}/sources.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nTổng: {len(rows)} ảnh, {total_boxes} box nháp -> {a.out}")
    print(f"Tiếp theo: python src/cvat_yolo.py pack --src {a.out} --zip {a.out}_cvat.zip  (rồi nạp lên CVAT, YOLO 1.1)")


if __name__ == "__main__":
    main()
