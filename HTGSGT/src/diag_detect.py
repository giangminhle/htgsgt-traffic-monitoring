"""
diag_detect.py - chẩn đoán vì sao xe không được đếm: model KHÔNG THẤY xe, hay THẤY nhưng độ tin cậy thấp?

Chạy từ thư mục gốc HTGSGT:
    python src/diag_detect.py --video data/videos/vn/vn_day_light_gt.mp4
    python src/diag_detect.py --video data/videos/vn/vn_street_dense.mp4

Với vài frame rải đều, chạy phát hiện (không tracking) ở conf rất thấp (0.05) với imgsz 640 và 1280,
thống kê số box theo lớp và theo khoảng độ tin cậy, đo thời gian suy luận, và lưu ảnh:
    xanh lá = conf >= 0.6 (đủ tạo track mới)   vàng = 0.4-0.6 (qua ngưỡng conf nhưng KHÔNG tạo được track mới)
    đỏ = 0.25-0.4                               xám = 0.05-0.25
Ảnh lưu ở output/diag/.
"""
import argparse
import collections
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_MAPS = {"new": {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"},
              "coco": {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}}
BINS = [(0.6, 1.01, "≥0.6", (0, 200, 0)), (0.4, 0.6, "0.4-0.6", (0, 220, 255)),
        (0.25, 0.4, "0.25-0.4", (0, 0, 255)), (0.05, 0.25, "0.05-0.25", (160, 160, 160))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="models/yolov8n_ft_ua_vn.pt")
    ap.add_argument("--classmap", default="new", choices=CLASS_MAPS)
    ap.add_argument("--n", type=int, default=4, help="số frame lấy mẫu")
    ap.add_argument("--sizes", default="640,s640",
                    help="danh sách chế độ: 640/1280 = giữ tỷ lệ (letterbox); s640 = KÉO GIÃN frame về 640x640 như ảnh train")
    a = ap.parse_args()

    cmap = CLASS_MAPS[a.classmap]
    model = YOLO(a.model)
    sizes = a.sizes.split(",")

    def detect(frame, mode):
        """Trả về (xyxy theo tọa độ frame gốc, cls, conf)."""
        if mode.startswith("s"):
            sz = int(mode[1:]); h0, w0 = frame.shape[:2]
            r = model.predict(cv2.resize(frame, (sz, sz)), imgsz=sz, conf=0.05,
                              classes=sorted(cmap), verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy() * np.array([w0 / sz, h0 / sz, w0 / sz, h0 / sz])
        else:
            r = model.predict(frame, imgsz=int(mode), conf=0.05, classes=sorted(cmap), verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
        return b, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    idxs = np.linspace(n * 0.1, n * 0.9, a.n).astype(int)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    os.makedirs("output/diag", exist_ok=True)

    stats = {s: collections.Counter() for s in sizes}
    heights = {s: collections.defaultdict(list) for s in sizes}
    times = {s: [] for s in sizes}
    for s in sizes:                                   # chạy nóng máy một lần cho mỗi chế độ
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idxs[0])); ok, f = cap.read()
        detect(f, s)

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, frame = cap.read()
        if not ok:
            continue
        panels = []
        for s in sizes:
            t = time.perf_counter()
            B, C, CF = detect(frame, s)
            times[s].append(time.perf_counter() - t)
            img = frame.copy()
            for (x1, y1, x2, y2), c, cf in zip(B, C, CF):
                name = cmap[c]
                for lo, hi, lab, col in BINS:
                    if lo <= cf < hi:
                        stats[s][(name, lab)] += 1
                        if cf >= 0.25:
                            heights[s][name].append(y2 - y1)
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                        if cf >= 0.25:
                            cv2.putText(img, f"{name[:4]} {cf:.2f}", (int(x1), max(12, int(y1) - 3)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            title = f"keo gian {s[1:]}x{s[1:]}" if s.startswith("s") else f"giu ty le, imgsz={s}"
            cv2.putText(img, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 6)
            cv2.putText(img, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
            for k in (0.6, 0.8, 0.85):
                cv2.line(img, (0, int(H * k)), (img.shape[1], int(H * k)), (255, 0, 255), 1)
                cv2.putText(img, f"{k}", (5, int(H * k) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            panels.append(img)
        out = f"output/diag/{stem}_f{i}.jpg"
        cv2.imwrite(out, cv2.resize(np.hstack(panels), None, fx=0.5, fy=0.5))
        print("Đã lưu", out)

    print(f"\n=== {stem} | {len(idxs)} frame mẫu | model {os.path.basename(a.model)} ===")
    names = list(dict.fromkeys(cmap.values()))
    for s in sizes:
        print(f"\nchế độ {s} | thời gian suy luận trung bình {np.mean(times[s]) * 1000:.0f} ms/frame")
        print(f"{'lớp':12s}" + "".join(f"{b[2]:>11s}" for b in BINS) + f"{'cao TB(px)':>12s}")
        for nm in names:
            h = heights[s][nm]
            print(f"{nm:12s}" + "".join(f"{stats[s][(nm, b[2])]:11d}" for b in BINS)
                  + f"{(np.median(h) if h else 0):12.0f}")
    print("\nĐường tím: vị trí vạch đếm thử 0.6 / 0.8 / 0.85 chiều cao.")


if __name__ == "__main__":
    main()
