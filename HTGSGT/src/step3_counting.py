"""
step3_counting.py (v2) - phát hiện (YOLOv8) + theo dõi (ByteTrack) + đếm xe qua vạch ảo + ghi PostgreSQL.

Chạy từ thư mục gốc HTGSGT, ví dụ:
    python src/step3_counting.py --video data/videos/test_video_2.mp4 --model models/yolov8n_ft_ua_vn.pt
    python src/step3_counting.py --video data/videos/test_video.mp4 --model models/yolov8n_finetuned.pt --classmap old_ua --note "model cũ, chỉ để thử dashboard"
    python src/step3_counting.py --video data/videos/test_video.mp4 --model models/yolov8n_ft_ua_vn.pt --no-db

FPS in ra là FPS end-to-end: tính cả đọc frame, detect, track, đếm, vẽ, ghi video và ghi DB.
"""
import argparse
import collections
import os
import sys
import time
from datetime import datetime, timedelta

import cv2

# Ánh xạ id lớp của từng model -> tên lớp thống nhất của hệ thống
CLASS_MAPS = {
    # model mới (UA-DETRAC + Việt Nam): 0 car, 1 motorcycle, 2 bus, 3 truck
    "new": {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"},
    # model cũ (chỉ UA-DETRAC), id thật: 0 truck, 1 car, 2 van, 3 bus  (van gộp vào car)
    "old_ua": {0: "truck", 1: "car", 2: "car", 3: "bus"},
    # YOLOv8 pretrained COCO
    "coco": {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
}
TYPES = ["car", "motorcycle", "bus", "truck"]
# Màu BGR, trùng bảng màu dashboard: car xanh dương, motorcycle cam, bus xanh ngọc, truck vàng
COLORS = {"car": (214, 120, 42), "motorcycle": (52, 104, 235), "bus": (122, 175, 27), "truck": (0, 161, 237)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--classmap", choices=CLASS_MAPS.keys(), default="new")
    p.add_argument("--out", default=None, help="mặc định: output/<video>__<model>.mp4")
    p.add_argument("--line", type=float, default=0.6, help="vị trí vạch đếm theo tỷ lệ chiều cao")
    # Cấu hình đã chốt (E): conf thấp để ByteTrack dùng được box độ tin cậy thấp khi nối track;
    # việc tạo track mới do new_track_thresh trong file tracker quyết định.
    p.add_argument("--conf", type=float, default=0.1)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--tracker", default="src/bytetrack_vn.yaml")
    p.add_argument("--start", default=None,
                   help='mốc thời gian của frame đầu, dạng "2026-10-18 07:00:00"; mặc định = lúc bắt đầu chạy')
    p.add_argument("--no-db", action="store_true", help="không ghi PostgreSQL (dùng khi chỉ đo/so sánh)")
    p.add_argument("--mot-out", default=None, help="ghi kết quả tracking dạng MOTChallenge (để tính IDF1/MOTA)")
    p.add_argument("--note", default=None)
    p.add_argument("--no-stretch", action="store_true",
                   help="KHÔNG kéo giãn frame. Mặc định kéo giãn frame về imgsz x imgsz (giống ảnh train đã bị stretch)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--zone", default=None,
                   help='vùng đếm theo chiều ngang, tỷ lệ bề rộng, vd "0.25,0.78": chỉ đếm xe có tâm trong khoảng này')
    return p.parse_args()


class LineCounter:
    """Đếm xe khi tâm box đi qua vạch ngang y = line_y (chỉ trong vùng x_min..x_max nếu có).
    Loại xe lấy theo lớp xuất hiện nhiều nhất của track."""

    def __init__(self, line_y, x_min=None, x_max=None):
        self.line_y = line_y
        self.x_min, self.x_max = x_min, x_max
        self.prev_y = {}
        self.cls_votes = collections.defaultdict(collections.Counter)
        self.counted = set()
        self.counts = {t: 0 for t in TYPES}

    def update(self, track_id, cls_name, cy, cx=None):
        """Trả về (cls_name, direction) nếu xe vừa được đếm ở frame này, ngược lại None."""
        if cx is not None and self.x_min is not None and not (self.x_min <= cx <= self.x_max):
            self.prev_y[track_id] = cy      # ngoài vùng đếm: chỉ cập nhật vị trí, không đếm
            self.cls_votes[track_id][cls_name] += 1
            return None
        self.cls_votes[track_id][cls_name] += 1
        event = None
        if track_id in self.prev_y and track_id not in self.counted:
            py = self.prev_y[track_id]
            if py < self.line_y <= cy:
                event = "down"
            elif py > self.line_y >= cy:
                event = "up"
            if event:
                self.counted.add(track_id)
                final_cls = self.cls_votes[track_id].most_common(1)[0][0]
                self.counts[final_cls] += 1
                event = (final_cls, event)
        self.prev_y[track_id] = cy
        return event


def main():
    a = parse_args()
    from ultralytics import YOLO
    import torch

    cmap = CLASS_MAPS[a.classmap]
    model = YOLO(a.model)
    model_classes = sorted(cmap.keys())
    model_name = os.path.basename(a.model)
    video_name = os.path.basename(a.video)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    # kiểm tra nhanh: tên lớp trong model có khớp với classmap đã chọn không
    print("Lớp trong model:", {k: model.names[k] for k in model_classes if k in model.names})
    print("Ánh xạ sử dụng :", cmap)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"LỖI: không mở được video {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = a.out or os.path.join(
        "output", f"{os.path.splitext(video_name)[0]}__{os.path.splitext(model_name)[0]}.mp4")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        sys.exit(f"LỖI: không tạo được file video {out_path}")

    start_time = datetime.strptime(a.start, "%Y-%m-%d %H:%M:%S") if a.start else datetime.now().replace(microsecond=0)
    line_y = int(H * a.line)
    if a.zone:
        z0, z1 = (float(v) for v in a.zone.split(","))
        zx0, zx1 = int(W * z0), int(W * z1)
        counter = LineCounter(line_y, zx0, zx1)
    else:
        zx0, zx1 = 0, W
        counter = LineCounter(line_y)
    stretch = not a.no_stretch
    cfg_note = (f"stretch={'on' if stretch else 'off'}, imgsz={a.imgsz}, tracker={os.path.basename(a.tracker)}, "
                f"conf={a.conf}, line={a.line}" + (f", zone={a.zone}" if a.zone else ""))
    note = f"{a.note} | {cfg_note}" if a.note else cfg_note
    print("Cấu hình:", cfg_note)

    db, run_id = None, None
    if not a.no_db:
        import db_handler as db
        run_id = db.start_run(video_name, model_name, start_time, fps, W, H, n_frames,
                              a.line, a.conf, a.iou, device, out_path, note)
        print(f"run_id = {run_id}")

    mot = None
    if a.mot_out:
        os.makedirs(os.path.dirname(a.mot_out) or ".", exist_ok=True)
        mot = open(a.mot_out, "w")

    print(f"Video: {video_name} | {W}x{H} | {fps:.2f} FPS | {n_frames} frame | thiết bị: {device}")
    frame_idx = 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        if stretch:   # kéo giãn về imgsz x imgsz như ảnh train, rồi đổi box về tọa độ frame gốc
            src = cv2.resize(frame, (a.imgsz, a.imgsz))
            sx, sy = W / a.imgsz, H / a.imgsz
        else:
            src, sx, sy = frame, 1.0, 1.0
        r = model.track(src, imgsz=a.imgsz, classes=model_classes, conf=a.conf, iou=a.iou, persist=True,
                        tracker=a.tracker, verbose=False)[0]

        cv2.line(frame, (zx0, line_y), (zx1, line_y), (0, 255, 255), 2)
        if r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy() * [sx, sy, sx, sy]
            ids = r.boxes.id.int().cpu().tolist()
            clss = r.boxes.cls.int().cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), tid, c, cf in zip(boxes, ids, clss, confs):
                name = cmap.get(c)
                if name is None:
                    continue
                cy = (y1 + y2) / 2
                ev = counter.update(tid, name, cy, (x1 + x2) / 2)
                if ev:
                    final_cls, direction = ev
                    t_video = start_time + timedelta(seconds=(frame_idx - 1) / fps)
                    if db:
                        db.record_vehicle(run_id, tid, final_cls, t_video, frame_idx, direction, video_name)
                    print(f"[frame {frame_idx}] +1 {final_cls} (ID {tid}, {direction}) -> {counter.counts}")
                if mot:
                    mot.write(f"{frame_idx},{tid},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},{cf:.3f},-1,-1,-1\n")
                col = COLORS[name]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(frame, f"{name} #{tid}", (int(x1), max(15, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

        y = 35
        for t in TYPES:
            cv2.putText(frame, f"{t}: {counter.counts[t]}", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            y += 35
        writer.write(frame)

        step = max(1, n_frames // 10) if n_frames > 0 else 250
        if frame_idx % step == 0:
            el = time.perf_counter() - t0
            cur = frame_idx / el if el > 0 else 0
            left = (n_frames - frame_idx) / cur if cur > 0 and n_frames > 0 else 0
            print(f"  ... frame {frame_idx}/{n_frames} | {cur:.1f} FPS | còn khoảng {left:.0f}s")

    elapsed = time.perf_counter() - t0
    cap.release()
    writer.release()
    if mot:
        mot.close()

    proc_fps = frame_idx / elapsed if elapsed > 0 else 0.0
    if db:
        db.finish_run(run_id, frame_idx, proc_fps)

    print("\n=== KẾT QUẢ ĐẾM ===")
    for t in TYPES:
        print(f"{t:11s}: {counter.counts[t]}")
    print(f"TỔNG       : {sum(counter.counts.values())}")
    print(f"\n=== TỐC ĐỘ XỬ LÝ (end-to-end, thiết bị: {device}) ===")
    print(f"{frame_idx} frame trong {elapsed:.1f} s -> {proc_fps:.2f} FPS | video gốc {fps:.2f} FPS "
          f"| tỷ lệ {proc_fps / fps:.2f}x")
    if proc_fps >= fps:
        print("=> Đáp ứng tốc độ video (FPS xử lý >= FPS video gốc).")
    else:
        print("=> CHƯA đáp ứng tốc độ video (FPS xử lý < FPS video gốc).")
    print(f"Video kết quả: {out_path}")


if __name__ == "__main__":
    main()
