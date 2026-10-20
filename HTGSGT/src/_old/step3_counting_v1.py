from ultralytics import YOLO
import cv2

# ====== ĐỔI SANG MODEL ĐÃ FINE-TUNE ======
model = YOLO('models/yolov8n_finetuned.pt')

# ====== CLASS MAPPING MỚI (theo model đã fine-tune, KHÔNG dùng COCO id nữa) ======
CLASS_NAMES = {0: 'bus', 1: 'car', 2: 'truck', 3: 'van'}
VEHICLE_CLASSES = [0, 1, 2, 3]  # dùng tất cả 4 class

input_path = 'data/videos/test_video_2.mp4'
output_path = 'outputs/step3_finetuned_result_2.mp4'

cap = cv2.VideoCapture(input_path)
if not cap.isOpened():
    print(f"LỖI: Không mở được video tại: {input_path}")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

LINE_Y_RATIO = 0.6
line_y = int(height * LINE_Y_RATIO)
LINE_START = (0, line_y)
LINE_END = (width, line_y)

track_history = {}
counted_ids = set()
counts = {name: 0 for name in CLASS_NAMES.values()}

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    results = model.track(
        frame,
        classes=VEHICLE_CLASSES,
        conf=0.4,
        iou=0.5,
        persist=True,
        tracker="src/custom_bytetrack.yaml",
        verbose=False
    )

    annotated_frame = results[0].plot()
    cv2.line(annotated_frame, LINE_START, LINE_END, (0, 255, 255), 3)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()
        clss = results[0].boxes.cls.int().cpu().tolist()

        for box, track_id, cls_id in zip(boxes, ids, clss):
            x1, y1, x2, y2 = box
            center_y = int((y1 + y2) / 2)

            if track_id in track_history:
                prev_y = track_history[track_id]
                crossed = (prev_y < line_y <= center_y) or (prev_y > line_y >= center_y)

                if crossed and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    class_name = CLASS_NAMES.get(cls_id, 'unknown')
                    counts[class_name] += 1

                    # Lưu vào DB (từ Giai đoạn 4)
                    from db_handler import insert_vehicle, update_traffic_stats
                    insert_vehicle(track_id, class_name)
                    update_traffic_stats(class_name)

                    print(f"[Frame {frame_count}] Đếm thêm: {class_name} (ID {track_id}) — Tổng: {counts}")

            track_history[track_id] = center_y

    y_offset = 40
    for name, count in counts.items():
        cv2.putText(annotated_frame, f"{name}: {count}", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        y_offset += 40

    out.write(annotated_frame)

cap.release()
out.release()

total = sum(counts.values())
print(f"\n=== KẾT QUẢ ĐẾM XE (MODEL ĐÃ FINE-TUNE) ===")
for name, count in counts.items():
    print(f"{name}: {count}")
print(f"TỔNG: {total}")
print(f"Video kết quả lưu tại: {output_path}")