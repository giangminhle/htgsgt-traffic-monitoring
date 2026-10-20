from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

VEHICLE_CLASSES = [2, 3, 5, 7]

input_path = 'data/videos/test_video.mp4'
output_path = 'output/step1_results.mp4'

cap = cv2.VideoCapture(input_path)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_count  = 0
detection_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1

    results = model(frame, classes = VEHICLE_CLASSES, conf = 0.4, iou = 0.5, verbose=False)


    annotated_frame = results[0].plot()

    detection_count += len(results[0].boxes)
    out.write(annotated_frame)

    if frame_count % 30 == 0:
        print(f"đã xử lý {frame_count} frame...")

cap.release()
out.release()

print(f"Hoàn tất! Tổng {frame_count} frame, tổng {detection_count} lượt phát hiện phương tiện.")
print("video đã được lưu tại:", output_path)
