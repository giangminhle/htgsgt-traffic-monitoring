from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')

VEHICLE_CLASSES = [2, 3, 5, 7] 

input_path = 'data/videos/test_video.mp4'
output_path = 'output/step2_tracking_result.mp4'

cap = cv2.VideoCapture(input_path)

if not cap.isOpened():
    print(f"LOI: Khong the mo duoc video tai : {input_path}")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter.fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_cout = 0
unique_ids = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_cout += 1

    results = model.track(
        frame,
        classes=VEHICLE_CLASSES,
        conf=0.4,
        iou=0.5,
        persist=True,
        tracker="src/custom_bytetrack.yaml",
        verbose=False
    )

    annoted_frame = results[0].plot()

    if results[0].boxes.id is not None:
        ids_in_frame = results[0].boxes.id.int().tolist()
        unique_ids.update(ids_in_frame)

        out.write(annoted_frame)

        if frame_cout % 30 == 0:
            print(f"Da xu ly {frame_cout} frame... ( so ID duy nhat hien tai: {len(unique_ids)} )")

cap.release()
out.release()

print(f"\n Hoan tat ! tong {frame_cout} frame.")
print(f"Tong so phuong tien co ID duy nhat: {len(unique_ids)}")
print(f"Video ket qua luu tai: {output_path}")
