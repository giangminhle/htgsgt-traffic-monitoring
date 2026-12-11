# ============ Cell C.13: Precision/Recall của YOLOv8 gốc (COCO) và mô hình UA trên test_vn, test_ua ============
# Kết quả (07/11/2026): COCO test_vn P 0.240 R 0.326 mAP50 0.194 | test_ua P 0.769 R 0.711 mAP50 0.771
#                      UA   test_vn P 0.332 R 0.365 mAP50 0.302 | test_ua P 0.826 R 0.809 mAP50 0.859
# Chạy sau Cell 0 (đã mount Drive và giải nén dataset_final_v2.zip vào /content/dataset_final).
# Cách chấm giống hệt C.10: conf 0.001, iou 0.7, imgsz 640, ap_per_class của Ultralytics.
import glob, os, numpy as np, pandas as pd, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

R = "/content/drive/MyDrive/traffic-results"
F = "/content/dataset_final"
assert os.path.exists(f"{F}/test_vn/images"), "Chưa giải nén dataset_final_v2.zip -> /content/dataset_final (chạy Cell 0)"
OURS = ["car", "motorcycle", "bus", "truck"]
IOUV = np.linspace(0.5, 0.95, 10)
COCO_MAP = {2: 0, 3: 1, 5: 2, 7: 3}          # COCO: car=2, motorcycle=3, bus=5, truck=7 -> lớp của đề tài

def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2]); br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    return inter / (np.prod(a[:, 2:] - a[:, :2], 1)[:, None] + np.prod(b[:, 2:] - b[:, :2], 1)[None] - inter + 1e-9)

def match(gc, gb, pc, pb):
    correct = np.zeros((len(pc), len(IOUV)), bool)
    if len(gc) == 0 or len(pc) == 0: return correct
    iou = iou_matrix(gb, pb) * (gc[:, None] == pc[None, :])
    for i, t in enumerate(IOUV):
        g, p = np.nonzero(iou >= t)
        if len(g):
            m = np.stack([g, p, iou[g, p]], 1); m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]; m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct

def load_gt(img, w, h):
    rows = [l.split() for l in open(img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt") if len(l.split()) >= 5]
    if not rows: return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(rows, float); x, y, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return a[:, 0].astype(int), np.stack([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], 1)

def evaluate(path, test, cmap=None):
    model = YOLO(path); imgs = sorted(glob.glob(f"{F}/{test}/images/*"))
    TP, CONF, PC, TC = [], [], [], []
    for s in range(0, len(imgs), 16):
        for r in model.predict(imgs[s:s + 16], conf=0.001, iou=0.7, imgsz=640, max_det=300, verbose=False):
            h, w = r.orig_shape; gc, gb = load_gt(r.path, w, h)
            pc = r.boxes.cls.cpu().numpy().astype(int); pb = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            if cmap:                                   # chỉ giữ các lớp phương tiện, đổi sang mã lớp của đề tài
                keep = np.isin(pc, list(cmap)); pc = np.array([cmap[c] for c in pc[keep]], int); pb, cf = pb[keep], cf[keep]
            TP.append(match(gc, gb, pc, pb)); CONF.append(cf); PC.append(pc); TC.append(gc)
        torch.cuda.empty_cache()
    tp, conf, pc, tc = map(np.concatenate, (TP, CONF, PC, TC))
    o = ap_per_class(tp, conf, pc, tc, plot=False, names=dict(enumerate(OURS)))
    p, r_, ap = o[2], o[3], o[5]
    return dict(P=p.mean(), R=r_.mean(), mAP50=ap[:, 0].mean(), mAP50_95=ap.mean())

# Mô hình UA (chỉ học UA-DETRAC): tên lớp lưu trong tệp .pt bị lệch so với mã lớp thật.
# Kiểm tra bằng cách ghép hộp theo IoU trên test_ua: mã 0 = others, 1 = car, 2 = van, 3 = bus.
UA_MAP = {0: 3, 1: 0, 2: 0, 3: 2}            # others->truck, car->car, van->car, bus->bus
MODELS = {"COCO_yolov8n": ("yolov8n.pt", COCO_MAP),
          "UA": (f"{R}/yolov8n_finetune_uadetrac-2/weights/best.pt", UA_MAP)}

rows = []
for k, (path, cmap) in MODELS.items():
    for test in ["test_vn", "test_ua"]:
        rows.append(dict(model=k, test=test, **evaluate(path, test, cmap)))
        print("xong", k, test)
print(pd.DataFrame(rows).round(3).to_string(index=False))
