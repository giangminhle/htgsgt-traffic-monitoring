# ============ Cell C.14: mô hình đối chứng M3' = 1/5 UA-DETRAC + VN×3 (KHÔNG có dữ liệu tự gán nhãn) ============
# Mục đích: so với M3 (cùng dữ liệu + tự gán nhãn) để đo RIÊNG tác dụng của dữ liệu tự gán nhãn (góp ý số 2 của GVHD).
# Thứ tự chạy trên Colab (GPU T4): Cell 0 (mount Drive, giải nén dataset_final_v2.zip) -> Cell C.9a -> cell này.
# Cell C.9a đã tạo sẵn biến ua5, vn và hàm build(); cell này chỉ dùng lại. Siêu tham số giống hệt M3.
import os, glob, numpy as np, pandas as pd, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

assert "ua5" in globals() and "build" in globals(), "Chạy Cell C.9a trước (tạo ua5, vn, build)"
build("M3p", [(ua5, 1), (vn, 3)])                       # giống M3 nhưng bỏ (new, 3)

PROJECT = f"{R}/ablation"; run = f"{PROJECT}/yolov8n_M3p"
if not os.path.exists(f"{run}/DONE"):
    if os.path.exists(f"{run}/weights/last.pt"):          # Colab ngắt giữa chừng -> train tiếp
        YOLO(f"{run}/weights/last.pt").train(resume=True)
    else:
        YOLO("yolov8n.pt").train(data="/content/ds_M3p/data.yaml", epochs=50, patience=10, imgsz=640, batch=16,
                                 project=PROJECT, name="yolov8n_M3p", exist_ok=True)
    open(f"{run}/DONE", "w").write("ok")

# ---- đánh giá M3' và M3 trên test_vn, test_ua (cách chấm giống C.10/C.13) ----
OURS = ["car", "motorcycle", "bus", "truck"]; IOUV = np.linspace(0.5, 0.95, 10)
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
def evaluate(path, test):
    model = YOLO(path); imgs = sorted(glob.glob(f"{F}/{test}/images/*")); TP, CONF, PC, TC = [], [], [], []
    for s in range(0, len(imgs), 16):
        for r in model.predict(imgs[s:s + 16], conf=0.001, iou=0.7, imgsz=640, max_det=300, verbose=False):
            h, w = r.orig_shape; gc, gb = load_gt(r.path, w, h); pc = r.boxes.cls.cpu().numpy().astype(int)
            TP.append(match(gc, gb, pc, r.boxes.xyxy.cpu().numpy())); CONF.append(r.boxes.conf.cpu().numpy()); PC.append(pc); TC.append(gc)
        torch.cuda.empty_cache()
    tp, conf, pc, tc = map(np.concatenate, (TP, CONF, PC, TC))
    o = ap_per_class(tp, conf, pc, tc, plot=False, names=dict(enumerate(OURS))); p, r_, ap, uc = o[2], o[3], o[5], o[6]
    out = dict(P=p.mean(), R=r_.mean(), mAP50=ap[:, 0].mean(), mAP50_95=ap.mean())
    for i, c in enumerate(uc): out[f"mAP50_{OURS[c]}"] = ap[i, 0]
    return out
rows = []
for k, v in {"M3p (UA/5+VN)": f"{run}/weights/best.pt", "M3 (UA/5+VN+tự gán)": f"{PROJECT}/yolov8n_M3/weights/best.pt"}.items():
    for test in ["test_vn", "test_ua"]:
        rows.append(dict(model=k, test=test, **evaluate(v, test))); print("xong", k, test)
df = pd.DataFrame(rows); df.to_csv(f"{PROJECT}/eval_M3p.csv", index=False)
pd.set_option("display.width", 250); print(df.round(3).to_string(index=False))
print("\n-> Tải về máy:", f"{run}/weights/best.pt", "đổi tên thành models/yolov8n_M3p.pt; dán bảng trên cho Claude.")
