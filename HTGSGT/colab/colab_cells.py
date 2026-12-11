# =====================================================================================
# Colab - huấn luyện và đánh giá các mô hình của đề tài (Ultralytics 8.4, GPU T4)
#   M1 = UA + VN                       (yolov8n_ft_ua_vn, huấn luyện ở notebook trước, không train lại)
#   M2 = VN                            (chỉ dữ liệu Việt Nam công khai)
#   M3 = UA/5 + VN + dữ liệu tự gán
#   M4 = VN + dữ liệu tự gán
#   S3 = YOLOv8s, dữ liệu giống M3     (Cell C.11)
#   N5 = YOLOv8n, M3 + ảnh đêm         (Cell C.11)
#   S5 = YOLOv8s, M3 + ảnh đêm         (Cell C.11) -> MÔ HÌNH CUỐI
# Siêu tham số chung: epochs 50, patience 10, imgsz 640, batch 16, optimizer auto (AdamW), seed 0.
# Cùng tập valid (dataset_final/valid) để chọn best epoch; cùng test_ua / test_vn để báo cáo.
# Chạy lần lượt: Cell 0 (mount Drive, giải nén dataset_final_v2.zip) -> C.9a -> C.9b -> C.11 -> C.10
# Mốc trước tinh chỉnh (YOLOv8 gốc COCO và mô hình UA): xem cell_C13_coco_PR.py.
# =====================================================================================

# ============================ Cell C.9a: dựng 3 bộ dữ liệu ============================
import os, glob, re, zipfile, collections, shutil

R = "/content/drive/MyDrive/traffic-results"
F = "/content/dataset_final"                 # giải nén từ dataset_final_v2.zip (Cell 0)
EXTRA_ZIP = f"{R}/extra_v3.zip"               # file bạn upload lên Drive
assert os.path.exists(f"{F}/train/images"), "Chưa giải nén dataset_final_v2.zip -> /content/dataset_final"
assert os.path.exists(EXTRA_ZIP), f"Chưa có {EXTRA_ZIP} trên Drive"

if not os.path.exists("/content/extra"):
    # Compress-Archive trên Windows có thể ghi đường dẫn bằng dấu "\" -> tự đổi sang "/" khi giải nén
    with zipfile.ZipFile(EXTRA_ZIP) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            if name.endswith("/"):
                continue
            out = os.path.join("/content/extra", name)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            open(out, "wb").write(z.read(info))

def lab_of(img):
    return img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"

# --- tách UA và VN trong train hiện có (đặt tên lúc gộp: ua_<tên>, vn_<tên>, vn_dup1_<tên>, vn_dup2_<tên>) ---
tr = sorted(glob.glob(f"{F}/train/images/*"))
ua = [p for p in tr if os.path.basename(p).startswith("ua_")]
vn = [p for p in tr if os.path.basename(p).startswith("vn_") and not os.path.basename(p).startswith("vn_dup")]
print(f"train hiện có: {len(tr)} | UA {len(ua)} | VN gốc {len(vn)} (bỏ các bản lặp vn_dup)")
if len(ua) != 6978 or len(vn) != 1235:
    print("Ví dụ tên:", [os.path.basename(x) for x in tr[:3]])
    raise SystemExit("DỪNG: số lượng UA/VN không như dự kiến (UA 6978, VN 1235). Dán output này cho Claude.")

# --- UA giảm còn 1/5: trong mỗi sequence lấy 1 frame mỗi 5 frame (frame liền nhau gần như trùng nhau) ---
by_seq = collections.defaultdict(list)
for p in ua:
    by_seq[re.search(r"MVI_\d+", os.path.basename(p)).group()].append(p)
ua5 = [p for s in sorted(by_seq) for p in sorted(by_seq[s])[::5]]

# --- dữ liệu tự gán nhãn (Vecteezy + quay tại cầu đi bộ + ban đêm) ---
new = sorted(glob.glob("/content/extra/**/images/*.jpg", recursive=True))
src_cnt = collections.Counter(p.split("/images/")[0].split("/")[-1] for p in new)
print("Dữ liệu tự gán:", dict(src_cnt), "| tổng", len(new))
assert all(os.path.exists(lab_of(p)) for p in new), "Có ảnh mới thiếu file nhãn"

def build(name, parts):
    """parts: list (danh sách ảnh, số lần lặp). Dùng symlink để không tốn ổ đĩa."""
    root = f"/content/ds_{name}"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(f"{root}/images"); os.makedirs(f"{root}/labels")
    n = 0
    for imgs, rep in parts:
        for k in range(rep):
            for p in imgs:
                tag = os.path.basename(os.path.dirname(os.path.dirname(p)))   # train / train_self_fixed ...
                stem = f"r{k}_{tag}_" + os.path.basename(p).rsplit(".", 1)[0]
                os.symlink(p, f"{root}/images/{stem}.jpg")
                os.symlink(lab_of(p), f"{root}/labels/{stem}.txt")
                n += 1
    open(f"{root}/data.yaml", "w").write(
        f"train: {root}/images\nval: {F}/valid/images\nnc: 4\nnames: ['car', 'motorcycle', 'bus', 'truck']\n")
    print(f"{name}: {n} ảnh train -> {root}/data.yaml")

build("M2", [(vn, 3)])
build("M3", [(ua5, 1), (vn, 3), (new, 3)])
build("M4", [(vn, 3), (new, 3)])
print("valid dùng chung:", len(glob.glob(f"{F}/valid/images/*")), "ảnh")


# ============================ Cell C.9b: train (lưu thẳng lên Drive) ============================
# Thứ tự ưu tiên: M3 (đề xuất) -> M4 -> M2. Mỗi model khoảng 40-70 phút trên T4.
# Nếu Colab ngắt giữa chừng: chạy lại Cell 0 + C.9a, rồi chạy cell này -> nó tự RESUME từ last.pt.
from ultralytics import YOLO
import os

PROJECT = f"{R}/ablation"
for name in ["M3", "M4", "M2"]:
    run = f"{PROJECT}/yolov8n_{name}"
    if os.path.exists(f"{run}/DONE"):
        print(name, "đã xong, bỏ qua"); continue
    if os.path.exists(f"{run}/weights/last.pt"):          # bị ngắt giữa chừng -> train tiếp
        YOLO(f"{run}/weights/last.pt").train(resume=True)
    else:
        YOLO("yolov8n.pt").train(
            data=f"/content/ds_{name}/data.yaml", epochs=50, patience=10, imgsz=640, batch=16,        # GIỐNG HỆT cấu hình đã train M1
            project=PROJECT, name=f"yolov8n_{name}", exist_ok=True)
    open(f"{run}/DONE", "w").write("ok")
    print("XONG", name)


# ============================ Cell C.10: đánh giá M1-M4 trên cùng tập test ============================
import glob, os, numpy as np, pandas as pd, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

OURS = ["car", "motorcycle", "bus", "truck"]
IOUV = np.linspace(0.5, 0.95, 10)
MODELS = {
    "M1_UA+VN":       f"{R}/yolov8n_ft_ua_vn/weights/best.pt",
    "M2_VN":          f"{R}/ablation/yolov8n_M2/weights/best.pt",
    "M3_UA5+VN+moi":  f"{R}/ablation/yolov8n_M3/weights/best.pt",
    "M4_VN+moi":      f"{R}/ablation/yolov8n_M4/weights/best.pt",
    "S3_v8s_M3data":  f"{R}/ablation/yolov8s_S3/weights/best.pt",      # YOLOv8s, cùng dữ liệu M3
    "N5_M3+dem":      f"{R}/ablation/yolov8n_N5/weights/best.pt",      # YOLOv8n, M3 + ảnh đêm
    "S5_v8s_M3+dem":  f"{R}/ablation/yolov8s_S5/weights/best.pt",      # YOLOv8s, M3 + ảnh đêm
}
MODELS = {k: v for k, v in MODELS.items() if os.path.exists(v) or print("chưa có", k)}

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
    model = YOLO(path); imgs = sorted(glob.glob(f"{F}/{test}/images/*"))
    TP, CONF, PC, TC = [], [], [], []
    for s in range(0, len(imgs), 16):                       # chia nhỏ để tránh hết RAM GPU
        for r in model.predict(imgs[s:s + 16], conf=0.001, iou=0.7, imgsz=640, max_det=300, verbose=False):
            h, w = r.orig_shape; gc, gb = load_gt(r.path, w, h)
            pc = r.boxes.cls.cpu().numpy().astype(int)
            TP.append(match(gc, gb, pc, r.boxes.xyxy.cpu().numpy()))
            CONF.append(r.boxes.conf.cpu().numpy()); PC.append(pc); TC.append(gc)
        torch.cuda.empty_cache()
    tp, conf, pc, tc = map(np.concatenate, (TP, CONF, PC, TC))
    o = ap_per_class(tp, conf, pc, tc, plot=False, names=dict(enumerate(OURS)))
    p, r_, ap, uc = o[2], o[3], o[5], o[6]; n = np.bincount(tc, minlength=4)
    rows = [dict(cls=OURS[c], n_gt=int(n[c]), P=p[i], R=r_[i], mAP50=ap[i, 0], mAP50_95=ap[i].mean()) for i, c in enumerate(uc)]
    rows.insert(0, dict(cls="all", n_gt=int(n.sum()), P=p.mean(), R=r_.mean(), mAP50=ap[:, 0].mean(), mAP50_95=ap.mean()))
    return rows

# 1) Chọn model theo VALID (quyết định trước khi nhìn test)
sel = []
for k, v in MODELS.items():
    res = pd.read_csv(os.path.dirname(os.path.dirname(v)) + "/results.csv"); res.columns = [c.strip() for c in res.columns]
    b = res.loc[res["metrics/mAP50-95(B)"].idxmax()]
    sel.append(dict(model=k, epochs=len(res), best_epoch=int(b["epoch"]), val_mAP50=b["metrics/mAP50(B)"],
                    val_mAP50_95=b["metrics/mAP50-95(B)"]))
print("=== Chọn model theo tập VALID ===\n", pd.DataFrame(sel).round(4).to_string(index=False))

# 2) Báo cáo trên TEST
rows = []
for k, v in MODELS.items():
    for test in ["test_ua", "test_vn"]:
        rows += [dict(model=k, test=test, **r) for r in evaluate(v, test)]
        print("xong", k, test)
df = pd.DataFrame(rows); df.to_csv(f"{R}/ablation/eval_M1_M4.csv", index=False)
pd.set_option("display.width", 220)
for m in ["mAP50", "mAP50_95", "R"]:
    t = df.pivot_table(index=["test", "cls"], columns="model", values=m, sort=False)
    print(f"\n=== {m} ===\n", t.round(3).to_string())


# ============================ Cell C.11: YOLOv8s và dữ liệu đêm ============================
# Chạy SAU C.9a trong cùng phiên Colab (dùng lại ua5, vn, new, build từ C.9a).
#   S3 = YOLOv8s, dữ liệu giống hệt M3         -> tách riêng ảnh hưởng của kích thước model
#   N5 = YOLOv8n, dữ liệu M3 + 12 ảnh đêm x3   -> tách riêng ảnh hưởng của dữ liệu đêm
#   S5 = YOLOv8s, dữ liệu M3 + ảnh đêm         -> kết hợp cả hai
# Chưa có extra_night.zip trên Drive thì chỉ train S3; có rồi thì chạy lại cell này để train N5, S5.
import os, glob, zipfile
from ultralytics import YOLO

NIGHT_ZIP = f"{R}/extra_night.zip"
night = []
if os.path.exists(NIGHT_ZIP):
    if not os.path.exists("/content/extra_night"):
        with zipfile.ZipFile(NIGHT_ZIP) as z:
            for info in z.infolist():
                name = info.filename.replace("\\", "/")
                if name.endswith("/"):
                    continue
                out = os.path.join("/content/extra_night", name)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                open(out, "wb").write(z.read(info))
    night = sorted(glob.glob("/content/extra_night/**/images/*.jpg", recursive=True))
    assert night and all(os.path.exists(lab_of(p)) for p in night), "extra_night.zip thiếu ảnh hoặc nhãn"
    print("Ảnh đêm:", len(night))
    build("N5", [(ua5, 1), (vn, 3), (new, 3), (night, 3)])
else:
    print("Chưa có extra_night.zip -> chỉ train S3")

PROJECT = f"{R}/ablation"
jobs = [("S3", "yolov8s", "M3")] + ([("N5", "yolov8n", "N5"), ("S5", "yolov8s", "N5")] if night else [])
for name, arch, data in jobs:
    run = f"{PROJECT}/{arch}_{name}"
    if os.path.exists(f"{run}/DONE"):
        print(name, "đã xong, bỏ qua"); continue
    if os.path.exists(f"{run}/weights/last.pt"):
        YOLO(f"{run}/weights/last.pt").train(resume=True)
    else:
        YOLO(f"{arch}.pt").train(data=f"/content/ds_{data}/data.yaml", epochs=50, patience=10, imgsz=640, batch=16,
                                 project=PROJECT, name=f"{arch}_{name}", exist_ok=True)
    open(f"{run}/DONE", "w").write("ok")
    print("XONG", name)
# Xong thì chạy lại C.10 (đã thêm S3, N5, S5 vào danh sách) để có bảng mAP chung.


# ============================ Cell C.12: đo FPS trên GPU T4 (tham khảo, KHÔNG dùng trong báo cáo) ============================
# Đo tốc độ phát hiện + theo dõi + vẽ + ghi video trên GPU, KHÔNG gồm ghi PostgreSQL (Colab không có DB).
# Trong báo cáo ghi rõ điều kiện này; FPS end-to-end chính thức vẫn là số đo trên laptop (bench_fps.py).
import cv2, time, torch
from ultralytics import YOLO
VIDEO = f"{R}/IMG_4716.MOV"          # upload video này lên Drive trước
assert os.path.exists(VIDEO), "Upload IMG_4716.MOV vào MyDrive/traffic-results/"
for tag, path in [("M3 (v8n)", f"{R}/ablation/yolov8n_M3/weights/best.pt"),
                  ("S3 (v8s)", f"{R}/ablation/yolov8s_S3/weights/best.pt")]:
    if not os.path.exists(path):
        continue
    for k in range(3):
        m = YOLO(path); cap = cv2.VideoCapture(VIDEO); vfps = cap.get(5)
        H, W = int(cap.get(4)), int(cap.get(3))
        wr = cv2.VideoWriter("/content/_fps.mp4", cv2.VideoWriter_fourcc(*"mp4v"), vfps, (W, H))
        n, t0 = 0, time.perf_counter()
        while n < 900:
            ok, f = cap.read()
            if not ok: break
            r = m.track(cv2.resize(f, (640, 640)), imgsz=640, conf=0.1, persist=True, verbose=False,
                        tracker="bytetrack.yaml")[0]
            for b in r.boxes.xyxy.cpu().numpy() * [W / 640, H / 640, W / 640, H / 640]:
                cv2.rectangle(f, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 255, 0), 2)
            wr.write(f); n += 1
        torch.cuda.synchronize(); el = time.perf_counter() - t0; wr.release()
        print(f"{tag} lần {k+1}: {n / el:.1f} FPS (video gốc {vfps:.2f} FPS) | {torch.cuda.get_device_name(0)}")
