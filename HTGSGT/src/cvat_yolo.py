"""
cvat_yolo.py - chuyển nhãn giữa thư mục YOLO của đồ án và định dạng "YOLO 1.1" của CVAT.

1) Đóng gói NHÃN NHÁP để upload lên CVAT (Actions -> Upload annotations -> YOLO 1.1):
    python src/cvat_yolo.py pack --src data/train_extra_yolo --zip data/train_extra_cvat.zip

2) Sau khi sửa xong trên CVAT (Export task dataset -> YOLO 1.1 hoặc "CVAT for images 1.1", không cần tick
   "Save images"), đưa nhãn đã sửa về thư mục đồ án (script tự nhận ra định dạng trong zip):
    python src/cvat_yolo.py unpack --zip <file_export_tu_cvat.zip> --src data/train_extra_yolo --dst data/train_extra_fixed

Thứ tự lớp bắt buộc: 0 car, 1 motorcycle, 2 bus, 3 truck (khai báo nhãn trên CVAT đúng thứ tự này).
"""
import argparse
import math
import os
import shutil
import xml.etree.ElementTree as ET
import zipfile

NAMES = ["car", "motorcycle", "bus", "truck"]


def pack(src, zpath):
    imgs = sorted(f for f in os.listdir(os.path.join(src, "images")) if f.lower().endswith((".jpg", ".png")))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "\n".join(NAMES) + "\n")
        z.writestr("obj.data", f"classes = {len(NAMES)}\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")
        z.writestr("train.txt", "\n".join(f"data/obj_train_data/{f}" for f in imgs) + "\n")
        n_box = 0
        for f in imgs:
            lab = os.path.join(src, "labels", os.path.splitext(f)[0] + ".txt")
            txt = open(lab).read().strip() if os.path.exists(lab) else ""
            n_box += len([l for l in txt.splitlines() if l.strip()])
            z.writestr(f"obj_train_data/{os.path.splitext(f)[0]}.txt", txt + ("\n" if txt else ""))
    print(f"Đã đóng gói {len(imgs)} file nhãn ({n_box} box) -> {zpath}")


def xml_to_yolo(xml_bytes):
    """CVAT for images 1.1 (annotations.xml) -> {stem: "c cx cy w h\n..."} theo thứ tự lớp NAMES."""
    root = ET.fromstring(xml_bytes)
    labels, n_rot, bad = {}, 0, set()
    for im in root.iter("image"):
        W, H = float(im.get("width")), float(im.get("height"))
        lines = []
        for b in im.findall("box"):
            lab = b.get("label")
            if lab not in NAMES:
                bad.add(lab)
                continue
            x0, y0, x1, y1 = (float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            rot = float(b.get("rotation") or 0)
            if rot % 360:                          # box xoay -> lấy khung bao thẳng trục
                n_rot += 1
                cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                t = math.radians(rot)
                bw = abs(w * math.cos(t)) + abs(h * math.sin(t))
                bh = abs(w * math.sin(t)) + abs(h * math.cos(t))
                x0, x1, y0, y1 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
            x0, x1 = max(0.0, x0), min(W, x1)
            y0, y1 = max(0.0, y0), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            lines.append(f"{NAMES.index(lab)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        if im.findall("polygon") or im.findall("polyline") or im.findall("points"):
            print(f"Lưu ý: {im.get('name')} có hình không phải box -> bỏ qua")
        labels[os.path.splitext(os.path.basename(im.get("name")))[0]] = "\n".join(lines)
    if bad:
        raise SystemExit(f"DỪNG: nhãn lạ trong CVAT {sorted(bad)}, chỉ chấp nhận {NAMES}")
    if n_rot:
        print(f"Lưu ý: {n_rot} box bị xoay đã đổi thành khung bao thẳng trục")
    return labels


def unpack(zpath, src, dst):
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        xmls = [n for n in names if os.path.basename(n) == "annotations.xml"]
        if xmls and not any("obj_train_data/" in n and n.endswith(".txt") for n in names):
            print("Nhận dạng: file export CVAT for images 1.1 (annotations.xml)")
            labels = xml_to_yolo(z.read(xmls[0]))
        else:
            labels = None
        obj_names = [n for n in names if n.endswith("obj.names")]
        if obj_names:
            cls = [c.strip() for c in z.read(obj_names[0]).decode("utf-8").splitlines() if c.strip()]
            if cls != NAMES:
                raise SystemExit(f"DỪNG: thứ tự lớp trong CVAT là {cls}, cần đúng {NAMES}")
        if labels is None:
            labels = {os.path.splitext(os.path.basename(n))[0]: z.read(n).decode("utf-8")
                      for n in names if "obj_train_data/" in n and n.endswith(".txt")}
    os.makedirs(os.path.join(dst, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst, "labels"), exist_ok=True)
    imgs = sorted(f for f in os.listdir(os.path.join(src, "images")) if f.lower().endswith((".jpg", ".png")))
    missing, n_box, cnt = [], 0, [0] * len(NAMES)
    for f in imgs:
        stem = os.path.splitext(f)[0]
        if stem not in labels:
            missing.append(f)
            continue
        lines = []
        for l in labels[stem].splitlines():
            p = l.split()
            if len(p) == 5:
                c = int(p[0])
                assert 0 <= c < len(NAMES), f"id lớp lạ {c} trong {stem}"
                cnt[c] += 1
                lines.append(" ".join(p))
        shutil.copy(os.path.join(src, "images", f), os.path.join(dst, "images", f))
        open(os.path.join(dst, "labels", stem + ".txt"), "w").write("\n".join(lines))
        n_box += len(lines)
    print(f"Đã lấy {len(imgs) - len(missing)} ảnh, {n_box} box -> {dst}")
    print("Số box theo lớp:", dict(zip(NAMES, cnt)))
    if missing:
        print(f"CẢNH BÁO: {len(missing)} ảnh không có nhãn trong file CVAT, ví dụ: {missing[:3]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pack"); p1.add_argument("--src", required=True); p1.add_argument("--zip", required=True)
    p2 = sub.add_parser("unpack"); p2.add_argument("--zip", required=True)
    p2.add_argument("--src", required=True); p2.add_argument("--dst", required=True)
    a = ap.parse_args()
    pack(a.src, a.zip) if a.cmd == "pack" else unpack(a.zip, a.src, a.dst)
