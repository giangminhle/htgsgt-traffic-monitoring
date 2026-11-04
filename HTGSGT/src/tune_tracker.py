"""
tune_tracker.py - tinh chỉnh tham số ByteTrack trên VIDEO VALIDATION (không dùng video test).

Mỗi cấu hình: chạy step3_counting.py (không ghi DB) trên đoạn video đã đếm tay, so với đếm tay, lấy F1 đếm xe.
Cách làm "đổi từng tham số một quanh cấu hình gốc" (one-factor-at-a-time) để số lần chạy ít mà vẫn thấy ảnh hưởng.

Chạy từ thư mục gốc HTGSGT:
    python src/tune_tracker.py --video data/videos/val_self/IMG_4716.MOV --gt data/ground_truth/IMG_4716_manual.csv \
        --model models/yolov8n_M3.pt --line 0.8 --to 90
Kết quả: output/tune/tune_<model>.csv và file cấu hình tốt nhất output/tune/bytetrack_best_<model>.yaml
"""
import argparse
import csv
import os
import subprocess
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_counting import match_events, read_csv  # noqa: E402

BASE = dict(track_high_thresh=0.4, track_low_thresh=0.1, new_track_thresh=0.45, track_buffer=60,
            match_thresh=0.8, fuse_score=True)
# mỗi dòng: (tên, thay đổi so với BASE)
GRID = [
    ("goc", {}),
    ("high0.3", dict(track_high_thresh=0.3)),
    ("high0.5", dict(track_high_thresh=0.5)),
    ("new0.35", dict(new_track_thresh=0.35)),
    ("new0.55", dict(new_track_thresh=0.55)),
    ("low0.05", dict(track_low_thresh=0.05)),
    ("buf30", dict(track_buffer=30)),
    ("buf90", dict(track_buffer=90)),
    ("match0.7", dict(match_thresh=0.7)),
    ("match0.9", dict(match_thresh=0.9)),
]


def f1_of(gt, pred, fps, tol=1.0):
    pairs, missed, extra = match_events(gt, pred, int(round(tol * fps)))
    same = sum(1 for i, j, _ in pairs if gt[i]["vehicle_type"] == pred[j]["vehicle_type"])
    P = len(pairs) / len(pred) if pred else 0
    R = len(pairs) / len(gt) if gt else 0
    F1 = 2 * P * R / (P + R) if P + R else 0
    return dict(P=round(P, 4), R=round(R, 4), F1=round(F1, 4), dung_loai=same, sot=len(missed), thua=len(extra),
                n_he_thong=len(pred), n_dem_tay=len(gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--line", type=float, default=0.8)
    ap.add_argument("--zone", default=None)
    ap.add_argument("--to", type=float, default=None, help="giây cuối đã đếm tay (vd 90)")
    ap.add_argument("--only", default=None, help="chỉ chạy các cấu hình này, cách nhau dấu phẩy")
    a = ap.parse_args()

    fps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS)
    gt = read_csv(a.gt)
    if a.to:
        gt = [e for e in gt if e["frame"] <= a.to * fps]
    tag = os.path.splitext(os.path.basename(a.model))[0]
    os.makedirs("output/tune", exist_ok=True)
    grid = [g for g in GRID if not a.only or g[0] in a.only.split(",")]
    rows = []
    for name, chg in grid:
        cfg = {**BASE, **chg}
        ypath = f"output/tune/bt_{name}.yaml"
        with open(ypath, "w") as f:
            f.write("tracker_type: bytetrack\n" + "".join(f"{k}: {v}\n" for k, v in cfg.items()))
        ev = f"output/tune/ev_{tag}_{name}.csv"
        cmd = [sys.executable, "src/step3_counting.py", "--video", a.video, "--model", a.model, "--line", str(a.line),
               "--tracker", ypath, "--no-db", "--events-out", ev, "--out", f"output/tune/_tmp_{tag}.mp4"]
        if a.zone:
            cmd += ["--zone", a.zone]
        if a.to:
            cmd += ["--max-sec", str(a.to + 2)]
        print(f"\n>>> {name}: {chg or 'cấu hình gốc'}", flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        pred = read_csv(ev)
        if a.to:
            pred = [e for e in pred if e["frame"] <= a.to * fps]
        r = dict(cau_hinh=name, **chg, **f1_of(gt, pred, fps))
        rows.append(r)
        print(f"    F1={r['F1']}  P={r['P']}  R={r['R']}  sót={r['sot']}  thừa={r['thua']}", flush=True)

    rows.sort(key=lambda r: -r["F1"])
    keys = ["cau_hinh", "F1", "P", "R", "dung_loai", "sot", "thua", "n_he_thong", "n_dem_tay"]
    out = f"output/tune/tune_{tag}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print("\n=== XẾP HẠNG (theo F1 đếm trên video validation) ===")
    for r in rows:
        print(f"{r['cau_hinh']:10s} F1={r['F1']:.4f}  P={r['P']:.3f}  R={r['R']:.3f}  sót={r['sot']:3d}  thừa={r['thua']:3d}")
    best = rows[0]["cau_hinh"]
    base_f1 = next((r["F1"] for r in rows if r["cau_hinh"] == "goc"), None)
    import shutil
    shutil.copy(f"output/tune/bt_{best}.yaml", f"output/tune/bytetrack_best_{tag}.yaml")
    print(f"\nTốt nhất: {best} (F1 {rows[0]['F1']:.4f}" + (f", cấu hình gốc {base_f1:.4f})" if base_f1 is not None else ")"))
    print(f"Đã lưu {out} và output/tune/bytetrack_best_{tag}.yaml")
    print("Chỉ đổi cấu hình nếu F1 tăng rõ (> 0.005); chênh lệch nhỏ hơn coi như ngang nhau, giữ cấu hình gốc.")


if __name__ == "__main__":
    main()
