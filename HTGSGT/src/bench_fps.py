"""
bench_fps.py - đo tốc độ xử lý end-to-end (đọc video + phát hiện + theo dõi + vẽ box + ghi video + ghi PostgreSQL)
nhiều lần cho từng video, báo trung bình ± độ lệch chuẩn và so với FPS của video gốc.

Chạy từ thư mục gốc HTGSGT (đóng các ứng dụng nặng khác, cắm sạc laptop):
    python src/bench_fps.py --model models/yolov8n_M3.pt --repeat 3
Kết quả: output/eval/fps_<model>.csv
Mỗi lần đo là một run trong DB có ghi chú "FPS lan k" (xóa được trên dashboard sau khi lấy số liệu).
"""
import argparse
import csv
import os
import platform
import re
import statistics
import subprocess
import sys

import cv2

# video, vạch đếm, vùng đếm (giống các lần đánh giá)
VIDEOS = [
    ("data/videos/val_self/IMG_4716.MOV", 0.8, None),
    ("data/videos/test_self/self_day_test.MOV", 0.8, None),
    ("data/videos/test_self/self_dusk_test.MOV", 0.8, None),
    ("data/videos/vn/vn_day_light_gt.mp4", 0.85, None),
    ("data/videos/vn/vn_day_medium.mp4", 0.85, "0.25,0.78"),
    ("data/videos/vn/vn_night_light.mp4", 0.8, "0.10,0.95"),
]


def hardware():
    info = {"os": f"{platform.system()} {platform.release()}", "cpu": platform.processor() or platform.machine()}
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name; "
                                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)"],
                                 capture_output=True, text=True, timeout=20).stdout.split("\n")
            info["cpu"], info["ram_gb"] = out[0].strip(), out[1].strip()
    except Exception:
        pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không dùng GPU"
        info["torch"] = torch.__version__
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tracker", default="src/bytetrack_vn.yaml")
    ap.add_argument("--no-db", action="store_true", help="không ghi DB (KHÔNG đúng yêu cầu đo end-to-end, chỉ để thử)")
    a = ap.parse_args()

    hw = hardware()
    print("Thiết bị:", hw)
    tag = os.path.splitext(os.path.basename(a.model))[0]
    rows = []
    for video, line, zone in VIDEOS:
        if not os.path.exists(video):
            print("Bỏ qua (không có file):", video)
            continue
        vfps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS)
        vals = []
        for k in range(1, a.repeat + 1):
            cmd = [sys.executable, "src/step3_counting.py", "--video", video, "--model", a.model, "--line", str(line),
                   "--tracker", a.tracker, "--note", f"FPS lan {k}",
                   "--out", f"output/_fps_{os.path.splitext(os.path.basename(video))[0]}.mp4"]
            if zone:
                cmd += ["--zone", zone]
            if a.no_db:
                cmd.append("--no-db")
            out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}).stdout
            m = re.search(r"frame trong ([\d.]+) s -> ([\d.]+) FPS", out)
            if not m:
                print(out[-1500:])
                raise SystemExit(f"Không đọc được FPS của {video}")
            vals.append(float(m.group(2)))
            print(f"{os.path.basename(video):24s} lần {k}: {vals[-1]:.2f} FPS", flush=True)
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        rows.append(dict(video=os.path.basename(video), fps_video=round(vfps, 2), fps_tb=round(mean, 2),
                         do_lech=round(sd, 2), ty_le=round(mean / vfps, 2),
                         ket_luan="đáp ứng tốc độ video" if mean >= vfps else "chưa đáp ứng (xử lý video)",
                         cac_lan=" / ".join(f"{v:.2f}" for v in vals)))
    os.makedirs("output/eval", exist_ok=True)
    out = f"output/eval/fps_{tag}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
        f.write("\n" + "; ".join(f"{k}={v}" for k, v in hw.items()) + "\n")
    print(f"\n=== FPS end-to-end ({tag}, {a.repeat} lần mỗi video) ===")
    for r in rows:
        print(f"{r['video']:24s} {r['fps_tb']:6.2f} ± {r['do_lech']:.2f} FPS | video {r['fps_video']:.2f} | "
              f"{r['ty_le']:.2f}x | {r['ket_luan']}")
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()
