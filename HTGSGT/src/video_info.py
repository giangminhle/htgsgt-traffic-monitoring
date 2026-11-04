"""
video_info.py - xem nhanh một thư mục video: độ phân giải, FPS, thời lượng, độ trôi của máy quay,
và lưu ẢNH TÓM TẮT (3 khung hình mỗi video) để đánh giá mà không cần chép cả video.

Chạy từ thư mục gốc HTGSGT:
    python src/video_info.py --dir "output/drive-download-20261028T041757Z-1-001"
Kết quả: in bảng thông số và lưu <thư mục>/_contact_sheet.jpg (nhẹ, vài trăm KB).
"""
import argparse
import glob
import os

import cv2
import numpy as np


def drift(cap, n):
    """Độ dịch của nửa trên khung hình (nhà cửa, ít xe) so với khung đầu, tính theo px ở chiều rộng 1920."""
    idx = np.linspace(0, max(0, n - 2), 8).astype(int)
    ref, worst = None, 0.0
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(f, (480, 270)), cv2.COLOR_BGR2GRAY).astype(np.float32)[:120]
        if ref is None:
            ref = g
            continue
        (dx, dy), _ = cv2.phaseCorrelate(ref, g)
        worst = max(worst, float(np.hypot(dx, dy)) * 4)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    found = {}
    for ext in ("mp4", "MP4", "mov", "MOV", "avi", "mkv"):
        for f in glob.glob(os.path.join(a.dir, f"*.{ext}")):
            found.setdefault(os.path.normcase(os.path.abspath(f)), f)
    vids = sorted(found.values())
    if not vids:
        raise SystemExit(f"Không có video trong {a.dir}")

    rows = []
    print(f"{'file':28s} {'WxH':>11s} {'FPS':>6s} {'giây':>6s} {'trôi(px)':>9s} {'sáng TB':>8s}")
    for v in vids:
        cap = cv2.VideoCapture(v)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        tiles, lum = [], []
        for k in (0.1, 0.5, 0.9):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * k))
            ok, f = cap.read()
            if not ok:
                continue
            lum.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
            h, w = f.shape[:2]
            t = cv2.resize(f, (480, int(480 * h / w)))
            cv2.putText(t, f"{os.path.basename(v)} @{k:.0%}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            tiles.append(t)
        if not tiles:
            print(f"{os.path.basename(v):28s} KHÔNG ĐỌC ĐƯỢC (codec?)")
            continue
        H, W = f.shape[:2]
        d = drift(cap, n)
        cap.release()
        print(f"{os.path.basename(v):28s} {W:>5d}x{H:<5d} {fps:6.2f} {n / fps if fps else 0:6.1f} {d:9.0f} {np.mean(lum):8.0f}")
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        rows.append(np.hstack(tiles))
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    out = os.path.join(a.dir, "_contact_sheet.jpg")
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"\nĐã lưu ảnh tóm tắt: {out}")
    print("Trôi < 10 px: máy đứng yên tốt | 10-50 px: hơi rung | > 50 px: máy di chuyển hoặc rung nhiều")
    print("Sáng TB: < 60 thường là ban đêm")


if __name__ == "__main__":
    main()
