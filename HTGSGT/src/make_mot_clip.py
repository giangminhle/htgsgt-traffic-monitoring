"""
make_mot_clip.py - cắt một đoạn video ngắn để làm GROUND TRUTH TRACKING (tính IDF1 / MOTA).

Chạy từ thư mục gốc HTGSGT:
    python src/make_mot_clip.py --video data/videos/vn/vn_day_medium.mp4 --start 4 --dur 12 --roi 0.25,0.62,0.78,1.0

Tạo trong data/mot_gt/:
    <tên>_clip.mp4        clip SẠCH - hệ thống chạy trên file này
    <tên>_clip_cvat.mp4   cùng clip nhưng có vẽ khung ROI màu vàng - CHỈ dùng để gán nhãn trên CVAT
    <tên>_clip.json       thông tin clip (frame bắt đầu, fps, ROI) để eval_mot.py đọc lại
Hai file mp4 có cùng số frame và cùng kích thước nên tọa độ gán trên bản CVAT dùng thẳng cho bản sạch.
"""
import argparse
import json
import os

import cv2
import imageio_ffmpeg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, required=True, help="giây bắt đầu")
    ap.add_argument("--dur", type=float, required=True, help="độ dài (giây)")
    ap.add_argument("--roi", default="0.25,0.62,0.78,1.0", help="x0,y0,x1,y1 theo tỷ lệ khung hình")
    ap.add_argument("--outdir", default="data/mot_gt")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0, nf = int(round(a.start * fps)), int(round(a.dur * fps))
    x0, y0, x1, y1 = (float(v) for v in a.roi.split(","))
    stem = os.path.splitext(os.path.basename(a.video))[0]
    os.makedirs(a.outdir, exist_ok=True)
    clean = os.path.join(a.outdir, f"{stem}_clip.mp4")
    annot = os.path.join(a.outdir, f"{stem}_clip_cvat.mp4")

    def writer(path):
        w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                        quality=None, output_params=["-crf", "16", "-g", str(int(fps))],
                                        macro_block_size=1)
        w.send(None)
        return w

    wc, wa = writer(clean), writer(annot)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    n = 0
    for _ in range(nf):
        ok, f = cap.read()
        if not ok:
            break
        wc.send(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes())
        g = f.copy()
        cv2.rectangle(g, (int(x0 * W), int(y0 * H)), (int(x1 * W) - 1, int(y1 * H) - 1), (0, 255, 255), 3)
        cv2.putText(g, "ROI", (int(x0 * W) + 8, int(y0 * H) + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        wa.send(cv2.cvtColor(g, cv2.COLOR_BGR2RGB).tobytes())
        n += 1
    wc.close(); wa.close(); cap.release()

    meta = dict(source=os.path.basename(a.video), start_frame=f0 + 1, n_frames=n, fps=fps, width=W, height=H,
                roi=[x0, y0, x1, y1], start_s=a.start, dur_s=a.dur)
    json.dump(meta, open(os.path.join(a.outdir, f"{stem}_clip.json"), "w"), indent=2)
    print(f"Clip {n} frame ({n / fps:.1f}s) từ frame {f0 + 1} của {os.path.basename(a.video)}")
    print(f"  clip sạch (cho hệ thống): {clean}\n  clip gán nhãn (CVAT)    : {annot}")
    print(f"ROI (px): x {int(x0 * W)}-{int(x1 * W)}, y {int(y0 * H)}-{int(y1 * H)}")


if __name__ == "__main__":
    main()
