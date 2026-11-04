"""
make_compare_video.py - ghép 2 video kết quả cạnh nhau (vd model M1 bên trái, M3 bên phải) để trình chiếu khi demo.

Chạy từ thư mục gốc HTGSGT:
    python src/make_compare_video.py --left output/IMG_4716__yolov8n_ft_ua_vn.mp4 --left-label "M1: UA + VN" \
        --right output/IMG_4716__yolov8n_M3.mp4 --right-label "M3: + du lieu tu gan nhan" --max-sec 30

Kết quả: output/compare_<tên video trái>.mp4 (H.264, mở được bằng PowerPoint, trình duyệt, dashboard).
"""
import argparse
import os

import cv2
import imageio_ffmpeg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--left-label", default="Trai")
    ap.add_argument("--right-label", default="Phai")
    ap.add_argument("--max-sec", type=float, default=None)
    ap.add_argument("--width", type=int, default=1920, help="bề rộng video ghép")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cl, cr = cv2.VideoCapture(a.left), cv2.VideoCapture(a.right)
    fps = cl.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cl.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cl.get(cv2.CAP_PROP_FRAME_HEIGHT))
    hw = a.width // 2
    hh = int(round(hw * H / W / 2)) * 2
    bar = 56
    out = a.out or os.path.join("output", "compare_" + os.path.basename(a.left))
    w = imageio_ffmpeg.write_frames(out, (a.width, hh + bar), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                    quality=None, output_params=["-crf", "20"], macro_block_size=1)
    w.send(None)
    n, stop = 0, int(a.max_sec * fps) if a.max_sec else None
    while stop is None or n < stop:
        ok1, f1 = cl.read()
        ok2, f2 = cr.read()
        if not (ok1 and ok2):
            break
        canvas = cv2.vconcat([cv2.copyMakeBorder(cv2.hconcat([cv2.resize(f1, (hw, hh)), cv2.resize(f2, (hw, hh))]),
                                                 bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))])
        for x, label in ((0, a.left_label), (hw, a.right_label)):
            cv2.putText(canvas, label, (x + 16, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (hw, 0), (hw, hh + bar), (255, 255, 255), 2)
        w.send(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).tobytes())
        n += 1
    w.close()
    print(f"Đã ghép {n} frame ({n / fps:.1f}s) -> {out}")


if __name__ == "__main__":
    main()
