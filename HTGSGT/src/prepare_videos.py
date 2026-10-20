"""
prepare_videos.py - chuẩn hóa video kiểm thử về 1920x1080 (giữ nguyên FPS gốc), đặt tên theo tình huống
và ghi bảng mô tả (manifest) để đưa vào báo cáo.

Chạy từ thư mục gốc HTGSGT:
    python src/prepare_videos.py

Video gốc giữ nguyên trong data/videos/. Bản chuẩn hóa nằm ở data/videos/vn/.
"""
import csv
import os
import shutil
import subprocess

import cv2

SRC_DIR = "data/videos"
OUT_DIR = "data/videos/vn"

# file gốc -> (tên mới, tình huống, camera, mục đích sử dụng)
PLAN = {
    "16630374_3840_2160_25fps.mp4": ("vn_day_light_gt.mp4", "Ban ngày, ít-vừa xe", "Trên cao, cố định",
                                     "Đếm tay (ground truth), IDF1/MOTA, ít xe"),
    "16630352_3840_2160_25fps.mp4": ("vn_day_medium.mp4", "Ban ngày, mật độ vừa, xe nhỏ ở xa", "Trên cao, cố định",
                                     "Mật độ vừa, xe nhỏ"),
    "13602683_3840_2160_24fps.mp4": ("vn_night_dense.mp4", "Ban đêm, đông xe, cây che một góc", "Trên cao, trôi nhẹ",
                                     "Ánh sáng yếu + đông xe + che khuất"),
    "20079154-uhd_3840_2160_24fps.mp4": ("vn_night_light.mp4", "Ban đêm, ít xe, đèn đường vàng", "Trên cao, trôi chậm",
                                         "Ánh sáng yếu, ít xe"),
    "13275193-hd_1920_1080_60fps.mp4": ("vn_street_dense.mp4", "Ban ngày, rất đông xe máy", "Ngang tầm đường, trôi",
                                        "Rất đông + che khuất nặng"),
    "18276038-hd_1920_1080_50fps.mp4": ("vn_moving_camera.mp4", "Ban ngày, hỗn hợp, có xe buýt/xe tải", "Máy di chuyển",
                                        "Chỉ minh họa phát hiện, KHÔNG dùng để đếm"),
}


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise SystemExit("Cần cài: python -m pip install imageio-ffmpeg")
        return exe


def info(path):
    c = cv2.VideoCapture(path)
    fps, n = c.get(cv2.CAP_PROP_FPS), int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    c.release()
    return w, h, round(fps, 2), n, round(n / fps, 1) if fps else 0


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    exe = ffmpeg_exe()
    rows = []
    for src_name, (dst_name, cond, cam, use) in PLAN.items():
        src, dst = os.path.join(SRC_DIR, src_name), os.path.join(OUT_DIR, dst_name)
        if not os.path.exists(src):
            print(f"BỎ QUA (không thấy): {src}")
            continue
        sw, sh, sfps, _, _ = info(src)
        if not os.path.exists(dst):
            if (sw, sh) == (1920, 1080):
                cmd = [exe, "-y", "-loglevel", "error", "-i", src, "-c:v", "copy", "-an", dst]
            else:   # 4K -> 1080p, giữ FPS gốc, chất lượng cao
                cmd = [exe, "-y", "-loglevel", "error", "-i", src, "-vf", "scale=1920:1080",
                       "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-an", dst]
            print(f"Đang xử lý {src_name} -> {dst_name} ...")
            subprocess.run(cmd, check=True)
        w, h, fps, n, dur = info(dst)
        assert (w, h) == (1920, 1080) and abs(fps - sfps) < 0.1, f"Sai thông số {dst}: {w}x{h} {fps}fps"
        rows.append(dict(file=dst_name, nguon_goc=src_name, do_phan_giai_goc=f"{sw}x{sh}",
                         do_phan_giai=f"{w}x{h}", fps=fps, so_frame=n, thoi_luong_s=dur,
                         dieu_kien=cond, camera=cam, muc_dich=use, link_nguon="", tac_gia="", giay_phep=""))
        print(f"  OK {dst_name}: {w}x{h} | {fps} FPS | {n} frame | {dur} s")

    manifest = os.path.join(OUT_DIR, "manifest.csv")
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print(f"\nĐã ghi {manifest}. Nhớ điền cột link_nguon, tac_gia, giay_phep.")


if __name__ == "__main__":
    main()
