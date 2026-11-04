"""
manual_count.py - công cụ ĐẾM TAY xe qua vạch để làm ground truth (sai số đếm).

Chạy từ thư mục gốc HTGSGT:
    python src/manual_count.py --video data/videos/vn/vn_day_light_gt.mp4

Vạch vàng ở cùng vị trí với hệ thống (mặc định 60% chiều cao). Bấm phím đúng lúc TÂM xe đi qua vạch.

PHÍM
  c = ô tô (car)      m = xe máy (motorcycle)     b = xe buýt (bus)     t = xe tải (truck)
  d = đổi hướng đang ghi (xuống / lên)          z = hoàn tác sự kiện cuối
  SPACE = dừng / chạy     a / s = lùi / tiến 1 frame (khi dừng)     j / l = lùi / tiến 2 giây
  [ / ] = chậm hơn / nhanh hơn (0.1x ... 2x)     q hoặc ESC = lưu và thoát

Kết quả lưu (và tự lưu sau mỗi lần bấm) ở data/ground_truth/<tên_video>_manual.csv.
Chạy lại lệnh cũ sẽ nạp tiếp file đã có, nhảy tới sự kiện cuối để đếm tiếp.
Đếm nhiều lượt (vd lượt 1 xe máy, lượt 2 ô tô): thêm --start 1 để quay về đầu video; sự kiện mới được ghi thêm
vào cùng file. Phím z chỉ hoàn tác các lần bấm trong lần mở hiện tại.

ĐẾM MỘT ĐOẠN (đỡ mất thời gian): --end 90 -> chỉ đếm 90 giây đầu, tới đó video tự dừng.
Khi đánh giá nhớ dùng cùng đoạn: python src/eval_counting.py ... --to 90
Lượt KIỂM TRA LẠI (giảm bỏ sót): chạy lại với --start 1; mỗi xe đã bấm sẽ hiện chữ xanh "DA DEM" đúng lúc
nó qua vạch -> xe nào qua vạch mà KHÔNG hiện chữ là xe bị sót, bấm bổ sung.
"""
import argparse
import collections
import csv
import os

import cv2

KEYS = {ord("c"): "car", ord("m"): "motorcycle", ord("b"): "bus", ord("t"): "truck"}
TYPES = ["car", "motorcycle", "bus", "truck"]
SPEEDS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def load_events(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [dict(frame=int(r["frame"]), time_s=float(r["time_s"]), vehicle_type=r["vehicle_type"],
                     direction=r["direction"]) for r in csv.DictReader(f)]


def save_events(path, events):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time_s", "vehicle_type", "direction"])
        w.writeheader()
        w.writerows(sorted(events, key=lambda e: e["frame"]))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--line", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=1280, help="bề rộng cửa sổ hiển thị")
    ap.add_argument("--zone", default=None,
                    help='vùng đếm theo chiều ngang, vd "0.10,0.95" (giống --zone của step3_counting); ngoài vùng vẽ màu đỏ')
    ap.add_argument("--start", type=int, default=None,
                    help="bắt đầu từ frame này (vd 1 để đếm lượt thứ hai từ đầu video); mặc định: sau sự kiện cuối")
    ap.add_argument("--end", type=float, default=None,
                    help="chỉ đếm tới giây này (vd 90); video tự dừng ở đó")
    a = ap.parse_args()

    out = a.out or os.path.join("data", "ground_truth",
                                os.path.splitext(os.path.basename(a.video))[0] + "_manual.csv")
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.end:
        n = min(n, int(a.end * fps) + 1)          # không cho chạy quá đoạn cần đếm
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = a.width / W
    line_y = int(H * a.line)

    events = load_events(out)
    pos = max([e["frame"] for e in events], default=1)   # frame hiện tại, đánh số từ 1 như step3_counting
    if a.start is not None:
        pos = max(1, a.start)
    if events:
        print(f"Đã nạp {len(events)} sự kiện từ {out} ({dict(collections.Counter(e['vehicle_type'] for e in events))}), "
              f"bắt đầu từ frame {pos}")
    session = []          # các sự kiện bấm trong lần mở này, để phím z chỉ hoàn tác lần bấm gần nhất
    paused, speed_i, direction = True, SPEEDS.index(0.5), "down"
    cache = collections.OrderedDict()

    def get(i):
        i = max(1, min(n, i))
        if i in cache:
            return i, cache[i]
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i - 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i - 1)
        ok, f = cap.read()
        if not ok:
            return i, None
        cache[i] = f
        while len(cache) > 300:
            cache.popitem(last=False)
        return i, f

    win = "Dem tay - " + os.path.basename(a.video)
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    flash = 0
    while True:
        pos, frame = get(pos)
        if frame is None:
            paused = True
            pos -= 1
            continue
        view = cv2.resize(frame, (int(W * scale), int(H * scale)))
        ly = int(line_y * scale)
        vw = view.shape[1]
        if a.zone:
            z0, z1 = (float(v) for v in a.zone.split(","))
            x0, x1 = int(vw * z0), int(vw * z1)
            cv2.line(view, (0, ly), (x0, ly), (0, 0, 255), 2)
            cv2.line(view, (x1, ly), (vw, ly), (0, 0, 255), 2)
            for x in (x0, x1):
                cv2.line(view, (x, ly - 25), (x, ly + 25), (0, 255, 255), 2)
            cv2.line(view, (x0, ly), (x1, ly), (0, 255, 255), 2)
        else:
            cv2.line(view, (0, ly), (vw, ly), (0, 255, 255), 2)
        # sự kiện đã bấm ở gần frame này -> hiện chữ để lượt kiểm tra lại thấy xe nào đã được đếm
        near = [e for e in events if abs(e["frame"] - pos) <= max(2, int(0.3 * fps))]
        for k_, e in enumerate(near):
            cv2.putText(view, f"DA DEM: {e['vehicle_type']}", (vw - 330, ly - 12 - 30 * k_),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
        if pos >= n and a.end:
            cv2.putText(view, f"HET DOAN DEM ({a.end:.0f}s) - bam q de luu", (10, view.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cnt = collections.Counter(e["vehicle_type"] for e in events)
        hud = [f"frame {pos}/{n}  t={pos / fps:6.1f}s  toc do {SPEEDS[speed_i]}x  {'DUNG' if paused else 'CHAY'}",
               f"huong dang ghi: {direction.upper()}   (d de doi)",
               "  ".join(f"{t}:{cnt[t]}" for t in TYPES) + f"   tong:{len(events)}"]
        box = view[0:30 * len(hud) + 10, 0:620]
        box[:] = (box * 0.35).astype(box.dtype)            # nền tối phía sau chữ cho dễ đọc
        for k, s in enumerate(hud):
            cv2.putText(view, s, (10, 28 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        if flash > 0:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 255, 0), 6)
            flash -= 1
        cv2.imshow(win, view)

        delay = 0 if paused else max(1, int(1000 / (fps * SPEEDS[speed_i])))
        k = cv2.waitKey(delay) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k in KEYS:
            ev = dict(frame=pos, time_s=round((pos - 1) / fps, 3), vehicle_type=KEYS[k], direction=direction)
            events.append(ev)
            session.append(ev)
            save_events(out, events)
            flash = 3
            print(f"+ {KEYS[k]:10s} frame {pos} ({direction})  tổng {len(events)}")
        elif k == ord("z") and session:
            e = session.pop()           # chỉ hoàn tác lần bấm gần nhất trong lần mở này
            events.remove(e)
            save_events(out, events)
            print(f"- hoàn tác {e['vehicle_type']} frame {e['frame']}")
        elif k == ord("d"):
            direction = "up" if direction == "down" else "down"
        elif k == ord(" "):
            paused = not paused
        elif k == ord("a"):
            paused, pos = True, pos - 1
        elif k == ord("s"):
            paused, pos = True, pos + 1
        elif k == ord("j"):
            pos -= int(2 * fps)
        elif k == ord("l"):
            pos += int(2 * fps)
        elif k == ord("["):
            speed_i = max(0, speed_i - 1)
        elif k == ord("]"):
            speed_i = min(len(SPEEDS) - 1, speed_i + 1)
        elif k == 255 and not paused:      # không bấm gì -> chạy tiếp
            if pos >= n:
                paused = True
            else:
                pos += 1

    save_events(out, events)
    cap.release()
    cv2.destroyAllWindows()
    cnt = collections.Counter(e["vehicle_type"] for e in events)
    print(f"\nĐã lưu {len(events)} sự kiện vào {out}")
    print({t: cnt[t] for t in TYPES})


if __name__ == "__main__":
    main()
