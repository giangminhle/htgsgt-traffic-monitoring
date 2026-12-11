"""
make_report_charts.py - vẽ các biểu đồ số liệu cho báo cáo từ dữ liệu thực nghiệm.

Chạy từ thư mục gốc HTGSGT:
    python src/make_report_charts.py --out anh_baocao

Nguồn số liệu:
  - output/eval/fps_yolov8s_S5.csv            (bench_fps.py, 3 lần đo mỗi video)
  - output/eval/mot_eval.csv                  (eval_mot.py, xe cao từ 60 px)
  - data/ground_truth/IMG_4716_manual.csv     (đếm tay, 90 giây đầu)
  - output/val/COCO.csv, output/val/S5.csv    (sự kiện đếm của hệ thống, --events-out)
  - output/eval/*_manual__runNN.csv           (eval_counting.py, F1 đếm trên video kiểm thử)
  - Kết quả phát hiện trên tập kiểm thử: eval_M1_M4.csv (cell C.10) và cell C.13 trên Colab,
    chép vào DETECTION bên dưới vì tệp gốc nằm trên Google Drive.
"""
import argparse
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

# ---------------- giao diện chung (in trên giấy A4, chữ đen, nền trắng) ----------------
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd6"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"          # 3 màu phân loại đầu tiên (đã kiểm tra mù màu)
HATCH = {S1: "", S2: "////", S3: "...."}              # thêm vân để phân biệt khi in đen trắng
plt.rcParams.update({
    "font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220, "hatch.color": "white",
    "hatch.linewidth": 0.8,
})
VI = lambda x: f"{x:.3f}".replace(".", ",")
TYPES = ["car", "motorcycle", "bus", "truck"]

# Kết quả phát hiện trên tập kiểm thử (mAP50, Precision, Recall) - cell C.10 và C.13
DETECTION = [  # tên, test_vn mAP50, test_vn xe máy mAP50, test_ua mAP50, test_vn P, test_vn R
    ("COCO", 0.195, 0.020, 0.771, 0.240, 0.326),
    ("UA",   0.302, 0.000, 0.859, 0.332, 0.365),
    ("M1",   0.893, 0.811, 0.715, 0.827, 0.867),
    ("M2",   0.880, 0.840, 0.472, 0.819, 0.858),
    ("M3",   0.892, 0.828, 0.848, 0.854, 0.847),
    ("M4",   0.882, 0.846, 0.465, 0.817, 0.852),
    ("S3",   0.882, 0.843, 0.808, 0.832, 0.858),
    ("N5",   0.876, 0.819, 0.881, 0.865, 0.835),
    ("S5",   0.897, 0.850, 0.890, 0.870, 0.837),
]
# Video kiểm thử và run của từng mô hình (eval_counting.py)
COUNT_RUNS = [  # nhãn, tệp đếm tay, run M1, run M3, run S5
    ("self_day_test", "self_day_test_manual", 26, 28, 36),
    ("self_dusk_test", "self_dusk_test_manual", 27, 29, 37),
    ("vn_day_light_gt", "vn_day_light_gt_manual", 20, 30, 38),   # run 20 = cấu hình E của M1 (Bảng 3.7)
    ("vn_day_medium", "vn_day_medium_manual", 24, 31, 39),
    ("vn_night_light", "vn_night_light_manual", 25, 32, 40),
]


def bars(ax, groups, series, width=0.26, labels_for=None):
    """Cột nhóm: series = [(tên, màu, giá trị...)]; labels_for = tên series được ghi số trên cột."""
    n = len(series)
    for k, (name, color, vals) in enumerate(series):
        xs = [g + (k - (n - 1) / 2) * width for g in range(len(groups))]
        b = ax.bar(xs, vals, width=width * 0.92, color=color, edgecolor="white", linewidth=0.8,
                   hatch=HATCH.get(color, ""), label=name, zorder=2)
        if labels_for and name in labels_for:
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.012, VI(v), ha="center", va="bottom", fontsize=7.5, color=INK, rotation=90)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def chart_detection(out):
    names = [d[0] for d in DETECTION]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, gridspec_kw=dict(hspace=0.35))
    bars(a1, names, [("test_vn, 4 lớp", S1, [d[1] for d in DETECTION]),
                     ("test_vn, xe máy", S2, [d[2] for d in DETECTION]),
                     ("test_ua, 3 lớp", S3, [d[3] for d in DETECTION])])
    a1.set_ylim(0, 1.05); a1.set_ylabel("mAP50")
    a1.set_title("(a) mAP50 trên hai tập kiểm thử", fontsize=10, loc="left", color=INK)
    a1.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5, handlelength=1.6)
    a1.set_ylim(0, 1.18)
    bars(a2, names, [("Precision", S1, [d[4] for d in DETECTION]),
                     ("Recall", S2, [d[5] for d in DETECTION])], width=0.34)
    a2.set_ylim(0, 1.18); a2.set_ylabel("Giá trị")
    a2.set_title("(b) Precision và Recall trên test_vn (4 lớp)", fontsize=10, loc="left", color=INK)
    a2.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5, handlelength=1.6)
    for ax in (a1, a2):
        for t in ax.get_xticklabels():
            if t.get_text() == "S5":
                t.set_fontweight("bold")
    a2.set_xlabel("Mô hình (COCO, UA: trước khi tinh chỉnh với dữ liệu Việt Nam; S5: mô hình cuối)")
    fig.savefig(os.path.join(out, "chart_detection.png"), bbox_inches="tight"); plt.close(fig)


def read_events(p):
    with open(p, encoding="utf-8-sig") as f:
        return [dict(frame=int(r["frame"]), vehicle_type=r["vehicle_type"]) for r in csv.DictReader(f)]


def match_events(gt, pred, tol):
    """Giống eval_counting.py: ghép tham lam theo độ lệch thời gian, ưu tiên cặp cùng loại xe."""
    used_g, used_p, pairs = set(), set(), []
    for same in (True, False):
        cand = sorted((abs(g["frame"] - p["frame"]), i, j) for i, g in enumerate(gt) if i not in used_g
                      for j, p in enumerate(pred) if j not in used_p
                      if abs(g["frame"] - p["frame"]) <= tol and ((g["vehicle_type"] == p["vehicle_type"]) == same))
        for d, i, j in cand:
            if i in used_g or j in used_p:
                continue
            used_g.add(i); used_p.add(j); pairs.append((i, j))
    return pairs, [gt[i] for i in range(len(gt)) if i not in used_g], [pred[j] for j in range(len(pred)) if j not in used_p]


def counting_matrix(gt_path, pred_path, fps=29.97, to_s=90):
    gt = [e for e in read_events(gt_path) if e["frame"] <= to_s * fps]
    pred = [e for e in read_events(pred_path) if e["frame"] <= to_s * fps]
    pairs, missed, extra = match_events(gt, pred, int(round(fps)))
    m = [[0] * 5 for _ in range(5)]          # hàng: đếm tay (4 loại + "thừa"); cột: hệ thống (4 loại + "sót")
    for i, j in pairs:
        m[TYPES.index(gt[i]["vehicle_type"])][TYPES.index(pred[j]["vehicle_type"])] += 1
    for e in missed:
        m[TYPES.index(e["vehicle_type"])][4] += 1
    for e in extra:
        m[4][TYPES.index(e["vehicle_type"])] += 1
    P, R = len(pairs) / len(pred), len(pairs) / len(gt)
    return m, P, R, 2 * P * R / (P + R)


def chart_counting_confusion(base, out):
    gt = os.path.join(base, "data", "ground_truth", "IMG_4716_manual.csv")
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), gridspec_kw=dict(wspace=0.45))
    lab_r = ["car", "motorcycle", "bus", "truck", "(thừa)"]
    lab_c = ["car", "motor-\ncycle", "bus", "truck", "(sót)"]
    for ax, (name, title) in zip(axes, [("COCO", "(a) YOLOv8 gốc (COCO)"), ("S5", "(b) Mô hình S5")]):
        m, P, R, F = counting_matrix(gt, os.path.join(base, "output", "val", f"{name}.csv"))
        ax.imshow(m, cmap=cmap, norm=PowerNorm(0.45, vmin=0, vmax=max(max(r) for r in m)))
        for i in range(5):
            for j in range(5):
                if i == 4 and j == 4:
                    continue
                v = m[i][j]
                dark = v > 0.35 * max(max(r) for r in m)
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                        color="white" if dark else (INK if v else "#a9a8a2"))
        ax.add_patch(plt.Rectangle((3.5, 3.5), 1, 1, color="white", zorder=3))
        ax.set_xticks(range(5)); ax.set_xticklabels(lab_c, fontsize=8)
        ax.set_yticks(range(5)); ax.set_yticklabels(lab_r, fontsize=8)
        ax.set_xlabel("Hệ thống đếm", fontsize=9); ax.set_ylabel("Đếm tay", fontsize=9)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(3.5, color="white", lw=2); ax.axvline(3.5, color="white", lw=2)
        ax.set_title(f"{title}\nP {VI(P)} · R {VI(R)} · F1 {VI(F)}", fontsize=9.5, color=INK)
    fig.savefig(os.path.join(out, "chart_count_confusion.png"), bbox_inches="tight"); plt.close(fig)


def eval_f1(base, gt_stem, run):
    p = os.path.join(base, "output", "eval", f"{gt_stem}__run{run}.csv")
    with open(p, encoding="utf-8-sig") as f:
        for line in f:
            if line.startswith("f1,"):
                return float(line.split(",")[1])
    raise ValueError(p)


def chart_counting_f1(base, out):
    vids, series = [], {"M1": [], "M3": [], "S5": []}
    for label, stem, r1, r3, r5 in COUNT_RUNS:
        vids.append(label)
        for name, r in (("M1", r1), ("M3", r3), ("S5", r5)):
            series[name].append(eval_f1(base, stem, r))
    for name in series:
        series[name].append(sum(series[name]) / len(series[name]))
    groups = ["self_day\n_test", "self_dusk\n_test", "vn_day\n_light_gt", "vn_day\n_medium", "vn_night\n_light", "Trung\nbình"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bars(ax, groups, [("M1", S1, series["M1"]), ("M3", S2, series["M3"]), ("S5 (cuối)", S3, series["S5"])],
         labels_for=["S5 (cuối)"])
    ax.axvline(4.5, color=GRID, lw=1)
    ax.set_ylim(0, 1.12); ax.set_ylabel("F1 đếm (theo sự kiện)")
    ax.legend(ncol=3, loc="upper left", fontsize=8.5)
    fig.savefig(os.path.join(out, "chart_count_f1.png"), bbox_inches="tight"); plt.close(fig)
    return series


def chart_fps(base, out):
    rows = []
    with open(os.path.join(base, "output", "eval", "fps_yolov8s_S5.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("video") and r.get("fps_tb"):
                rows.append((os.path.splitext(r["video"])[0], float(r["fps_video"]), float(r["fps_tb"]), float(r["do_lech"])))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    xs = range(len(rows))
    ax.bar(xs, [r[2] for r in rows], width=0.55, color=S1, edgecolor="white", label="FPS xử lý end-to-end (TB ± ĐLC, 3 lần)", zorder=2)
    ax.errorbar(xs, [r[2] for r in rows], yerr=[r[3] for r in rows], fmt="none", ecolor=INK, capsize=3, lw=1, zorder=3)
    ax.scatter(xs, [r[1] for r in rows], marker="_", s=900, color=INK, linewidths=2, label="FPS của video gốc", zorder=4)
    for x, r in zip(xs, rows):
        ax.text(x, r[2] + r[3] + 1.0, f"{r[2]:.1f}".replace(".", ","), ha="center", fontsize=8, color=INK)
    def tick(n):                       # tách tên dài thành 2 dòng ở dấu "_" cuối cùng của phần đầu
        return n if len(n) <= 9 else n[:n.rfind("_", 0, len(n) - 3)] + "\n" + n[n.rfind("_", 0, len(n) - 3):]
    ax.set_xticks(list(xs)); ax.set_xticklabels([tick(r[0]) for r in rows], fontsize=8.5)
    ax.set_ylim(0, 50); ax.set_ylabel("Khung hình / giây")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S1, label="FPS xử lý end-to-end (TB ± ĐLC, 3 lần)"),
                       Line2D([], [], color=INK, lw=2.2, label="FPS của video gốc")],
              loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, fontsize=8.5, handlelength=2.0, columnspacing=2.0)
    fig.savefig(os.path.join(out, "chart_fps.png"), bbox_inches="tight"); plt.close(fig)


def chart_tracking(base, out):
    with open(os.path.join(base, "output", "eval", "mot_eval.csv"), encoding="utf-8-sig") as f:
        d = {r[""]: r for r in csv.DictReader(f)}
    metrics = [("MOTA", "mota"), ("IDF1", "idf1"), ("Recall", "recall"), ("Precision", "precision")]
    series = [(lab, col, [float(d[key][m]) for _, m in metrics]) for lab, col, key in
              (("M1", S1, "M1"), ("M3", S2, "M3"), ("S5 (cuối)", S3, "S5_noex"))]
    # M1, M3 chạy không có vùng loại trừ -> lấy dòng S5_noex để so sánh cùng điều kiện (Bảng 3.11)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bars(ax, [m for m, _ in metrics], series, labels_for=["S5 (cuối)"])
    ax.set_ylim(0, 1.12); ax.set_ylabel("Giá trị")
    ax.legend(ncol=3, loc="upper left", fontsize=8.5)
    fig.savefig(os.path.join(out, "chart_tracking.png"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".", help="thư mục HTGSGT")
    ap.add_argument("--out", default="anh_baocao")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    chart_detection(a.out)
    chart_counting_confusion(a.base, a.out)
    s = chart_counting_f1(a.base, a.out)
    chart_fps(a.base, a.out)
    chart_tracking(a.base, a.out)
    print("F1 trung bình:", {k: round(v[-1], 3) for k, v in s.items()})
    print("Đã lưu 5 biểu đồ vào", a.out)
