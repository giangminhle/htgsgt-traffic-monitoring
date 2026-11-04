"""
eval_mot.py - tính chỉ số THEO DÕI (tracking): MOTA, IDF1, IDP, IDR, số lần đổi ID (IDSW)...
so sánh kết quả tracking của hệ thống (file --mot-out của step3_counting.py) với ground truth gán trên CVAT.

Chạy từ thư mục gốc HTGSGT (cần: python -m pip install motmetrics):
    python src/eval_mot.py --gt "C:\\Users\\ASUS\\Downloads\\<file export MOT 1.1>.zip" \\
        --meta data/mot_gt/vn_day_medium_clip.json \\
        --pred M1=output/mot/vn_day_medium_clip_M1.txt --pred M3=output/mot/vn_day_medium_clip_M3.txt

Quy ước:
- Chỉ chấm trong vùng ROI (lưu trong file .json của clip): một box được tính nếu TÂM box nằm trong ROI,
  áp dụng giống nhau cho cả ground truth và hệ thống. Xe ngoài ROI (xa, nhỏ, làn phụ) không tính.
- Ghép box theo IoU >= 0.5 (chuẩn MOTChallenge). Không xét loại xe (tracking đánh giá việc giữ ID).
"""
import argparse
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd


def load_gt(path):
    """CVAT 'MOT 1.1' export: gt/gt.txt = frame,id,x,y,w,h,not_ignored,class,visibility (frame tính từ 1)."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.replace("\\", "/").endswith("gt/gt.txt") or n.endswith("gt.txt")]
            if not name:
                raise SystemExit(f"Không thấy gt/gt.txt trong {path}. Hãy export đúng định dạng 'MOT 1.1'.")
            txt = z.read(name[0]).decode("utf-8")
    else:
        txt = open(path, encoding="utf-8").read()
    df = pd.read_csv(io.StringIO(txt), header=None)
    df = df.iloc[:, :9]
    df.columns = ["frame", "id", "x", "y", "w", "h", "not_ignored", "cls", "vis"][:df.shape[1]]
    if "not_ignored" in df:
        df = df[df.not_ignored != 0]
    return df[["frame", "id", "x", "y", "w", "h"]].astype(float)


def load_pred(path):
    df = pd.read_csv(path, header=None).iloc[:, :6]
    df.columns = ["frame", "id", "x", "y", "w", "h"]
    return df.astype(float)


def in_roi(df, roi, W, H):
    cx, cy = (df.x + df.w / 2) / W, (df.y + df.h / 2) / H
    return df[(cx >= roi[0]) & (cx <= roi[2]) & (cy >= roi[1]) & (cy <= roi[3])]


def iou_dist(a, b, max_iou=0.5):
    """Khoảng cách 1 - IoU giữa box GT (a) và box hệ thống (b), dạng x,y,w,h; NaN nếu IoU < max_iou.
    (Tự viết thay cho motmetrics.distances.iou_matrix vì hàm đó lỗi với NumPy 2.)"""
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    iou = inter / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - inter + 1e-9)
    d = 1 - iou
    d[iou < max_iou] = np.nan
    return d


def drop_small(gt, pred, min_h):
    """Bỏ qua xe quá nhỏ (box GT cao < min_h px), như vùng 'ignore' của MOTChallenge: box GT nhỏ bị loại,
    box hệ thống trùng (IoU >= 0.5) với một box GT nhỏ cũng bị loại -> phát hiện được xe nhỏ không bị tính là FP;
    box hệ thống nhỏ (< 0.8 * min_h) không trùng box GT lớn nào cũng bị loại."""
    small, big = gt[gt.h < min_h], gt[gt.h >= min_h]
    keep = []
    sb, bb = dict(tuple(small.groupby("frame"))), dict(tuple(big.groupby("frame")))
    for f, p in pred.groupby("frame"):
        k = np.ones(len(p), bool)
        xywh = p[["x", "y", "w", "h"]].values
        if f in sb:
            d = iou_dist(sb[f][["x", "y", "w", "h"]].values, xywh)
            k &= ~(~np.isnan(d)).any(0)
        if f in bb:
            hit_big = (~np.isnan(iou_dist(bb[f][["x", "y", "w", "h"]].values, xywh))).any(0)
        else:
            hit_big = np.zeros(len(p), bool)
        k &= (p.h.values >= 0.8 * min_h) | hit_big
        keep.append(p[k])
    return big, (pd.concat(keep) if keep else pred.iloc[:0])


def evaluate(gt, pred, n_frames, name):
    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=False)
    g_by, p_by = dict(tuple(gt.groupby("frame"))), dict(tuple(pred.groupby("frame")))
    for f in range(1, n_frames + 1):
        g = g_by.get(f, gt.iloc[:0]); p = p_by.get(f, pred.iloc[:0])
        d = iou_dist(g[["x", "y", "w", "h"]].values, p[["x", "y", "w", "h"]].values)
        acc.update(g.id.astype(int).tolist(), p.id.astype(int).tolist(), d, frameid=f)
    mh = mm.metrics.create()
    cols = ["num_frames", "num_unique_objects", "mota", "motp", "idf1", "idp", "idr", "recall", "precision",
            "num_switches", "num_fragmentations", "num_false_positives", "num_misses",
            "mostly_tracked", "partially_tracked", "mostly_lost"]
    s = mh.compute(acc, metrics=cols, name=name)
    s["motp"] = 1 - s["motp"]          # motmetrics trả về khoảng cách (1 - IoU) -> đổi thành IoU trung bình
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="zip export 'MOT 1.1' từ CVAT, hoặc gt.txt")
    ap.add_argument("--meta", required=True, help="file .json do make_mot_clip.py tạo")
    ap.add_argument("--pred", action="append", required=True, help="TÊN=đường_dẫn_mot.txt (lặp lại cho nhiều model)")
    ap.add_argument("--out", default="output/eval/mot_eval.csv")
    ap.add_argument("--min-h", type=float, default=0,
                    help="bỏ qua xe có box GT cao dưới N px (vd 60: chỉ chấm xe đủ lớn); 0 = chấm tất cả")
    a = ap.parse_args()

    m = json.load(open(a.meta, encoding="utf-8"))
    W, H, roi, nf = m["width"], m["height"], m["roi"], m["n_frames"]
    gt_all = load_gt(a.gt)
    if gt_all.frame.max() > nf:
        raise SystemExit(f"GT có frame {int(gt_all.frame.max())} > số frame clip {nf}: export nhầm task/clip?")
    gt = in_roi(gt_all, roi, W, H)
    print(f"Clip: {m['source']} | {nf} frame ({nf / m['fps']:.1f}s) | ROI {roi}")
    print(f"Ground truth: {gt_all.id.nunique()} track ({len(gt_all)} box), trong ROI: {gt.id.nunique()} track, "
          f"{len(gt)} box, trung bình {len(gt) / nf:.1f} xe/frame\n")

    if a.min_h:
        print(f"Chỉ chấm xe có box cao >= {a.min_h:g}px: còn {(gt.h >= a.min_h).sum()} box GT\n")
    rows = []
    for item in a.pred:
        name, path = item.split("=", 1) if "=" in item else (os.path.basename(item), item)
        pred = in_roi(load_pred(path), roi, W, H)
        pred = pred[pred.frame <= nf]
        g = gt
        if a.min_h:
            g, pred = drop_small(gt, pred, a.min_h)
        rows.append(evaluate(g, pred, nf, name))
    res = pd.concat(rows)
    show = res.rename(columns={
        "mota": "MOTA", "idf1": "IDF1", "idp": "IDP", "idr": "IDR", "motp": "MOTP(IoU)", "recall": "Recall",
        "precision": "Precision", "num_switches": "IDSW", "num_fragmentations": "Frag",
        "num_false_positives": "FP", "num_misses": "FN", "num_unique_objects": "GT_tracks",
        "mostly_tracked": "MT", "partially_tracked": "PT", "mostly_lost": "ML"})
    pd.set_option("display.width", 200)
    print(show[["MOTA", "IDF1", "IDP", "IDR", "MOTP(IoU)", "Recall", "Precision", "IDSW", "Frag", "FP", "FN",
                "GT_tracks", "MT", "PT", "ML"]].round(3).to_string())
    print("\nMOTA = 1 - (FN + FP + IDSW) / số box GT | IDF1: tỷ lệ box được gán ĐÚNG danh tính trong suốt đoạn"
          "\nMT/ML: số track GT được theo dõi >= 80% / <= 20% thời gian xuất hiện")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res.to_csv(a.out)
    print(f"Đã lưu {a.out}")


if __name__ == "__main__":
    main()
