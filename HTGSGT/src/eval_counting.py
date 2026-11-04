"""
eval_counting.py - so sánh số đếm của HỆ THỐNG với số ĐẾM TAY (ground truth).

Chạy từ thư mục gốc HTGSGT:
    python src/eval_counting.py --gt data/ground_truth/vn_day_light_gt_manual.csv --run 7
(--run là run_id trong dashboard / PostgreSQL; hoặc dùng --pred file.csv có cột frame,vehicle_type)

Hai mức đánh giá:
1. Theo TỔNG SỐ (count-level): mỗi loại xe, hệ thống đếm bao nhiêu so với đếm tay -> sai số tuyệt đối, %.
2. Theo TỪNG SỰ KIỆN (event-level): ghép mỗi lần đếm của hệ thống với một lần đếm tay gần nhất về thời gian
   (trong khoảng --tol giây). Phân biệt: đếm đúng, đếm đúng xe nhưng sai loại, đếm sót, đếm thừa.
   Nhờ vậy hai lỗi trái dấu (một sót + một thừa) không tự triệt tiêu như khi chỉ so tổng.
"""
import argparse
import collections
import csv
import os

TYPES = ["car", "motorcycle", "bus", "truck"]


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return [dict(frame=int(r["frame"]), vehicle_type=r["vehicle_type"]) for r in csv.DictReader(f)]


def read_run(run_id, gt_path=None):
    import db_handler as db
    from sqlalchemy import text
    with db.engine.connect() as c:
        if run_id == 0:      # --run 0: lấy run MỚI NHẤT của đúng video ứng với file đếm tay
            stem = os.path.basename(gt_path).replace("_manual.csv", "")
            r = c.execute(text("SELECT max(run_id) FROM processing_runs WHERE video_source ILIKE :v"),
                          dict(v=f"%{stem}.%")).scalar()
            if r is None:
                raise SystemExit(f"Không có run nào của video {stem}")
            run_id = r
        rows = c.execute(text("SELECT frame_idx, vehicle_type FROM vehicles WHERE run_id = :r ORDER BY frame_idx"),
                         dict(r=run_id)).fetchall()
        meta = c.execute(text("SELECT video_source, model_name, video_fps FROM processing_runs WHERE run_id = :r"),
                         dict(r=run_id)).fetchone()
    if meta is None:
        raise SystemExit(f"Không có run_id {run_id}")
    return [dict(frame=r[0], vehicle_type=r[1]) for r in rows], meta, run_id


def match_events(gt, pred, tol_frames):
    """Ghép tham lam theo độ lệch thời gian nhỏ nhất: ưu tiên cặp cùng loại xe, sau đó mới tới cặp khác loại."""
    used_g, used_p, pairs = set(), set(), []
    for same_class in (True, False):
        cand = sorted(
            (abs(g["frame"] - p["frame"]), i, j)
            for i, g in enumerate(gt) if i not in used_g
            for j, p in enumerate(pred) if j not in used_p
            if abs(g["frame"] - p["frame"]) <= tol_frames
            and ((g["vehicle_type"] == p["vehicle_type"]) == same_class)
        )
        for d, i, j in cand:
            if i in used_g or j in used_p:
                continue
            used_g.add(i); used_p.add(j)
            pairs.append((i, j, d))
    missed = [gt[i] for i in range(len(gt)) if i not in used_g]
    extra = [pred[j] for j in range(len(pred)) if j not in used_p]
    return pairs, missed, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", type=int, help="run_id; 0 = run mới nhất của video ứng với --gt")
    g.add_argument("--pred")
    ap.add_argument("--fps", type=float, default=None, help="chỉ cần khi dùng --pred")
    ap.add_argument("--tol", type=float, default=1.0, help="độ lệch thời gian tối đa (giây) khi ghép sự kiện")
    ap.add_argument("--out", default=None)
    ap.add_argument("--from", dest="t_from", type=float, default=0.0, help="chỉ đánh giá từ giây này")
    ap.add_argument("--to", dest="t_to", type=float, default=None,
                    help="chỉ đánh giá tới giây này (dùng khi chỉ đếm tay một đoạn, vd --to 90)")
    a = ap.parse_args()

    gt = read_csv(a.gt)
    if a.run is not None:
        pred, (video, model, fps), a.run = read_run(a.run, a.gt)
        label = f"run #{a.run} | {video} | {model}"
    else:
        pred, fps, label = read_csv(a.pred), (a.fps or 30.0), os.path.basename(a.pred)
    tol_frames = int(round(a.tol * fps))
    if a.t_from or a.t_to:
        lo, hi = a.t_from * fps, (a.t_to * fps if a.t_to else float("inf"))
        gt = [e for e in gt if lo <= e["frame"] <= hi]
        pred = [e for e in pred if lo <= e["frame"] <= hi]
        label += f" | đoạn {a.t_from:g}s-{a.t_to if a.t_to else 'hết'}s"

    print(f"=== {label} ===")
    print(f"Ground truth: {os.path.basename(a.gt)} | độ lệch ghép tối đa {a.tol}s ({tol_frames} frame)\n")

    # 1. theo tổng số
    cg = collections.Counter(e["vehicle_type"] for e in gt)
    cp = collections.Counter(e["vehicle_type"] for e in pred)
    rows = []
    print(f"{'Loại xe':12s} {'Đếm tay':>8s} {'Hệ thống':>9s} {'Sai số':>7s} {'Sai số %':>9s} {'Độ chính xác':>13s}")
    for t in TYPES + ["TỔNG"]:
        ng = sum(cg.values()) if t == "TỔNG" else cg[t]
        npd = sum(cp.values()) if t == "TỔNG" else cp[t]
        err = npd - ng
        pct = (abs(err) / ng * 100) if ng else float("nan")
        acc = (1 - abs(err) / ng) * 100 if ng else float("nan")
        rows.append(dict(loai=t, dem_tay=ng, he_thong=npd, sai_so=err, sai_so_pct=round(pct, 2),
                         do_chinh_xac_pct=round(acc, 2)))
        print(f"{t:12s} {ng:8d} {npd:9d} {err:+7d} {pct:8.1f}% {acc:12.1f}%")

    # 2. theo từng sự kiện
    pairs, missed, extra = match_events(gt, pred, tol_frames)
    same = sum(1 for i, j, _ in pairs if gt[i]["vehicle_type"] == pred[j]["vehicle_type"])
    wrong = len(pairs) - same
    P = len(pairs) / len(pred) if pred else 0
    R = len(pairs) / len(gt) if gt else 0
    F1 = 2 * P * R / (P + R) if P + R else 0
    print(f"\nTheo từng sự kiện: ghép được {len(pairs)} | đúng loại {same} | sai loại {wrong} | "
          f"đếm sót {len(missed)} | đếm thừa {len(extra)}")
    print(f"Precision (phát hiện lượt qua vạch) = {P:.3f} | Recall = {R:.3f} | F1 = {F1:.3f} | "
          f"tỷ lệ đúng loại trong các lượt ghép = {same / len(pairs) if pairs else 0:.3f}")
    if pairs:
        lag = sorted(d for _, _, d in pairs)
        print(f"Độ lệch thời gian trung vị giữa đếm tay và hệ thống: {lag[len(lag) // 2] / fps:.2f}s")

    conf = collections.Counter((gt[i]["vehicle_type"], pred[j]["vehicle_type"]) for i, j, _ in pairs)
    print("\nMa trận nhầm lẫn (hàng = đếm tay, cột = hệ thống, 'sót' = không được đếm):")
    print(f"{'':12s}" + "".join(f"{t:>11s}" for t in TYPES) + f"{'sót':>7s}")
    for tg in TYPES:
        ms = sum(1 for e in missed if e["vehicle_type"] == tg)
        print(f"{tg:12s}" + "".join(f"{conf[(tg, tp)]:11d}" for tp in TYPES) + f"{ms:7d}")
    print(f"{'thừa':12s}" + "".join(f"{sum(1 for e in extra if e['vehicle_type'] == tp):11d}" for tp in TYPES))

    out = a.out or os.path.join("output", "eval", os.path.splitext(os.path.basename(a.gt))[0]
                                + (f"__run{a.run}" if a.run is not None else "__pred") + ".csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
        f.write(f"\nghep_duoc,{len(pairs)}\ndung_loai,{same}\nsai_loai,{wrong}\ndem_sot,{len(missed)}\n"
                f"dem_thua,{len(extra)}\nprecision,{P:.4f}\nrecall,{R:.4f}\nf1,{F1:.4f}\n")
    print(f"\nĐã lưu {out}")


if __name__ == "__main__":
    main()
