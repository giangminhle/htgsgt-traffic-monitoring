# Hệ thống giám sát giao thông bằng thị giác máy tính

Đồ án chuyên ngành — Lê Minh Giang (MSSV 1250080043, lớp 12_DH_CNPM1), Khoa CNTT, Trường ĐH Tài nguyên và Môi trường TP.HCM.
GVHD: ThS. Từ Thanh Trí.

Hệ thống **xử lý video** giao thông có sẵn: phát hiện phương tiện (YOLOv8s đã tinh chỉnh, mô hình S5), theo dõi (ByteTrack),
đếm xe qua vạch ảo, lưu kết quả vào PostgreSQL và hiển thị trên dashboard Streamlit.
4 lớp: `car` (gồm van), `motorcycle`, `bus`, `truck`.

**Video demo:** [Google Drive](https://drive.google.com/drive/folders/1x-cZjWJxRCQztvvXpFgQp-A-f1rIvXbw)

## Cấu trúc

```
HTGSGT/
  src/
    step3_counting.py     pipeline chính (3 luồng): phát hiện + theo dõi + đếm + ghi DB + đo FPS; --show để xem trực tiếp
    db_handler.py         ghi PostgreSQL (mật khẩu đọc từ file .env, không có trong repo)
    app.py                dashboard Streamlit
    bytetrack_final.yaml  cấu hình ByteTrack cuối (bytetrack_vn.yaml, match_thresh 0.7)
    bytetrack_vn.yaml     cấu hình ByteTrack cho giao thông Việt Nam (trước khi tinh chỉnh match_thresh)
    prepare_videos.py     chuẩn hóa video kiểm thử về 1080p
    make_train_frames.py  trích frame + nhãn nháp cho dữ liệu tự gán nhãn
    cvat_yolo.py          đọc nhãn xuất từ CVAT (YOLO 1.1 hoặc XML) về định dạng YOLO
    manual_count.py       công cụ đếm tay (ground truth đếm)
    eval_counting.py      so sánh hệ thống với đếm tay theo từng sự kiện (P, R, F1)
    make_mot_clip.py      cắt đoạn video để gán ground truth tracking trên CVAT
    eval_mot.py           đánh giá tracking (MOTA, IDF1) bằng motmetrics
    tune_tracker.py       thử các cấu hình ByteTrack trên video kiểm định
    bench_fps.py          đo FPS end-to-end (3 lần mỗi video, có ghi DB)
    make_compare_video.py ghép hai video kết quả cạnh nhau để so sánh mô hình
    make_report_charts.py vẽ các biểu đồ số liệu Chương 3 của báo cáo từ output/eval, output/val
    video_info.py         in thông tin video (độ phân giải, FPS, số frame)
    diag_detect.py        chẩn đoán phát hiện (giữ tỷ lệ / kéo giãn)
  colab/
    train_colab.ipynb     notebook Colab đầy đủ (kèm output): chia dữ liệu, huấn luyện, đánh giá
    colab_cells.py        các cell Colab: dựng dữ liệu, huấn luyện M2–M4, S3, N5, S5, đánh giá trên test
    cell_C13_coco_PR.py   Precision/Recall của YOLOv8 gốc (COCO) và mô hình UA (mốc trước tinh chỉnh)
    cell_C14_M3p.py       mô hình đối chứng M3' (không có dữ liệu tự gán nhãn)
  scripts/
    dem_doi_chung_M3p.ps1           chạy đếm và chấm mô hình đối chứng M3' trên 5 video kiểm thử
    do_nhay_nguong_ghep_su_kien.ps1 phân tích độ nhạy của ngưỡng ghép sự kiện khi chấm F1 đếm
  data/
    ground_truth/         file đếm tay (CSV) của các video kiểm định và kiểm thử
    manifest_all.csv      nguồn gốc, tác giả, giấy phép và vai trò của từng video
  requirements.txt        danh sách thư viện (đúng phiên bản đã kiểm thử)
  .env.example            mẫu file cấu hình kết nối PostgreSQL
SQL/
  createdb.sql            tạo bảng vehicles, traffic_stats
  migrate_v2.sql          thêm bảng processing_runs và các cột run_id, frame_idx, direction
```

## Môi trường

- Windows 11, Python 3.11.9, PostgreSQL 18 (pgAdmin), GPU NVIDIA có CUDA 12.4 (không bắt buộc; chạy được trên CPU nhưng chậm hơn).
- Huấn luyện trên Google Colab (GPU T4), Ultralytics 8.4.182.

## Cài đặt

```powershell
cd HTGSGT
python -m venv venv
.\venv\Scripts\Activate.ps1
# GPU NVIDIA (bỏ qua nếu chỉ dùng CPU):
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Cơ sở dữ liệu

1. Tạo database `traffic_monitoring` trong pgAdmin.
2. Chạy lần lượt `SQL/createdb.sql` rồi `SQL/migrate_v2.sql` trên database đó.
3. Sao chép `HTGSGT/.env.example` thành `HTGSGT/.env` và điền `DB_PASSWORD`.

| Bảng | Nội dung |
|---|---|
| `processing_runs` | mỗi lần xử lý một video: mô hình, tham số, thời gian, FPS |
| `vehicles` | từng lượt xe qua vạch: loại xe, track ID, frame, chiều đi |
| `traffic_stats` | số xe theo loại và khung thời gian, dùng cho biểu đồ trên dashboard |

## Chạy hệ thống

Chạy trong thư mục `HTGSGT`, đã kích hoạt venv:

```powershell
# Xử lý một video: phát hiện + theo dõi + đếm, ghi kết quả vào PostgreSQL và xuất video có vẽ box vào output/
python src/step3_counting.py --video data/videos/val_self/IMG_4716.MOV --model models/yolov8s_S5.pt --tracker src/bytetrack_final.yaml --line 0.8
# Thêm --show để xem trực tiếp khi xử lý, --no-db để không ghi PostgreSQL
# Dashboard
python -m streamlit run src/app.py
```

## Dữ liệu và trọng số

Video, dataset đã gộp và trọng số mô hình không nằm trong repo vì dung lượng lớn và giấy phép của video bên thứ ba.

- **UA-DETRAC:** Roboflow `rjacaac1/ua-detrac-dataset-10k`, phiên bản 2; chia lại theo sequence (tỷ lệ 70/15/15, seed 42) trong `colab/train_colab.ipynb`.
- **Vietnamese vehicle:** Roboflow `car-classification/vietnamese-vehicle`, phiên bản 3, giấy phép CC BY 4.0.
- **Dữ liệu tự gán nhãn:** 101 ảnh gán nhãn trên CVAT (3.686 hộp), trích từ video tự quay và video giấy phép mở bằng `make_train_frames.py`, chuyển nhãn bằng `cvat_yolo.py`.
- **Video kiểm định và kiểm thử:** nguồn, tác giả và giấy phép ở `HTGSGT/data/manifest_all.csv`; file đếm tay tương ứng ở `HTGSGT/data/ground_truth/`.
- **Huấn luyện lại mô hình:** mở `colab/train_colab.ipynb` trên Colab, chạy theo thứ tự ghi ở đầu notebook. Trọng số cuối (`yolov8s_S5.pt`) đặt vào `HTGSGT/models/`.

## Kết quả chính (mô hình cuối S5)

- mAP50 trên tập kiểm thử Việt Nam: 0,195 (YOLOv8 gốc, COCO) → 0,897; riêng xe máy 0,020 → 0,850.
- F1 đếm so với đếm tay: 0,973 trên video kiểm định; trung bình 0,865 trên 5 video kiểm thử.
- Tracking (300 khung hình, 49 track): MOTA 0,611, IDF1 0,702; với xe cao từ 60 px: MOTA 0,781, IDF1 0,828.
- 37–40 FPS end-to-end trên laptop RTX 2050 (có ghi PostgreSQL), đáp ứng tốc độ video; CPU: 14,6 FPS.
