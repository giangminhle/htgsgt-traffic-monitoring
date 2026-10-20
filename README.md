# Hệ thống giám sát giao thông bằng thị giác máy tính

Đồ án chuyên ngành — Lê Minh Giang (MSSV 1250080043, lớp 12_CNPM1), Khoa CNTT, Trường ĐH Tài nguyên và Môi trường TP.HCM.
GVHD: ThS. Từ Thanh Trí.

Hệ thống **xử lý video** giao thông có sẵn: phát hiện phương tiện (YOLOv8n), theo dõi (ByteTrack), đếm xe qua vạch ảo,
lưu kết quả vào PostgreSQL và hiển thị trên dashboard Streamlit. 4 lớp: `car` (gồm van), `motorcycle`, `bus`, `truck`.

## Cấu trúc

```
HTGSGT/
  src/
    step3_counting.py     pipeline chính: phát hiện + theo dõi + đếm + ghi DB + đo FPS
    db_handler.py         ghi PostgreSQL (mật khẩu đọc từ file .env, không có trong repo)
    app.py                dashboard Streamlit
    bytetrack_vn.yaml     cấu hình ByteTrack đã chốt (cấu hình E)
    prepare_videos.py     chuẩn hóa video kiểm thử về 1080p
    manual_count.py       công cụ đếm tay (ground truth)
    eval_counting.py      so sánh số đếm hệ thống với đếm tay
    diag_detect.py        chẩn đoán phát hiện (giữ tỷ lệ / kéo giãn)
    make_train_frames.py  trích frame + nhãn nháp cho dữ liệu train bổ sung
  data/ground_truth/      file đếm tay (CSV)
SQL/                      schema PostgreSQL (createdb.sql, migrate_v2.sql)
```

## Cài đặt và chạy

```powershell
cd HTGSGT
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install ultralytics==8.4.182 sqlalchemy psycopg2-binary streamlit imageio-ffmpeg
# tạo file HTGSGT/.env với một dòng: DB_PASSWORD=<mật khẩu PostgreSQL>
# chạy SQL/createdb.sql rồi SQL/migrate_v2.sql trong pgAdmin
python src/step3_counting.py --video data/videos/vn/vn_day_light_gt.mp4 --model models/yolov8n_ft_ua_vn.pt --line 0.85
python -m streamlit run src/app.py
```

Trọng số model và dataset không nằm trong repo (lưu trên Google Drive).

## Cấu hình đếm đã chốt (E)

Kéo giãn frame về 640×640 (khớp cách tạo dữ liệu train), `conf=0.1`, ByteTrack `bytetrack_vn.yaml`
(`new_track_thresh=0.45`, `track_high_thresh=0.4`), vạch đếm và vùng đếm riêng cho từng video.

## Dữ liệu

- UA-DETRAC (bản trên Roboflow: rjacaac1/ua-detrac-dataset-10k, v2), chia lại theo sequence.
- Vietnamese vehicle (Roboflow: car-classification/vietnamese-vehicle, v3, CC BY 4.0).
