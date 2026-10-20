"""
db_handler.py (v2) - ghi dữ liệu đếm xe vào PostgreSQL.

Mật khẩu KHÔNG ghi trong code. Đặt biến môi trường trước khi chạy (PowerShell):
    $env:DB_PASSWORD = "mat_khau_cua_ban"
Các biến tùy chọn: DB_USER (mặc định postgres), DB_HOST (localhost), DB_PORT (5432),
DB_NAME (traffic_monitoring).
"""
import os
from datetime import datetime, timedelta
from urllib.parse import quote_plus

from sqlalchemy import create_engine, text


def _load_dotenv():
    """Đọc file HTGSGT/.env (dạng KEY=VALUE) nếu có. Biến đã đặt sẵn trong terminal được ưu tiên."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

DB_CONFIG = {
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "database": os.getenv("DB_NAME", "traffic_monitoring"),
}

if not DB_CONFIG["password"]:
    raise RuntimeError(
        "Chưa có mật khẩu PostgreSQL. Tạo file HTGSGT/.env với một dòng: DB_PASSWORD=mat_khau_cua_ban"
    )

DB_URL = (
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{quote_plus(DB_CONFIG['password'])}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)
engine = create_engine(DB_URL, pool_pre_ping=True)

BUCKET_SECONDS = 60  # traffic_stats gom theo phút; dashboard có thể gộp tiếp thành 5/15/60 phút


def _bucket(ts: datetime, seconds: int = BUCKET_SECONDS) -> datetime:
    epoch = datetime(1970, 1, 1)
    s = int((ts - epoch).total_seconds()) // seconds * seconds
    return epoch + timedelta(seconds=s)


def start_run(video_source, model_name, video_start_time, video_fps, frame_width,
              frame_height, total_frames, line_y_ratio, conf, iou, device,
              output_video=None, note=None) -> int:
    """Tạo một bản ghi processing_runs, trả về run_id."""
    with engine.begin() as conn:
        return conn.execute(
            text("""
                INSERT INTO processing_runs
                    (video_source, model_name, video_start_time, video_fps, frame_width,
                     frame_height, total_frames, line_y_ratio, conf, iou, device,
                     output_video, note)
                VALUES (:video_source, :model_name, :video_start_time, :video_fps, :frame_width,
                        :frame_height, :total_frames, :line_y_ratio, :conf, :iou, :device,
                        :output_video, :note)
                RETURNING run_id
            """),
            dict(video_source=video_source, model_name=model_name,
                 video_start_time=video_start_time, video_fps=video_fps,
                 frame_width=frame_width, frame_height=frame_height,
                 total_frames=total_frames, line_y_ratio=line_y_ratio, conf=conf, iou=iou,
                 device=device, output_video=output_video, note=note),
        ).scalar_one()


def record_vehicle(run_id, track_id, vehicle_type, detected_at, frame_idx, direction,
                   video_source):
    """Ghi 1 xe vừa qua vạch vào vehicles và cộng dồn traffic_stats (cùng một transaction)."""
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO vehicles (run_id, track_id, vehicle_type, detected_at,
                                      frame_idx, direction, video_source)
                VALUES (:run_id, :track_id, :vehicle_type, :detected_at,
                        :frame_idx, :direction, :video_source)
            """),
            dict(run_id=run_id, track_id=track_id, vehicle_type=vehicle_type,
                 detected_at=detected_at, frame_idx=frame_idx, direction=direction,
                 video_source=video_source),
        )
        conn.execute(
            text("""
                INSERT INTO traffic_stats (run_id, time_bucket, vehicle_type, total_count)
                VALUES (:run_id, :time_bucket, :vehicle_type, 1)
                ON CONFLICT (run_id, time_bucket, vehicle_type)
                DO UPDATE SET total_count = traffic_stats.total_count + 1
            """),
            dict(run_id=run_id, time_bucket=_bucket(detected_at), vehicle_type=vehicle_type),
        )


def finish_run(run_id, total_frames, processing_fps):
    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE processing_runs
                SET finished_at = NOW(), total_frames = :total_frames,
                    processing_fps = :processing_fps
                WHERE run_id = :run_id
            """),
            dict(run_id=run_id, total_frames=total_frames, processing_fps=processing_fps),
        )


def delete_run(run_id):
    """Xóa một run (vehicles và traffic_stats của run đó bị xóa theo nhờ ON DELETE CASCADE)."""
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM processing_runs WHERE run_id = :r"), dict(r=run_id))


def test_connection():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            n = conn.execute(text("SELECT COUNT(*) FROM processing_runs")).scalar_one()
        print(f"Kết nối PostgreSQL thành công! Số run hiện có: {n}")
        return True
    except Exception as e:
        print(f"Lỗi kết nối hoặc chưa chạy migrate_v2.sql: {e}")
        return False


if __name__ == "__main__":
    test_connection()
