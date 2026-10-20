from sqlalchemy import create_engine, text
from datetime import datetime

# Chỉnh lại thông tin kết nối cho đúng với máy bạn
DB_CONFIG = {
    'user': 'postgres',
    'password': '***DA_XOA***',   
    'host': 'localhost',
    'port': '5432',
    'database': 'traffic_monitoring'
}

DB_URL = f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"

engine = create_engine(DB_URL)

def insert_vehicle(track_id, vehicle_type, video_source="test_video.mp4"):
    """Ghi 1 xe vừa được đếm vào bảng vehicles"""
    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO vehicles (track_id, vehicle_type, detected_at, video_source)
                VALUES (:track_id, :vehicle_type, :detected_at, :video_source)
            """),
            {
                "track_id": track_id,
                "vehicle_type": vehicle_type,
                "detected_at": datetime.now(),
                "video_source": video_source
            }
        )
        conn.commit()

def update_traffic_stats(vehicle_type, count_increment=1):
    """Cập nhật bảng thống kê tổng hợp theo giờ hiện tại"""
    time_bucket = datetime.now().replace(minute=0, second=0, microsecond=0)  # làm tròn theo giờ

    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO traffic_stats (time_bucket, vehicle_type, total_count)
                VALUES (:time_bucket, :vehicle_type, :count)
                ON CONFLICT (time_bucket, vehicle_type)
                DO UPDATE SET total_count = traffic_stats.total_count + :count
            """),
            {"time_bucket": time_bucket, "vehicle_type": vehicle_type, "count": count_increment}
        )
        conn.commit()

def test_connection():
    """Kiểm tra kết nối DB có hoạt động không"""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("Kết nối PostgreSQL thành công!")
        return True
    except Exception as e:
        print(f"Lỗi kết nối: {e}")
        return False

if __name__ == "__main__":
    test_connection()