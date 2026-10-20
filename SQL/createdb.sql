-- Bảng lưu từng lượt xe được đếm (chi tiết)
CREATE TABLE vehicles (
    id SERIAL PRIMARY KEY,
    track_id INTEGER NOT NULL,
    vehicle_type VARCHAR(20) NOT NULL,
    detected_at TIMESTAMP NOT NULL DEFAULT NOW(),
    video_source VARCHAR(255)
);

-- Bảng thống kê tổng hợp theo khung giờ (dùng cho dashboard/biểu đồ)
CREATE TABLE traffic_stats (
    id SERIAL PRIMARY KEY,
    time_bucket TIMESTAMP NOT NULL,
    vehicle_type VARCHAR(20) NOT NULL,
    total_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(time_bucket, vehicle_type)
);
