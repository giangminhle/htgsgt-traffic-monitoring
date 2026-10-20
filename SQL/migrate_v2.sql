-- =====================================================================
-- migrate_v2.sql : nâng cấp schema cho dashboard và đo FPS
-- Chạy MỘT lần trong pgAdmin (Query Tool) trên database traffic_monitoring.
-- Chạy lại nhiều lần cũng không lỗi (idempotent), NHƯNG mỗi lần chạy sẽ xóa dữ liệu cũ.
-- =====================================================================

-- 1. Xóa dữ liệu cũ (bị gán nhãn sai do mapping lớp của model cũ)
TRUNCATE TABLE vehicles, traffic_stats RESTART IDENTITY;

-- 2. Bảng mới: mỗi lần chạy xử lý một video là một "run"
CREATE TABLE IF NOT EXISTS processing_runs (
    run_id            SERIAL PRIMARY KEY,
    video_source      VARCHAR(255) NOT NULL,
    model_name        VARCHAR(100) NOT NULL,
    video_start_time  TIMESTAMP    NOT NULL,   -- mốc thời gian gán cho frame đầu tiên của video
    video_fps         REAL,
    frame_width       INTEGER,
    frame_height      INTEGER,
    total_frames      INTEGER,
    line_y_ratio      REAL,
    conf              REAL,
    iou               REAL,
    device            VARCHAR(50),
    started_at        TIMESTAMP    NOT NULL DEFAULT NOW(),
    finished_at       TIMESTAMP,
    processing_fps    REAL,                    -- FPS end-to-end (đọc, detect, track, vẽ, ghi video, ghi DB)
    output_video      VARCHAR(255),
    note              TEXT
);

-- 3. Bổ sung cột cho vehicles
ALTER TABLE vehicles ADD COLUMN IF NOT EXISTS run_id    INTEGER REFERENCES processing_runs(run_id) ON DELETE CASCADE;
ALTER TABLE vehicles ADD COLUMN IF NOT EXISTS frame_idx INTEGER;
ALTER TABLE vehicles ADD COLUMN IF NOT EXISTS direction VARCHAR(10);   -- 'down' (đi xuống khung hình) / 'up'
-- detected_at từ nay = video_start_time + frame_idx / fps (thời gian theo video, không phải giờ máy chạy)

-- 4. traffic_stats tách theo run, khóa duy nhất (run_id, time_bucket, vehicle_type)
ALTER TABLE traffic_stats ADD COLUMN IF NOT EXISTS run_id INTEGER REFERENCES processing_runs(run_id) ON DELETE CASCADE;
ALTER TABLE traffic_stats DROP CONSTRAINT IF EXISTS traffic_stats_time_bucket_vehicle_type_key;
ALTER TABLE traffic_stats DROP CONSTRAINT IF EXISTS traffic_stats_run_bucket_type_key;
ALTER TABLE traffic_stats ADD CONSTRAINT traffic_stats_run_bucket_type_key UNIQUE (run_id, time_bucket, vehicle_type);

-- 5. Index cho truy vấn dashboard
CREATE INDEX IF NOT EXISTS idx_vehicles_run_time ON vehicles (run_id, detected_at);
CREATE INDEX IF NOT EXISTS idx_stats_run_time    ON traffic_stats (run_id, time_bucket);

-- 6. Kiểm tra (chạy riêng từng câu nếu muốn xem kết quả)
SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_name IN ('vehicles', 'traffic_stats', 'processing_runs')
ORDER BY table_name, ordinal_position;
