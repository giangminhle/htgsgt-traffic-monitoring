"""
app.py - Dashboard Streamlit cho hệ thống giám sát giao thông (xử lý video).

Chạy từ thư mục gốc HTGSGT (PowerShell, đã kích hoạt venv và đặt $env:DB_PASSWORD):
    streamlit run src/app.py

Đọc dữ liệu từ PostgreSQL: processing_runs, traffic_stats (gom theo phút), vehicles (từng xe).
"""
import os
import subprocess
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import text

st.set_page_config(page_title="Giám sát giao thông", page_icon="🚦", layout="wide")

try:
    import db_handler as db
except RuntimeError as e:          # chưa đặt DB_PASSWORD
    st.error(str(e))
    st.stop()

TYPES = ["car", "motorcycle", "bus", "truck"]
TYPE_VN = {"car": "Ô tô", "motorcycle": "Xe máy", "bus": "Xe buýt", "truck": "Xe tải"}
# Bảng màu đã kiểm tra phân biệt được với người mù màu; trùng màu box trong video kết quả
TYPE_COLOR = {"car": "#2a78d6", "motorcycle": "#eb6834", "bus": "#1baf7a", "truck": "#eda100"}


def stretch(fn, *args, **kw):
    """Gọi hàm Streamlit với width='stretch' (bản mới), lùi về use_container_width nếu bản cũ."""
    try:
        return fn(*args, width="stretch", **kw)
    except TypeError:
        return fn(*args, use_container_width=True, **kw)


# ---------------------------------------------------------------- dữ liệu
@st.cache_data(ttl=60)
def load_runs():
    q = """SELECT run_id, video_source, model_name, video_start_time, video_fps, frame_width,
                  frame_height, total_frames, line_y_ratio, conf, iou, device, started_at,
                  finished_at, processing_fps, output_video, note
           FROM processing_runs ORDER BY run_id DESC"""
    with db.engine.connect() as c:
        return pd.read_sql(text(q), c)


@st.cache_data(ttl=60)
def load_stats(run_ids):
    q = """SELECT run_id, time_bucket, vehicle_type, total_count
           FROM traffic_stats WHERE run_id = ANY(:ids) ORDER BY time_bucket"""
    with db.engine.connect() as c:
        return pd.read_sql(text(q), c, params={"ids": list(run_ids)})


@st.cache_data(ttl=60)
def load_vehicles(run_ids):
    q = """SELECT run_id, track_id, vehicle_type, detected_at, frame_idx, direction, video_source
           FROM vehicles WHERE run_id = ANY(:ids) ORDER BY detected_at"""
    with db.engine.connect() as c:
        return pd.read_sql(text(q), c, params={"ids": list(run_ids)})


def web_video(path):
    """OpenCV ghi mp4v, trình duyệt không phát được -> chuyển sang H.264 một lần (cần imageio-ffmpeg).
    Thu nhỏ về 1280 px và nén mạnh hơn để tệp còn vài chục MB: Streamlit phải nạp cả tệp video vào bộ nhớ
    trước khi gửi cho trình duyệt, tệp hàng trăm MB sẽ không phát được hoặc rất lâu mới phát."""
    if not path or not os.path.exists(path):
        return None, f"Không tìm thấy file video: {path}"
    web = os.path.splitext(path)[0] + "_web720.mp4"
    if os.path.exists(web) and os.path.getmtime(web) >= os.path.getmtime(path):
        return web, None
    try:
        import imageio_ffmpeg
    except ImportError:
        return None, "Cần cài thêm: pip install imageio-ffmpeg (để chuyển video sang H.264 cho trình duyệt)"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path,
           "-vf", "scale='min(1280,iw)':-2", "-an",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "28",
           "-movflags", "+faststart", web]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, "Chuyển video thất bại: " + r.stderr[-300:]
    return web, None


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🚦 Bộ lọc")
if st.sidebar.button("Làm mới dữ liệu"):
    st.cache_data.clear()

try:
    runs = load_runs()
except Exception as e:
    msg = str(e).splitlines()[0]
    if "password authentication failed" in msg:
        st.error("Sai mật khẩu PostgreSQL. Sửa DB_PASSWORD trong file HTGSGT/.env, "
                 "xóa biến cũ trong terminal (Remove-Item Env:DB_PASSWORD) rồi chạy lại streamlit.")
    else:
        st.error(f"Không kết nối được PostgreSQL: {msg}")
    st.stop()
if runs.empty:
    st.info("Chưa có dữ liệu. Chạy `python src/step3_counting.py --video ... --model ...` trước.")
    st.stop()

def run_label(rid):
    r = runs.set_index("run_id").loc[rid]
    return f"#{rid} · {r.video_source} · {r.model_name}"

sel_runs = st.sidebar.multiselect("Lần xử lý (run)", runs["run_id"].tolist(),
                                  default=[runs["run_id"].iloc[0]], format_func=run_label)
if not sel_runs:
    st.warning("Chọn ít nhất một run.")
    st.stop()

sel_types = st.sidebar.multiselect("Loại xe", TYPES, default=TYPES, format_func=lambda t: TYPE_VN[t])
bucket_min = st.sidebar.selectbox("Gom theo", [1, 5, 15, 60], format_func=lambda m: f"{m} phút")

stats = load_stats(tuple(sel_runs))
veh = load_vehicles(tuple(sel_runs))
sel = runs[runs["run_id"].isin(sel_runs)].copy()

# khoảng thời gian theo video
t_min = sel["video_start_time"].min()
t_max = max(
    r.video_start_time + timedelta(seconds=(r.total_frames if pd.notna(r.total_frames) else 0)
                                   / (r.video_fps if pd.notna(r.video_fps) and r.video_fps else 30))
    for r in sel.itertuples()
)
t_min, t_max = t_min.to_pydatetime(), pd.Timestamp(t_max).to_pydatetime()
if t_max <= t_min:
    t_max = t_min + timedelta(minutes=1)
t_from, t_to = st.sidebar.slider("Khoảng thời gian (theo video)", min_value=t_min, max_value=t_max,
                                 value=(t_min, t_max), step=timedelta(seconds=10), format="HH:mm:ss")

stats = stats[stats["vehicle_type"].isin(sel_types)
              & (stats["time_bucket"] >= pd.Timestamp(t_from).floor("min"))
              & (stats["time_bucket"] <= pd.Timestamp(t_to))]
veh = veh[veh["vehicle_type"].isin(sel_types)
          & (veh["detected_at"] >= t_from) & (veh["detected_at"] <= t_to)]

# ---------------------------------------------------------------- tiêu đề + chỉ số
st.title("Hệ thống giám sát giao thông")
st.caption("Phát hiện YOLOv8 · theo dõi ByteTrack · đếm qua vạch ảo · dữ liệu từ PostgreSQL. "
           "Hệ thống xử lý video có sẵn.")

cols = st.columns(5)
cols[0].metric("Tổng số xe", f"{len(veh):,}")
for i, t in enumerate(TYPES, start=1):
    cols[i].metric(TYPE_VN[t], f"{(veh['vehicle_type'] == t).sum():,}" if t in sel_types else "—")

# ---------------------------------------------------------------- biểu đồ lưu lượng
st.subheader(f"Lưu lượng theo thời gian (gom {bucket_min} phút)")
if stats.empty:
    st.info("Không có xe nào trong khoảng đã chọn.")
else:
    s = stats.copy()
    s["bucket"] = s["time_bucket"].dt.floor(f"{bucket_min}min")
    agg = (s.groupby(["bucket", "vehicle_type"], as_index=False)["total_count"].sum()
             .rename(columns={"total_count": "count"}))
    agg["Loại xe"] = agg["vehicle_type"].map(TYPE_VN)
    # trục x dạng nhãn rời (ordinal) để cột có bề rộng thật kể cả khi chỉ có vài mốc thời gian
    fmt = "%H:%M" if agg["bucket"].dt.date.nunique() == 1 else "%d/%m %H:%M"
    agg["Mốc"] = agg["bucket"].dt.strftime(fmt)
    order_x = list(dict.fromkeys(agg.sort_values("bucket")["Mốc"]))
    domain = [TYPE_VN[t] for t in TYPES if t in sel_types]
    rng = [TYPE_COLOR[t] for t in TYPES if t in sel_types]
    chart = (
        alt.Chart(agg)
        .mark_bar(stroke="white", strokeWidth=2, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Mốc:O", sort=order_x, title="Thời gian (theo video)",
                    axis=alt.Axis(labelAngle=0, grid=False),
                    scale=alt.Scale(paddingInner=0.25)),
            y=alt.Y("sum(count):Q", title="Số xe", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Loại xe:N", scale=alt.Scale(domain=domain, range=rng),
                            legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("Loại xe:N"),
            tooltip=[alt.Tooltip("Mốc:O"),
                     alt.Tooltip("Loại xe:N"), alt.Tooltip("count:Q", title="Số xe")],
        )
        .properties(height=320)
    )
    stretch(st.altair_chart, chart)

    with st.expander("Bảng số liệu của biểu đồ"):
        pv = (agg.pivot_table(index="bucket", columns="Loại xe", values="count", aggfunc="sum", fill_value=0)
                 .reindex(columns=domain, fill_value=0))
        pv["Tổng"] = pv.sum(axis=1)
        pv.index = pv.index.strftime("%Y-%m-%d %H:%M")
        stretch(st.dataframe, pv)
        st.download_button("Tải CSV", pv.to_csv().encode("utf-8-sig"), "luu_luong.csv", "text/csv")

# ---------------------------------------------------------------- cơ cấu + hướng đi
c1, c2 = st.columns(2)
with c1:
    st.subheader("Cơ cấu loại xe")
    share = veh["vehicle_type"].value_counts().reindex([t for t in TYPES if t in sel_types], fill_value=0)
    df_share = pd.DataFrame({"Loại xe": [TYPE_VN[t] for t in share.index], "Số xe": share.values})
    df_share["Tỷ lệ"] = (df_share["Số xe"] / max(1, df_share["Số xe"].sum()) * 100).round(1).astype(str) + "%"
    bar = (
        alt.Chart(df_share)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18)
        .encode(
            y=alt.Y("Loại xe:N", sort=None, title=None),
            x=alt.X("Số xe:Q", title="Số xe", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Loại xe:N", scale=alt.Scale(domain=list(df_share["Loại xe"]),
                                                        range=[TYPE_COLOR[t] for t in share.index]),
                            legend=None),
            tooltip=["Loại xe", "Số xe", "Tỷ lệ"],
        )
    )
    labels = bar.mark_text(align="left", dx=4, color="#555").encode(text="Tỷ lệ:N", color=alt.value("#555"))
    stretch(st.altair_chart, (bar + labels).properties(height=170))
with c2:
    st.subheader("Theo hướng di chuyển")
    if veh.empty:
        st.info("Không có dữ liệu.")
    else:
        d = (veh.assign(**{"Loại xe": veh["vehicle_type"].map(TYPE_VN),
                           "Hướng": veh["direction"].map({"down": "Đi xuống khung hình", "up": "Đi lên khung hình"})})
                .pivot_table(index="Loại xe", columns="Hướng", values="track_id", aggfunc="count", fill_value=0))
        d["Tổng"] = d.sum(axis=1)
        stretch(st.dataframe, d)

# ---------------------------------------------------------------- thông tin xử lý (FPS)
st.subheader("Thông tin xử lý video")
info = sel[["run_id", "video_source", "model_name", "device", "frame_width", "frame_height",
            "total_frames", "video_fps", "processing_fps", "note"]].copy()
info["Tỷ lệ"] = (info["processing_fps"] / info["video_fps"]).round(2)
info["Đánh giá"] = info.apply(
    lambda r: "—" if pd.isna(r.processing_fps)
    else ("Đáp ứng tốc độ video" if r.processing_fps >= r.video_fps else "Chưa đáp ứng tốc độ video"),
    axis=1)
info = info.rename(columns={"run_id": "Run", "video_source": "Video", "model_name": "Model",
                            "device": "Thiết bị", "frame_width": "Rộng", "frame_height": "Cao",
                            "total_frames": "Số frame", "video_fps": "FPS video",
                            "processing_fps": "FPS xử lý", "note": "Ghi chú"})
info["FPS xử lý"] = info["FPS xử lý"].round(2)
info = info[["Run", "Video", "Model", "Thiết bị", "FPS video", "FPS xử lý", "Tỷ lệ", "Đánh giá",
             "Rộng", "Cao", "Số frame", "Ghi chú"]]
stretch(st.dataframe, info, hide_index=True)
st.caption("FPS xử lý đo end-to-end: đọc frame, phát hiện, theo dõi, đếm, vẽ, ghi video và ghi CSDL. "
           "Chỉ ghi “Đáp ứng tốc độ video” khi FPS xử lý ≥ FPS video gốc.")

# ---------------------------------------------------------------- video kết quả
st.subheader("Video kết quả")
vid_run = st.selectbox("Xem video của run", sel_runs, format_func=run_label)
path = runs.set_index("run_id").loc[vid_run, "output_video"]
with st.spinner("Đang chuẩn bị video cho trình duyệt (chỉ lần đầu)..."):
    web, err = web_video(path)
if err:
    st.warning(err)
else:
    st.video(web)

# ---------------------------------------------------------------- chi tiết từng xe
with st.expander(f"Danh sách từng xe đã đếm ({len(veh)})"):
    show = veh.assign(**{"Loại xe": veh["vehicle_type"].map(TYPE_VN)})[
        ["run_id", "detected_at", "frame_idx", "track_id", "Loại xe", "direction", "video_source"]]
    show.columns = ["Run", "Thời điểm (video)", "Frame", "Track ID", "Loại xe", "Hướng", "Video"]
    stretch(st.dataframe, show, hide_index=True)
    st.download_button("Tải CSV", show.to_csv(index=False).encode("utf-8-sig"), "danh_sach_xe.csv", "text/csv")

# ---------------------------------------------------------------- quản trị
with st.sidebar.expander("Quản trị: xóa run"):
    rid = st.selectbox("Run cần xóa", runs["run_id"].tolist(), format_func=run_label, key="del")
    sure = st.checkbox("Tôi chắc chắn muốn xóa run này")
    if st.button("Xóa run", disabled=not sure):
        db.delete_run(int(rid))
        st.cache_data.clear()
        st.success(f"Đã xóa run #{rid}. Bấm 'Làm mới dữ liệu'.")
