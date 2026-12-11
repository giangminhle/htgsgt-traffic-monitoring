# Đếm đối chứng M3' (1/5 UA-DETRAC + Vietnamese vehicle, KHÔNG có dữ liệu tự gán nhãn) - góp ý số 2.
# Cùng cấu hình với M3 (run 28-32). Chạy trong thư mục HTGSGT, đã kích hoạt venv, PostgreSQL đang chạy.
# Cần có models\yolov8n_M3p.pt (tải best.pt từ Drive: ablation/yolov8n_M3p/weights/best.pt rồi đổi tên).
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$model = "models\yolov8n_M3p.pt"
if (-not (Test-Path $model)) { Write-Host "Chua co $model - tai best.pt tu Drive ve va doi ten truoc."; exit 1 }
$jobs = @(
  @{ v="self_day_test";   path="data\videos\test_self\self_day_test.MOV";  line="0.8";  zone=$null;       m3=28 },
  @{ v="self_dusk_test";  path="data\videos\test_self\self_dusk_test.MOV"; line="0.8";  zone=$null;       m3=29 },
  @{ v="vn_day_light_gt"; path="data\videos\vn\vn_day_light_gt.mp4";      line="0.85"; zone=$null;       m3=30 },
  @{ v="vn_day_medium";   path="data\videos\vn\vn_day_medium.mp4";        line="0.85"; zone="0.25,0.78"; m3=31 },
  @{ v="vn_night_light";  path="data\videos\vn\vn_night_light.mp4";       line="0.8";  zone="0.1,0.95";  m3=32 }
)
New-Item -ItemType Directory -Force output\eval | Out-Null
foreach ($j in $jobs) {
  Write-Host "########## DEM: $($j.v) ##########"
  $a = @("--video", $j.path, "--model", $model, "--line", $j.line, "--conf", "0.1", "--iou", "0.5",
         "--tracker", "src\bytetrack_vn.yaml", "--note", "M3p doi chung (khong du lieu tu gan)",
         "--out", "output\M3p_$($j.v).mp4")
  if ($j.zone) { $a += @("--zone", $j.zone) }
  python -X utf8 src\step3_counting.py @a
}
foreach ($j in $jobs) {
  $extra = @(); if ($j.v -eq "self_dusk_test") { $extra = @("--to", "90") }
  $gt = "data\ground_truth\$($j.v)_manual.csv"
  Write-Host "########## CHAM M3p: $($j.v) ##########"
  python -X utf8 src\eval_counting.py --gt $gt --run 0 @extra --out "output\eval\$($j.v)__M3p.csv"
  Write-Host "########## CHAM M3 (run $($j.m3), doi chieu): $($j.v) ##########"
  python -X utf8 src\eval_counting.py --gt $gt --run $j.m3 @extra --out "output\eval\$($j.v)__M3_run$($j.m3)_check.csv"
}
