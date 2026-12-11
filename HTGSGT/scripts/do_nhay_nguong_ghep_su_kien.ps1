# Phân tích độ nhạy ngưỡng ghép sự kiện (góp ý số 5). Chạy trong thư mục HTGSGT, đã kích hoạt venv.
# Dòng tol=1.0 phải ra đúng F1 trong Bảng 3.10 (0,920 / 0,915 / 0,860 / 0,779 / 0,849) - dùng để kiểm tra.
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$runs = [ordered]@{ "self_day_test"=36; "self_dusk_test"=37; "vn_day_light_gt"=38; "vn_day_medium"=39; "vn_night_light"=40 }
foreach ($tol in 0.5, 1.0, 2.0) {
  Write-Host "########## tol = $tol giay ##########"
  foreach ($v in $runs.Keys) {
    $r = $runs[$v]
    $extra = @(); if ($v -eq "self_dusk_test") { $extra = @("--to", "90") }
    python -X utf8 src\eval_counting.py --gt "data\ground_truth\${v}_manual.csv" --run $r --tol $tol @extra --out "output\eval\${v}__run${r}_tol${tol}.csv"
  }
}
