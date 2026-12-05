#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
pred_dir="repro-seed-42/box-pred"
report_dir="repro-seed-42/box-pred-evaluation"

python3 generate_box_pred.py --gt-dir box --pred-dir "$pred_dir" --seed 42

python3 filter-out-fpfn-iou.py \
  --gt-dir box \
  --pred-dir "$pred_dir" \
  --iou-threshold 0.5 \
  --output "$report_dir/per_image.csv" \
  --summary-output "$report_dir/summary.csv"

diff -ru -x .DS_Store box-pred "$pred_dir"
diff -u box-pred-evaluation/per_image.csv "$report_dir/per_image.csv"
diff -u box-pred-evaluation/summary.csv "$report_dir/summary.csv"

python3 update_readme_tables.py --report-dir "$report_dir"

printf '種子 42 重現成功，README 表格已與本次評估結果同步。報表位於 %s/\n' "$report_dir"
