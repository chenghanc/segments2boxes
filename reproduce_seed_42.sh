#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '用法：%s [GT 資料夾名稱或路徑]（預設 box）\n' "${0##*/}"
  printf '使用種子 42 與 IoU ≥ 0.5，同層產生 <名稱>-pred/ 與 <名稱>-pred-evaluation/。\n'
}

if (( $# > 1 )); then
  usage >&2
  exit 2
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
dataset=${1-"$script_dir/box"}
case "$dataset" in
  -h|--help) usage; exit 0 ;;
  -*|'') usage >&2; exit 2 ;;
esac

if [[ ! -d "$dataset" && "$dataset" != */* && -d "$script_dir/$dataset" ]]; then
  dataset="$script_dir/$dataset"
fi
if [[ ! -d "$dataset" ]]; then
  printf '找不到 GT 資料夾：%s\n' "$dataset" >&2
  exit 1
fi
gt_dir=$(CDPATH= cd -- "$dataset" && pwd -P)
name=$(basename -- "$gt_dir")
baseline_pred="${gt_dir}-pred"
baseline_report="${gt_dir}-pred-evaluation"
run_dir="$(dirname -- "$gt_dir")/repro-seed-42"
if [[ "$run_dir" == "$gt_dir" ]]; then
  run_dir="${gt_dir}-rerun"
fi
pred_dir="$run_dir/$name-pred"
report_dir="$run_dir/$name-pred-evaluation"

predict() {
  python3 "$script_dir/generate_box_pred.py" --gt-dir "$gt_dir" --pred-dir "$1" --seed 42
}

evaluate() {
  python3 "$script_dir/filter-out-fpfn-iou.py" \
    --gt-dir "$gt_dir" --pred-dir "$1" --iou-threshold 0.5 \
    --output "$2/per_image.csv" --summary-output "$2/summary.csv"
}

predict "$pred_dir"
evaluate "$pred_dir" "$report_dir"

# 先核對所有現存的基準，再建立缺少的輸出。
if [[ -e "$baseline_pred" ]]; then
  diff -ru -x .DS_Store "$baseline_pred" "$pred_dir"
fi
for csv in per_image.csv summary.csv; do
  if [[ -e "$baseline_report/$csv" ]]; then
    diff -u "$baseline_report/$csv" "$report_dir/$csv"
  fi
done

if [[ ! -d "$baseline_pred" ]]; then
  predict "$baseline_pred"
  diff -ru -x .DS_Store "$baseline_pred" "$pred_dir"
fi
if [[ ! -f "$baseline_report/per_image.csv" || ! -f "$baseline_report/summary.csv" ]]; then
  evaluate "$baseline_pred" "$baseline_report"
  diff -u "$baseline_report/per_image.csv" "$report_dir/per_image.csv"
  diff -u "$baseline_report/summary.csv" "$report_dir/summary.csv"
fi

printf '%s 種子 42 重現成功。預測檔位於 %s/，評估報表位於 %s/\n' "$name" "$baseline_pred" "$baseline_report"
