"""從 IoU 評估的兩份 CSV 更新 README.md 的結果表格。"""

import argparse
import csv
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile


COUNTS = ("TP", "FP", "FN")
SUMMARY_COLUMNS = ("class_id", *COUNTS, "Precision", "Recall", "F1-score")


def read_report(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} 缺少必要欄位，預期有 {', '.join(columns)}")
        rows = []
        for record in reader:
            if any(record[column] in (None, "") for column in columns):
                raise ValueError(f"{path} 第 {reader.line_num} 行有空白欄位")
            rows.append([record[column] for column in columns])
        return rows


def table_row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def image_table(report):
    lines = [table_row(("影格", "標註框", "預測框", *COUNTS)), "|---|---:|---:|---:|---:|---:|"]
    total_tp = total_fp = total_fn = 0
    for image, *counts in report:
        tp, fp, fn = map(int, counts)
        name = image.replace("\\", "\\\\").replace("|", "\\|")
        name = "<br>".join(name.splitlines())
        lines.append(table_row((name, tp + fn, tp + fp, tp, fp, fn)))
        total_tp += tp
        total_fp += fp
        total_fn += fn
    totals = (total_tp + total_fn, total_tp + total_fp, total_tp, total_fp, total_fn)
    lines.append(table_row(["**合計**", *(f"**{value}**" for value in totals)]))
    return "\n".join(lines), (total_tp, total_fp, total_fn)


def replace_table(text, name, table):
    start, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(end) < text.index(start):
        raise ValueError(f"README.md 的 {name} 表格標記缺漏、重複或順序錯誤")
    prefix, content = text.split(start)
    old_table, suffix = content.split(end)
    newline = "\r\n" if old_table.startswith("\r\n") else "\n"
    return prefix + start + newline * 2 + table.replace("\n", newline) + newline * 2 + end + suffix


def update_tables(readme, report_dir):
    images, totals = image_table(read_report(report_dir / "per_image.csv", ("image", *COUNTS)))
    summary = read_report(report_dir / "summary.csv", SUMMARY_COLUMNS)
    overall = [tuple(map(int, row[1:4])) for row in summary if row[0] == "overall"]
    if overall != [totals]:
        raise ValueError("summary.csv 的 overall 計數與 per_image.csv 的逐圖合計不符")
    summary_lines = [table_row(SUMMARY_COLUMNS), "|---|---:|---:|---:|---:|---:|---:|"]
    summary_lines.extend(table_row(row) for row in summary)

    original = readme.read_bytes().decode("utf-8")
    updated = replace_table(original, "iou-per-image", images)
    updated = replace_table(updated, "iou-summary", "\n".join(summary_lines))
    if updated == original:
        return

    temporary = NamedTemporaryFile(dir=readme.parent, delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(updated.encode("utf-8"))
        path.chmod(S_IMODE(readme.stat().st_mode))
        path.replace(readme)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True, help="含 per_image.csv 和 summary.csv 的資料夾")
    args = parser.parse_args()
    try:
        update_tables(Path(__file__).resolve().with_name("README.md"), args.report_dir)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"README 表格更新失敗：{exc}\n")
