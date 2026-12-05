"""從 IoU 評估的兩份 CSV 更新 README.md 的結果表格。"""

import argparse
import csv
import os
from contextlib import contextmanager
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile


COUNTS = ("TP", "FP", "FN")
SUMMARY_COLUMNS = ("class_id", *COUNTS, "Precision", "Recall", "F1-score")
TABLE_PREFIXES = {"box": "iou", "cars": "cars-iou"}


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


@contextmanager
def lock_readme_directory(directory):
    """在 Unix 上序列化 README 更新，避免兩次手動更新覆蓋彼此的結果。"""
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def update_tables(readme, report_dir, dataset=None):
    suffix = "-pred-evaluation"
    if report_dir.name.endswith(suffix):
        report_dataset = report_dir.name.removesuffix(suffix)
        if dataset is not None and dataset != report_dataset:
            raise ValueError(f"報表目錄屬於 {report_dataset}，與指定的 {dataset} 不符")
        dataset = report_dataset
    if dataset is None:
        dataset = "box"
    if dataset not in TABLE_PREFIXES:
        raise ValueError(f"README 表格僅支援 box 與 cars，收到 {dataset!r}")

    images, totals = image_table(read_report(report_dir / "per_image.csv", ("image", *COUNTS)))
    summary = read_report(report_dir / "summary.csv", SUMMARY_COLUMNS)
    overall = [tuple(map(int, row[1:4])) for row in summary if row[0] == "overall"]
    if overall != [totals]:
        raise ValueError("summary.csv 的 overall 計數與 per_image.csv 的逐圖合計不符")
    summary_lines = [table_row(SUMMARY_COLUMNS), "|---|---:|---:|---:|---:|---:|---:|"]
    summary_lines.extend(table_row(row) for row in summary)

    prefix = TABLE_PREFIXES[dataset]
    with lock_readme_directory(readme.parent):
        original = readme.read_bytes().decode("utf-8")
        updated = original
        if dataset == "cars" and "<!-- BEGIN cars-iou-" not in original and "<!-- END cars-iou-" not in original:
            newline = "\r\n" if "\r\n" in original else "\n"
            section = [
                "### cars 評估結果", "", "#### 逐圖結果", "",
                "<!-- BEGIN cars-iou-per-image -->", "<!-- END cars-iou-per-image -->", "",
                "#### 整體與各類別結果", "",
                "<!-- BEGIN cars-iou-summary -->", "<!-- END cars-iou-summary -->", "",
            ]
            updated += (newline if original.endswith(newline) else newline * 2) + newline.join(section)
        updated = replace_table(updated, f"{prefix}-per-image", images)
        updated = replace_table(updated, f"{prefix}-summary", "\n".join(summary_lines))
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
    parser.add_argument("--dataset", choices=TABLE_PREFIXES, help="依報表目錄名稱選取 box 或 cars，自訂目錄預設 box")
    parser.add_argument("--report-dir", type=Path, required=True, help="含 per_image.csv 和 summary.csv 的資料夾")
    args = parser.parse_args()
    try:
        update_tables(Path(__file__).resolve().with_name("README.md"), args.report_dir, args.dataset)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"README 表格更新失敗：{exc}\n")
