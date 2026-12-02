"""批次將 YOLO Segmentation 多邊形標註轉成 YOLO Detection 水平外接框。"""

import argparse
from fnmatch import fnmatchcase
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from ultralytics.utils.ops import segments2boxes


def convert_label(source: Path, precision: int) -> list[str]:
    """依原始行序回傳五欄標註。空白標註檔回傳空清單。"""
    objects = []
    polygons = []
    with source.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.split()
            if not fields:
                continue
            class_id, *coordinates = fields
            if not (class_id.isascii() and class_id.isdigit()):
                raise ValueError(f"第 {line_number} 行的 class_id 必須是非負整數")
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise ValueError(f"第 {line_number} 行需要至少三組完整的 x y 頂點")
            try:
                polygon = np.array(coordinates, dtype=np.float64).reshape(-1, 2)
            except ValueError as exc:
                raise ValueError(f"第 {line_number} 行含有無法解析的座標") from exc
            if not ((polygon >= 0) & (polygon <= 1)).all():
                raise ValueError(f"第 {line_number} 行的座標必須是 0 到 1 之間的有限數值")
            objects.append((line_number, class_id))
            polygons.append(polygon)

    rows = []
    if polygons:
        for (line_number, class_id), box in zip(objects, segments2boxes(polygons), strict=True):
            cx, cy, width, height = (f"{value:.{precision}f}" for value in box)
            if float(width) == 0 or float(height) == 0:
                raise ValueError(f"第 {line_number} 行的框寬或高在輸出精度下為零")
            rows.append(f"{class_id} {cx} {cy} {width} {height}\n")
    return rows


def save_label(destination: Path, rows: list[str]) -> None:
    """寫完暫存檔後才替換目的檔，以便中斷後重跑。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.writelines(rows)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("poly"), help="輸入標註資料夾（預設 poly）")
    parser.add_argument("--output", type=Path, default=Path("boxes"),
                        help="輸出資料夾（預設 boxes）。重跑會更新其中的同名標註")
    parser.add_argument("--recursive", action="store_true", help="掃描子資料夾並保留相對路徑")
    parser.add_argument("--pattern", default="*.txt", help="標註檔名篩選，例如 'PXL_*.txt'")
    parser.add_argument("--limit", type=int, help="只轉換依相對路徑排序的前 N 個標註檔")
    parser.add_argument("--precision", type=int, default=6, help="輸出座標的小數位數（1–15，預設 6）")
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        parser.error(f"找不到輸入資料夾 {source}")
    if source.is_relative_to(output):
        parser.error("請將輸出設為獨立資料夾或輸入資料夾下的子資料夾")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必須是正整數")
    if not 1 <= args.precision <= 15:
        parser.error("--precision 必須介於 1 和 15")

    candidates = source.rglob("*.txt") if args.recursive else source.glob("*.txt")
    labels = sorted(
        path for path in candidates
        if not path.is_relative_to(output) and not path.name.startswith(".")
        and fnmatchcase(path.name, args.pattern) and path.is_file()
    )[:args.limit]
    if not labels:
        parser.error(f"{source} 中找不到符合 {args.pattern!r} 的 .txt 標註檔")

    failed = 0
    object_count = 0
    for label in labels:
        destination = output / label.relative_to(source)
        try:
            if not destination.parent.resolve().is_relative_to(output):
                raise ValueError(f"輸出子目錄指向指定資料夾之外：{destination.parent}")
            rows = convert_label(label, args.precision)
            save_label(destination, rows)
        except (ValueError, OSError) as exc:
            print(f"{label}: {exc}", file=sys.stderr)
            failed += 1
            continue
        object_count += len(rows)
    print(f"已轉換 {len(labels) - failed} 個標註檔，共 {object_count} 個框；失敗 {failed} 個。輸出於 {output}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
