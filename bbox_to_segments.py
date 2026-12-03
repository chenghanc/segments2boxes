"""使用 Ultralytics SAM 將 YOLO 框標註轉為多邊形，保留原始檔名、類別及行序。"""

import argparse
from collections import defaultdict
from fnmatch import fnmatchcase
from math import isfinite
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from ultralytics.data.converter import yolo_bbox2segment
from ultralytics.data.utils import IMG_FORMATS

from convert_labels import save_label


def read_boxes(label: Path) -> list[tuple[str, str]]:
    """讀取原始類別與正規化的 cx cy width height。"""
    boxes = []
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or not (fields[0].isascii() and fields[0].isdigit()):
            raise ValueError(f"{label} 第 {number} 行需為 class_id cx cy width height")
        try:
            cx, cy, width, height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"{label} 第 {number} 行含非數值座標") from exc
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label} 第 {number} 行需要正規化座標，且寬、高必須大於 0")
        boxes.append((fields[0], " ".join(fields[1:])))
    return boxes


def collect_pairs(images: Path, labels: Path, output: Path, pattern: str, limit: int | None):
    label_files = sorted(
        p for p in labels.rglob("*.txt")
        if p.is_file() and not p.name.startswith(".")
        and fnmatchcase(p.name, pattern)
    )[:limit]
    if not label_files:
        raise ValueError(f"{labels} 找不到符合 {pattern!r} 的 .txt 標註檔")

    pairs = []
    by_folder = {}
    for label in label_files:
        relative = label.relative_to(labels)
        folder = images / relative.parent
        if folder not in by_folder:
            by_stem = defaultdict(list)
            if folder.is_dir():
                for image in folder.iterdir():
                    if image.suffix[1:].lower() in IMG_FORMATS and image.is_file():
                        by_stem[image.stem].append(image)
            by_folder[folder] = by_stem
        matches = by_folder[folder][label.stem]
        if len(matches) != 1:
            raise ValueError(f"{label} 在 {folder} 需要一張同名原圖，找到 {len(matches)} 張")
        dest = output / relative
        if not dest.parent.resolve().is_relative_to(output):
            raise ValueError(f"輸出子資料夾指向指定位置之外：{dest.parent}")
        pairs.append((label, matches[0], dest))
    return pairs


def restore_classes(result: Path, classes: list[str]) -> list[str]:
    if not result.is_file():
        raise ValueError("官方轉換器未產生結果")
    lines = result.read_text(encoding="utf-8").splitlines()
    if len(lines) != len(classes):
        raise ValueError(f"{len(classes)} 個框只取得 {len(lines)} 列多邊形，無法逐框配對")
    rows = []
    for index, (line, class_id) in enumerate(zip(lines, classes, strict=True)):
        fields = line.split()
        if len(fields) < 7 or len(fields) % 2 != 1 or fields[0] != str(index):
            raise ValueError(f"第 {index + 1} 個框的輸出順序或多邊形格式異常")
        coords = list(map(float, fields[1:]))
        if not all(isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError(f"第 {index + 1} 個框的多邊形座標超出範圍")
        rows.append(" ".join([class_id, *fields[1:]]) + "\n")
    return rows


def convert(pairs, sam_model: str, device: str | None, boxes_per_pass: int) -> int:
    saved = objects = failures = 0
    with TemporaryDirectory(prefix="bbox2segment-") as tmp:
        stage = Path(tmp)
        images, labels, results = stage / "images", stage / "labels", stage / "results"
        images.mkdir()
        labels.mkdir()
        jobs = []
        for index, (label, image, dest) in enumerate(pairs):
            boxes = read_boxes(label)
            chunks = []
            for start in range(0, len(boxes), boxes_per_pass):
                chunk = boxes[start:start + boxes_per_pass]
                # 官方轉換器會攤平檔名、可能修復 JPEG；使用獨立的影像副本與輸出目錄。
                name = f"{index:08d}_{start}"
                staged_image = images / (name + image.suffix.lower())
                if start == 0:
                    copyfile(image, staged_image)
                    first_image = staged_image
                else:
                    staged_image.hardlink_to(first_image)
                # 暫用列序當 ID，以核對配對；官方資料載入器接受的 ID 為 0–999。
                prompts = [f"{row} {coords}\n" for row, (_, coords) in enumerate(chunk)]
                filename = name + ".txt"
                (labels / filename).write_text("".join(prompts), encoding="utf-8")
                chunks.append((results / filename, [class_id for class_id, _ in chunk]))
            jobs.append((label, dest, chunks))

        if any(chunks for _, _, chunks in jobs):
            yolo_bbox2segment(im_dir=images, save_dir=results, sam_model=sam_model, device=device)

        for label, dest, chunks in jobs:
            try:
                rows = []
                for result, classes in chunks:
                    rows.extend(restore_classes(result, classes))
                save_label(dest, rows)
            except (OSError, ValueError) as exc:
                print(f"{label}：{exc}，未更新 {dest}", file=sys.stderr)
                failures += 1
                continue
            saved += 1
            objects += len(rows)
    print(f"已寫入 {saved} 個標註檔，共 {objects} 個多邊形。失敗 {failures} 個。")
    return int(failures > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "依 .txt 的相對路徑及檔名配對原圖，遞迴掃描子資料夾。"
        "第一次使用模型時，Ultralytics 會下載對應權重。重跑會更新輸出目錄的同名檔。"
    ))
    parser.add_argument("--data", type=Path, default=Path("data"), help="含 images/ 和 labels/ 的資料集根目錄")
    parser.add_argument("--images", type=Path, help="自訂圖片目錄（預設 DATA/images）")
    parser.add_argument("--labels", type=Path, help="自訂五欄框標註目錄（預設 DATA/labels）")
    parser.add_argument("--output", type=Path, help="輸出目錄（預設在標註目錄旁建立 labels-segment/）")
    parser.add_argument("--pattern", default="*.txt", help="篩選標註檔名，例如 'frame_*.txt'")
    parser.add_argument("--limit", type=int, help="只處理相對路徑排序後的前 N 個標註檔")
    parser.add_argument("--sam-model", default="sam_b.pt", help="SAM 權重名稱或本機路徑（預設 sam_b.pt）")
    parser.add_argument("--device", help="推論裝置，例如 cpu、mps 或 0，預設由 Ultralytics 選擇")
    parser.add_argument("--boxes-per-pass", type=int, default=32,
                        help="每張圖片每次送入 SAM 的框數（1–1000，預設 32）")
    args = parser.parse_args()
    images = (args.images or args.data / "images").expanduser().resolve()
    labels = (args.labels or args.data / "labels").expanduser().resolve()
    output = (args.output or labels.parent / "labels-segment").expanduser().resolve()
    if not images.is_dir() or not labels.is_dir():
        parser.error(f"請確認原圖目錄 {images} 與標註目錄 {labels} 均存在")
    if any(path.is_relative_to(output) or output.is_relative_to(path) for path in (labels, images)):
        parser.error("請指定獨立的多邊形輸出目錄，以保護來源檔案")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必須是正整數")
    if not 1 <= args.boxes_per_pass <= 1000:
        parser.error("--boxes-per-pass 必須介於 1 和 1000")
    try:
        pairs = collect_pairs(images, labels, output, args.pattern, args.limit)
        return convert(pairs, args.sam_model, args.device, args.boxes_per_pass)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"轉檔失敗：{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
