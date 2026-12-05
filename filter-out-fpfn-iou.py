"""逐張比對 YOLO 偵測框，輸出逐圖計數及整體與各類別的評估指標。"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CSV_HEADER = ("image", "TP", "FP", "FN")
SUMMARY_HEADER = ("class_id", "TP", "FP", "FN", "Precision", "Recall", "F1-score")


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def summary_row(self, class_id: int | str) -> tuple:
        predicted = self.tp + self.fp
        actual = self.tp + self.fn
        precision = self.tp / predicted if predicted else 0.0
        recall = self.tp / actual if actual else 0.0
        f1 = 2 * self.tp / (predicted + actual) if predicted + actual else 0.0
        return class_id, self.tp, self.fp, self.fn, f"{precision:.6f}", f"{recall:.6f}", f"{f1:.6f}"


@dataclass(frozen=True)
class Box:
    class_id: int
    left: Decimal
    top: Decimal
    right: Decimal
    bottom: Decimal
    confidence: Decimal | None = None

    @property
    def area(self) -> Decimal:
        return (self.right - self.left) * (self.bottom - self.top)

    def iou(self, other: "Box") -> Decimal:
        width = min(self.right, other.right) - max(self.left, other.left)
        height = min(self.bottom, other.bottom) - max(self.top, other.top)
        if width <= 0 or height <= 0:
            return Decimal(0)
        intersection = width * height
        return intersection / (self.area + other.area - intersection)


def unit_interval(text: str) -> Decimal:
    """保留 YOLO 十進位座標的精度，以便比較剛好落在門檻上的 IoU。"""
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"無效數值 {text!r}") from exc
    if not value.is_finite() or not 0 <= value <= 1:
        raise ValueError(f"數值必須介於 0 和 1 之間，收到 {text!r}")
    return value


def parse_box(fields: list[str], prediction: bool) -> Box:
    if len(fields) != 5 and not (prediction and len(fields) == 6):
        expected = "五欄或六欄（末欄為 confidence）" if prediction else "五欄"
        raise ValueError(f"YOLO 偵測框應有{expected}，實際為 {len(fields)} 欄")
    if not (fields[0].isascii() and fields[0].isdigit()):
        raise ValueError(f"class_id 必須是非負整數，收到 {fields[0]!r}")
    cx, cy, width, height = map(unit_interval, fields[1:5])
    if width == 0 or height == 0:
        raise ValueError("框的寬與高必須大於零")
    confidence = unit_interval(fields[5]) if len(fields) == 6 else None
    return Box(int(fields[0]), cx - width / 2, cy - height / 2,
               cx + width / 2, cy + height / 2, confidence)


def read_boxes(path: Path, *, prediction: bool, min_confidence: Decimal | None = None) -> list[Box]:
    try:
        source = path.open(encoding="utf-8-sig")
    except FileNotFoundError:
        return []
    boxes = []
    with source:
        for line_number, line in enumerate(source, 1):
            fields = line.split()
            if not fields:
                continue
            try:
                box = parse_box(fields, prediction)
                if min_confidence is not None:
                    if box.confidence is None:
                        raise ValueError("使用 --min-confidence 時，預測框需有第六欄 confidence")
                    if box.confidence < min_confidence:
                        continue
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number} {exc}") from exc
            boxes.append(box)
    return boxes


def count_matches(
    predictions: list[Box], ground_truth: list[Box], threshold: Decimal,
    *, totals_by_class: defaultdict[int, Counts] | None = None,
) -> tuple[int, int, int]:
    """回傳逐圖 TP、FP、FN，並可用同一組配對累加各類別的計數。"""
    truth_by_class = defaultdict(list)
    for truth_id, truth in enumerate(ground_truth):
        truth_by_class[truth.class_id].append((truth_id, truth))

    candidates = []
    for pred_id, pred in enumerate(predictions):
        score = pred.confidence if pred.confidence is not None else Decimal(-1)
        for truth_id, truth in truth_by_class.get(pred.class_id, ()):
            overlap = pred.iou(truth)
            if overlap >= threshold:
                candidates.append((-score, -overlap, pred_id, truth_id))

    used_predictions = set()
    used_truth = set()
    for _, _, pred_id, truth_id in sorted(candidates):
        if pred_id in used_predictions or truth_id in used_truth:
            continue
        used_predictions.add(pred_id)
        used_truth.add(truth_id)

    if totals_by_class is not None:
        for pred_id, pred in enumerate(predictions):
            counts = totals_by_class[pred.class_id]
            if pred_id in used_predictions:
                counts.tp += 1
            else:
                counts.fp += 1
        for truth_id, truth in enumerate(ground_truth):
            if truth_id not in used_truth:
                totals_by_class[truth.class_id].fn += 1

    tp = len(used_truth)
    return tp, len(predictions) - tp, len(ground_truth) - tp


def image_index(pred_dir: Path, gt_dir: Path, images_dir: Path | None) -> dict[Path, str]:
    """以標籤相對路徑為鍵，保留子目錄與含多個點的檔名。"""
    if images_dir is None:
        return {
            label.relative_to(root): label.relative_to(root).with_suffix("").as_posix()
            for root in (pred_dir, gt_dir)
            for label in root.rglob("*.txt") if label.is_file()
        }

    images = {}
    for path in images_dir.rglob("*"):
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
            relative = path.relative_to(images_dir)
            key = relative.with_suffix(".txt")
            if key in images:
                raise ValueError(f"{images[key]} 與 {relative} 對應到同一個標籤 {key}")
            images[key] = relative.as_posix()
    return images


@contextmanager
def csv_destination(output: Path | None) -> Iterator[TextIO]:
    """有指定路徑時先暫存，整份報表寫完後才替換目的檔。"""
    if output is None:
        yield sys.stdout
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            yield temporary
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def write_csv(rows: Iterable[tuple], output: Path | None) -> None:
    with csv_destination(output) as stream:
        writer = csv.writer(stream, lineterminator="\n" if output is None else "\r\n")
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
        stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "每行格式為 class_id cx cy width height，座標已正規化；預測可加第六欄 confidence。"
            "同類別的配對優先比較 confidence，再比較 IoU。單張圖片缺少某側標籤檔時，"
            "該側視為零個框。"
        ),
    )
    parser.add_argument("--pred-dir", type=Path, default=Path("../fpfn_analysis/labels"),
                        help="預測標籤資料夾，預設 ../fpfn_analysis/labels")
    parser.add_argument("--gt-dir", type=Path, default=Path("../fpfn_analysis/error"),
                        help="真實標註資料夾，預設 ../fpfn_analysis/error")
    parser.add_argument("--images-dir", type=Path,
                        help="以此資料夾的圖片為評估清單（含子目錄）；省略時取兩側標籤相對路徑的聯集")
    parser.add_argument("--iou-threshold", type=unit_interval, default=Decimal("0.5"),
                        help="最低配對 IoU，大於 0 且小於等於 1，預設 0.5")
    parser.add_argument("--min-confidence", type=unit_interval,
                        help="保留分數達門檻的預測框，需六欄預測標籤；預設保留全部")
    parser.add_argument("--output", type=Path, metavar="REPORT.csv",
                        help="寫入 UTF-8 CSV 報表；省略時將 CSV 輸出到終端機")
    parser.add_argument("--summary-output", type=Path, metavar="SUMMARY.csv",
                        help="整體及各類別統計。預設在逐圖報表旁產生 <檔名>_summary.csv；"
                             "逐圖結果輸出到終端機時，預設為目前目錄的 detection_summary.csv。分母為零的指標記為 0")
    args = parser.parse_args()

    if args.iou_threshold == 0:
        parser.error("--iou-threshold 必須大於 0")
    for folder in (args.pred_dir, args.gt_dir, args.images_dir):
        if folder is not None and not folder.is_dir():
            parser.error(f"找不到資料夾 {folder}")
    try:
        summary = args.summary_output
        if summary is None:
            summary = (args.output.with_name(f"{args.output.stem}_summary.csv")
                       if args.output is not None else Path("detection_summary.csv"))
        if args.output is not None:
            detail_path, summary_path = args.output.resolve(), summary.resolve()
            if detail_path.is_relative_to(summary_path) or summary_path.is_relative_to(detail_path):
                raise ValueError("逐圖報表與統計報表需要各自獨立的檔案路徑")
            if detail_path.exists() and summary_path.exists() and detail_path.samefile(summary_path):
                raise ValueError("逐圖報表與統計報表指向同一個檔案")
        for output in (args.output, summary):
            if output is None:
                continue
            report = output.resolve()
            if report.is_dir():
                raise ValueError(f"報表路徑 {report} 為資料夾，請指定檔名")
            for folder in (args.pred_dir, args.gt_dir):
                if report.suffix.lower() == ".txt" and report.is_relative_to(folder.resolve()):
                    raise ValueError(f"報表路徑 {report} 會被當成輸入標籤，請另選路徑")
            if (args.images_dir is not None and report.suffix.lower() in IMAGE_SUFFIXES
                    and report.is_relative_to(args.images_dir.resolve())):
                raise ValueError(f"報表路徑 {report} 會被當成輸入圖片，請另選路徑")
        images = image_index(args.pred_dir, args.gt_dir, args.images_dir)
        if not images:
            raise ValueError("找不到可評估的圖片或標籤，請確認輸入資料夾")
        rows = []
        overall = Counts()
        totals_by_class = defaultdict(Counts)
        for label, image in sorted(images.items()):
            predictions = read_boxes(args.pred_dir / label, prediction=True, min_confidence=args.min_confidence)
            ground_truth = read_boxes(args.gt_dir / label, prediction=False)
            tp, fp, fn = count_matches(predictions, ground_truth, args.iou_threshold, totals_by_class=totals_by_class)
            rows.append((image, tp, fp, fn))
            overall.tp += tp
            overall.fp += fp
            overall.fn += fn

        summary_rows = [overall.summary_row("overall")]
        summary_rows.extend(counts.summary_row(class_id) for class_id, counts in sorted(totals_by_class.items()))
        with csv_destination(summary) as stream:
            writer = csv.writer(stream)
            writer.writerow(SUMMARY_HEADER)
            writer.writerows(summary_rows)
            stream.flush()
            write_csv(rows, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"評估失敗：{exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
