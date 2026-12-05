"""從 YOLO 五欄標註模擬含 confidence 的六欄預測框。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory


def read_annotations(source: Path) -> dict[str, list[tuple]]:
    annotations = {}
    for path in sorted(p for p in source.rglob("*.txt") if p.is_file()):
        boxes = []
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            try:
                if len(fields) != 5:
                    raise ValueError("需要 class_id cx cy width height 五欄")
                class_id = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if class_id < 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError("請使用非負類別編號與正規化座標，框寬高須大於零")
            except ValueError as exc:
                raise ValueError(f"{path}:{number} {exc}") from exc
            boxes.append((class_id, x, y, w, h))
        annotations[path.relative_to(source).as_posix()] = boxes
    return annotations


def jitter(box, rng):
    x, y, w, h = box
    x += w * rng.uniform(-0.06, 0.06)
    y += h * rng.uniform(-0.06, 0.06)
    w *= rng.uniform(0.92, 1.08)
    h *= rng.uniform(0.92, 1.08)
    left, right = max(0.0, x - w / 2), min(1.0, x + w / 2)
    top, bottom = max(0.0, y - h / 2), min(1.0, y + h / 2)
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def simulate_image(boxes, classes, rng):
    if not classes:
        return []
    predictions = []
    for class_id, *box in boxes:
        if rng.random() < 0.07:
            continue
        coords = jitter(box, rng)
        if len(classes) > 1 and rng.random() < 0.06:
            other = rng.choice([c for c in classes if c != class_id])
            predictions.append((other, *coords, rng.uniform(0.40, 0.85)))
        else:
            predictions.append((class_id, *coords, rng.uniform(0.70, 0.98)))
            if rng.random() < 0.04:
                predictions.append((class_id, *jitter(box, rng), rng.uniform(0.25, 0.65)))

    # 找得到空白區域時才加入背景誤檢。
    for _ in range(200):
        x, y = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)
        w, h = rng.uniform(0.025, 0.07), rng.uniform(0.025, 0.07)
        if all(abs(x - gx) > (w + gw) / 2 or abs(y - gy) > (h + gh) / 2
               for _, gx, gy, gw, gh in boxes):
            predictions.append((rng.choice(classes), x, y, w, h, rng.uniform(0.25, 0.60)))
            break

    rng.shuffle(predictions)
    return predictions


def generate(source: Path, destination: Path, seed: int) -> None:
    if not source.is_dir():
        raise ValueError(f"找不到標註資料夾 {source}")
    src, dest = source.resolve(), destination.resolve()
    if src.is_relative_to(dest) or dest.is_relative_to(src):
        raise ValueError("標註與預測資料夾不能相同或互相包含")
    annotations = read_annotations(source)
    if not annotations:
        raise ValueError(f"{source} 中找不到 .txt 標註檔")
    classes = sorted({row[0] for boxes in annotations.values() for row in boxes})

    rng = random.Random(seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "predictions"
        staged.mkdir()
        total = 0
        for filename, boxes in annotations.items():
            predictions = simulate_image(boxes, classes, rng)
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {score:.6f}\n"
                     for c, x, y, w, h, score in predictions]
            output = staged / filename
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes("".join(lines).encode("ascii"))
            total += len(predictions)

        if destination.is_dir() and any(destination.iterdir()):
            existing = {p.relative_to(destination).as_posix() for p in destination.rglob("*.txt")}
            if existing != set(annotations) or any(
                (destination / name).read_bytes() != (staged / name).read_bytes() for name in annotations
            ):
                raise ValueError(f"{destination} 已有其他資料，請用 --pred-dir 指定新的輸出路徑")
        else:
            staged.replace(destination)
    print(f"seed={seed}，{len(annotations)} 份預測檔，共 {total} 個框，輸出於 {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=Path("box"), help="五欄 YOLO 標註資料夾，含子目錄（預設 box）")
    parser.add_argument("--pred-dir", type=Path, default=Path("box-pred"), help="六欄預測輸出資料夾（預設 box-pred）")
    parser.add_argument("--seed", type=int, default=42, help="亂數種子（預設 42）")
    args = parser.parse_args()
    try:
        generate(args.gt_dir, args.pred_dir, args.seed)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"模擬失敗：{exc}\n")


if __name__ == "__main__":
    main()
