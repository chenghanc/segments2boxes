# YOLO 框與多邊形標註轉換

`convert_labels.py` 會掃描資料夾裡的 YOLO Segmentation `.txt` 標註，使用 Ultralytics 的 `segments2boxes()` 計算每個多邊形的水平外接框。輸出沿用原檔名、物件順序與 `class_id`，每行格式為 `class_id x_center y_center width height`，座標皆為 0 到 1 的正規化數值。

## 建立環境

先安裝好 `uv`，再於專案根目錄執行以下指令。

```bash
uv python install 3.12
uv venv --python 3.12 --seed venv
source venv/bin/activate
pip install ultralytics
```

## 批次轉檔

將多邊形標註放在 `poly/`。先轉換依檔名排序的前 5 個標註檔，結果會存入 `boxes_sample/`。

```bash
python convert_labels.py --input poly --output boxes_sample --limit 5
```

確認樣本後，可將全部標註轉到 `boxes/`。

```bash
python convert_labels.py --input poly --output boxes
```

重跑會更新輸出資料夾中的同名標註。若資料分在 `train/`、`val/` 等子資料夾，可加上 `--recursive` 保留目錄結構。其他選項可用 `python convert_labels.py --help` 查看。

## Bounding Box 轉多邊形

`bbox_to_segments.py` 使用 Ultralytics 的 `yolo_bbox2segment()`。每個框需要同名原圖，SAM 會根據影像內容估計輪廓。請在 `data/images/` 放原圖、`data/labels/` 放五欄框標註；若分為 `train/`、`val/`，兩側使用相同的子目錄結構。

```bash
python bbox_to_segments.py --data data
```

多邊形會依原相對路徑寫入 `data/labels-segment/`，保留原始物件行序與類別。首次使用預設的 `sam_b.pt` 時會下載權重。若圖片與標註分開存放，可各自指定目錄：

```bash
python bbox_to_segments.py --images /path/to/images --labels box --output labels-segment --limit 5
```

`--sam-model` 可指定本機權重，`--device` 可指定 `cpu`、`mps` 或 GPU 編號。記憶體有限時可調低 `--boxes-per-pass`。若某張圖的框數與有效多邊形數不符，程式會列出該檔並保留既有輸出。
