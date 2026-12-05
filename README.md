# YOLO 標註轉換與偵測框評估

本專案提供多邊形與偵測框兩種 YOLO 標註格式的轉換工具，也可用 IoU 比對預測框與標註框，輸出逐圖與各類別的評估結果。

## 建立環境

標註轉換需要 Ultralytics。先安裝 `uv`，再於專案根目錄執行以下指令。若只要評估或重現模擬預測，使用 Python 3.12 的標準函式庫即可。

```bash
uv python install 3.12
uv venv --python 3.12 --seed venv
source venv/bin/activate
pip install ultralytics
```

## 多邊形轉偵測框

`convert_labels.py` 使用 Ultralytics 的 `segments2boxes()` 計算每個多邊形的水平外接框，沿用原檔名、物件順序與 `class_id`。將多邊形標註放在 `poly/`，以下指令會依檔名排序，先將前 5 份標註轉換到 `boxes_sample/`。

```bash
python convert_labels.py --input poly --output boxes_sample --limit 5
```

確認樣本後，可將全部標註轉到 `boxes/`。

```bash
python convert_labels.py --input poly --output boxes
```

重跑會更新輸出資料夾中的同名標註。若資料分在 `train/`、`val/` 等子資料夾，可加上 `--recursive` 保留目錄結構。其他選項可用 `python convert_labels.py --help` 查看。

## 偵測框轉多邊形

`bbox_to_segments.py` 使用 Ultralytics 的 `yolo_bbox2segment()`。每個框需要同名原圖，SAM 會根據影像內容估計輪廓。請在 `data/images/` 放原圖、`data/labels/` 放五欄框標註；若分為 `train/`、`val/`，兩側使用相同的子目錄結構。

```bash
python bbox_to_segments.py --data data
```

多邊形會依原相對路徑寫入 `data/labels-segment/`，保留原始物件行序與類別。首次使用預設的 `sam_b.pt` 時會下載權重。若圖片與標註分開存放，可各自指定目錄：

```bash
python bbox_to_segments.py --images /path/to/images --labels box --output labels-segment --limit 5
```

`--sam-model` 可指定本機權重，`--device` 可指定 `cpu`、`mps` 或 GPU 編號。記憶體有限時可調低 `--boxes-per-pass`。若某張圖的框數與有效多邊形數不符，程式會列出該檔並保留既有輸出。

## 偵測框評估

這組資料包含 5 張影格。兩個資料夾中的同名 `.txt` 對應同一張影格，每行代表一個物件。兩側使用相同的類別編號，`cx`、`cy` 是框中心，`width`、`height` 是框寬與高，座標均相對於原圖寬高正規化至 0 到 1。

| 資料夾 | 評估參數 | 每行欄位 | 內容 |
|---|---|---|---|
| [box/](box/) | `--gt-dir` | `class_id cx cy width height` | 5 份真實標註，共 115 個框 |
| [box-pred/](box-pred/) | `--pred-dir` | `class_id cx cy width height confidence` | 以種子 42 從標註模擬的 5 份預測，共 117 個框 |

評估器在同一張影格內尋找**類別相同、IoU ≥ 0.5** 的框。IoU 是交集面積除以聯集面積。本次保留全部信心分數，候選配對依信心分數由高到低處理，同分時優先選 IoU 較高者。每個框最多配對一次。成功配對的一組算 1 TP，剩餘的預測框各算 1 FP，剩餘的標註框各算 1 FN。

若某張影格只有標註檔，該圖的標註框全數計入 FN。若只有預測檔，預測框全數計入 FP。

### 評估現有預測

在專案根目錄執行以下指令，將兩份報表寫入 `rerun/box-pred-evaluation/`，再與基準報表比對。兩個 `diff` 都應無輸出，結束碼為 0。

```bash
python3 filter-out-fpfn-iou.py \
  --gt-dir box \
  --pred-dir box-pred \
  --iou-threshold 0.5 \
  --output rerun/box-pred-evaluation/per_image.csv \
  --summary-output rerun/box-pred-evaluation/summary.csv

diff -u box-pred-evaluation/per_image.csv rerun/box-pred-evaluation/per_image.csv
diff -u box-pred-evaluation/summary.csv rerun/box-pred-evaluation/summary.csv
```

### 重現評估結果（種子 42）

在專案根目錄指定 YOLO 五欄標註資料夾。省略參數時使用 `box/`。

```bash
./reproduce_seed_42.sh box
./reproduce_seed_42.sh cars
```

腳本使用種子 42 產生模擬預測，並以 IoU ≥ 0.5 評估。重跑結果存於 GT 旁的 `repro-seed-42/`，已有的預測檔和報表會用來比對；缺少的輸出會建立為 `<資料集>-pred/` 和 `<資料集>-pred-evaluation/`。

### 將評估結果寫入 README

`update_readme_tables.py` 是選用的報表工具。它讀取既有的 `per_image.csv` 和 `summary.csv`，把逐圖、整體與各類別數值寫成 Markdown 表格。請在評估完成後手動執行。

```bash
python3 update_readme_tables.py --report-dir box-pred-evaluation
python3 update_readme_tables.py --report-dir cars-pred-evaluation
```

工具會從上述報表目錄名稱辨識 `box` 或 `cars`，並更新對應的表格。首次寫入 `cars` 時會新增該區段。自訂報表目錄名稱時，可用 `--dataset box` 或 `--dataset cars` 指定。

### 逐圖結果

<!-- BEGIN iou-per-image -->

| 影格 | 標註框 | 預測框 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| frame_000150 | 23 | 23 | 22 | 1 | 1 |
| frame_000180 | 23 | 24 | 22 | 2 | 1 |
| frame_000210 | 25 | 26 | 21 | 5 | 4 |
| frame_000270 | 22 | 22 | 20 | 2 | 2 |
| frame_000300 | 22 | 22 | 19 | 3 | 3 |
| **合計** | **115** | **117** | **104** | **13** | **11** |

<!-- END iou-per-image -->

逐圖報表可用 `TP + FP = 預測框數`、`TP + FN = 標註框數` 核對。合計列加總所有影格的計數。[逐圖 CSV](box-pred-evaluation/per_image.csv)

### 整體與各類別結果

<!-- BEGIN iou-summary -->

| class_id | TP | FP | FN | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| overall | 104 | 13 | 11 | 0.888889 | 0.904348 | 0.896552 |
| 1 | 58 | 0 | 6 | 1.000000 | 0.906250 | 0.950820 |
| 3 | 5 | 3 | 0 | 0.625000 | 1.000000 | 0.769231 |
| 4 | 12 | 3 | 1 | 0.800000 | 0.923077 | 0.857143 |
| 5 | 2 | 2 | 0 | 0.500000 | 1.000000 | 0.666667 |
| 6 | 1 | 1 | 0 | 0.500000 | 1.000000 | 0.666667 |
| 10 | 26 | 4 | 4 | 0.866667 | 0.866667 | 0.866667 |

<!-- END iou-summary -->

統計報表的 `overall` 列先加總各影格的計數，再計算 Precision、Recall 與 F1-score。後續每個 `class_id` 各佔一列，列出該類別的 TP、FP、FN 與三項指標。指標的分母為零時記為 0。[整體與各類別 CSV](box-pred-evaluation/summary.csv)
