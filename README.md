# ML Template

這是一個精簡的 PyTorch 二元分類訓練模板，適合用 CSV 資料快速建立 MLP baseline。專案已包含資料讀取、資料切分、模型訓練、驗證、測試、日誌紀錄、TensorBoard 視覺化與模型權重輸出。

## 專案結構

```text
.
├── main.py                    # 訓練入口：讀設定、建資料集、建模型並開始訓練
├── requirements.txt           # Python 套件需求
├── configs/
│   └── config.yaml            # 訓練、資料與模型參數
├── data/
│   ├── full_dataset.csv       # 預設訓練資料
│   └── dataset.py             # CSV 讀取、one-hot encoding、train/val/test split
├── engine/
│   ├── train.py               # 訓練迴圈、TensorBoard 與 logger 紀錄
│   └── evaluate.py            # 驗證/測試 loss 與 accuracy
├── models/
│   ├── model.py               # MLP 模型定義
│   └── model.pth              # 訓練後輸出的模型權重
├── utils/
│   ├── config.py              # 讀取 YAML 並處理命令列參數
│   ├── logger.py              # 訓練日誌設定
│   └── seed.py                # 隨機種子工具
├── logs/                      # 訓練 log 輸出
├── runs/                      # TensorBoard event files
└── Scripts/
    ├── init.bat               # 清理 logs 與 runs
    └── run.bat                # 啟動虛擬環境、訓練並開啟 TensorBoard
```

## 環境安裝

建議使用 Python 虛擬環境。

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如果需要 GPU，請依照你的 CUDA 版本安裝對應的 PyTorch。CPU 環境也可以直接執行。

## 快速開始

直接使用預設設定訓練：

```powershell
python main.py
```

或覆寫部分訓練參數：

```powershell
python main.py --epochs 80 --batch_size 32 --lr 0.0005
```

指定其他 CSV：

```powershell
python main.py --dataset_path data/full_dataset.csv
```

Windows 也可以執行：

```bat
Scripts\run.bat
```

這個腳本會啟動 `.venv`、執行 `python main.py --epochs 80`，最後用 `tensorboard --logdir=runs` 開啟訓練紀錄。

## 設定檔

預設設定位於 `configs/config.yaml`：

```yaml
train:
  batch_size: 32
  lr: 0.0005
  epochs: 100

data:
  path: data/full_dataset.csv

model:
  input_dim: 4
  num_classes: 2
```

目前 `main.py` 會使用 `config.yaml` 的模型設定建立：

```text
Linear(input_dim, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, num_classes)
```

optimizer 使用 `AdamW`，loss 使用 `CrossEntropyLoss`。

## 資料格式

目前資料讀取規則：

- 最後一欄會被視為 label。
- 其他欄位會被視為 feature。
- feature 會轉成 `float32`。
- label 會轉成 PyTorch `long`，以搭配 `CrossEntropyLoss`。
- 資料會先切出 10% test，再從剩餘資料切出 10% validation。

如果你的 CSV 有類別欄位，可以在 `main.py` 的 `categorical_cols` 加入欄位名稱，`data/dataset.py` 會使用 `pandas.get_dummies` 做 one-hot encoding。

## 訓練流程

```mermaid
flowchart TD
    A["main.py"] --> B["讀取 configs/config.yaml 與 CLI 參數"]
    B --> C["CSV_loader 讀取 CSV"]
    C --> D["切分 Train / Validation / Test"]
    D --> E["建立 DataLoader"]
    E --> F["建立 MLP 模型"]
    F --> G["AdamW + CrossEntropyLoss"]
    G --> H["訓練 epochs"]
    H --> I["每個 epoch 評估 validation loss / accuracy"]
    I --> J["寫入 logs 與 TensorBoard"]
    J --> H
    H --> K["測試 test loss / accuracy"]
    K --> L["儲存 models/model.pth"]
```

## 輸出結果

訓練完成後會產生：

| 類型 | 位置 |
| --- | --- |
| 模型權重 | `models/model.pth` |
| 單次實驗 log | `logs/exp_{timestamp}/train.log` |
| 最新 log | `logs/latest.log` |
| TensorBoard | `runs/exp_{timestamp}/` |

查看 TensorBoard：

```powershell
tensorboard --logdir=runs
```

## 清理訓練輸出

若要清空 `logs` 與 `runs` 內的舊實驗輸出：

```bat
Scripts\init.bat
```

> 注意：這會刪除 `logs` 與 `runs` 底下的實驗資料夾。
