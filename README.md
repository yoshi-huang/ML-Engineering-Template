# ML Template

一個基於 PyTorch 的表格資料分類訓練框架，支援 Stratified K-Fold 交叉驗證、排列重要性分析與 TensorBoard 視覺化，適合快速套用於 CSV 格式的監督式學習任務。

---

## 目錄結構

```
ML_template/
├── artifacts/                  # 訓練產出物（特徵名稱、中位數）
│   ├── feature_names.json
│   └── median_values.json
├── configs/
│   └── config.yaml             # 所有超參數與路徑設定
├── data/
│   ├── dataset.py              # 訓練用資料集建構
│   └── preprocess.py           # 推論用資料預處理
├── engine/
│   ├── train.py                # 訓練迴圈
│   └── evaluate.py             # 評估 & 排列重要性
├── models/
│   └── model.py                # MLP + 殘差塊架構
├── utils/
│   ├── config.py               # YAML 載入 & CLI 參數解析
│   ├── logger.py               # 日誌設定
│   ├── model_utils.py          # 實驗資訊記錄
│   └── seed.py                 # 隨機種子設定
├── scripts/
│   └── init.bat                # 清理 runs/ 目錄
├── runs/                       # 訓練日誌 & TensorBoard 檔案
│   └── latest.log
├── main.py                     # 訓練入口
├── inference.py                # 推論入口
└── requirements.txt
```

---

## 環境安裝

```bash
pip install -r requirements.txt
```

PyTorch 需另行安裝（依 CUDA 版本選擇），請參考 [官方安裝指引](https://pytorch.org/get-started/locally/)。

---

## 快速開始

### 1. 設定 `configs/config.yaml`

```yaml
train:
  batch_size: 6
  lr: 1.0e-5
  epochs: 40
  random_state: 42

data:
  path: data/train.csv       # 訓練資料路徑
  test_size: 0.15            # 測試集比例
  categorical_cols:          # 需要 One-Hot 編碼的欄位（留空則不編碼）
    - Sex
    - Embarked
  feature_cols:              # 特徵欄位（留空則自動取「最後一欄以外的所有欄位」）
    - Pclass
    - Sex
    - Age
  label_cols:                # 標籤欄位（留空則自動取「最後一欄」）
    - Survived

KFold:
  n_splits: 5

model:
  input_dim: 128             # 輸入特徵維度（需與預處理後特徵數一致）
  num_classes: 2
  hidden_dim: 256

inference:
  data_path: data/test.csv
  model_path: runs/exp_xxx/fold_1/model.pth   # 選擇要使用的 fold checkpoint
  output_path: data/infer.csv
  batch_size: 64
  task_id_offset: 1        # 輸出 CSV 的起始 ID
```

### 2. 執行訓練

```bash
python main.py
```

支援 CLI 參數覆蓋 config，例如：

```bash
python main.py --epochs 60 --lr 1e-4 --kfold 3 --batch_size 32
```

| 參數 | 說明 | 對應 config |
|---|---|---|
| `--epochs` | 訓練 epoch 數 | `train.epochs` |
| `--lr` | 學習率 | `train.lr` |
| `--batch_size` | Batch 大小 | `train.batch_size` |
| `--kfold` | K-Fold 折數 | `KFold.n_splits` |
| `--hidden_dim` | 隱藏層寬度 | `model.hidden_dim` |
| `--dataset_path` | 訓練資料路徑 | `data.path` |
| `--test_size` | 測試集比例 | `data.test_size` |
| `--random_state` | 隨機種子 | `train.random_state` |

### 3. 執行推論

完成訓練後，從 `runs/` 中選擇 checkpoint，填入 `config.yaml` 的 `inference.model_path`，再執行：

```bash
python inference.py
```

結果會輸出到 `inference.output_path` 指定的路徑（預設 `data/infer.csv`）。

---

## 訓練流程說明

```
main.py
  ├── 載入 config（YAML + CLI 覆蓋）
  ├── build_train_dataset()  →  儲存 artifacts/
  └── Stratified K-Fold 迴圈
        ├── 初始化 MLP + AdamW + CrossEntropyLoss
        ├── train()  →  逐 epoch 訓練 & 驗證
        │     └── evaluate()  →  計算 loss & accuracy
        ├── sensitivity_analysis()  →  排列重要性
        ├── 儲存 model.pth
        └── 印出 fold 分數摘要
```

每個 fold 的輸出存放於 `runs/<exp_name>/fold_<n>/`：

```
runs/
└── exp_1234567890/
    ├── fold_1/
    │   ├── train.log
    │   ├── model.pth
    │   └── events.out.tfevents.*   ← TensorBoard
    ├── fold_2/
    │   └── ...
    └── latest.log                  ← 最新一次執行的日誌（每次覆蓋）
```

---

## 模型架構

`MLP`（`models/model.py`）由以下三個部分組成：

1. **Input Projection**：`Linear → BatchNorm1d → ReLU`
2. **3 × Residual Block**：每個 block 為 `Linear → BatchNorm1d → ReLU`，加上 skip connection
3. **Output Head**：`Linear(hidden_dim → num_classes)`

---

## TensorBoard 視覺化

訓練過程中自動寫入以下指標，執行以下指令即可開啟：

```bash
tensorboard --logdir runs/
```

| 指標 | 說明 |
|---|---|
| `Loss/train` | 每 epoch 的訓練 loss |
| `Loss/val` | 每 epoch 的驗證 loss |
| `Acc/val` | 每 epoch 的驗證準確率 |
| 計算圖 | 訓練結束後記錄模型結構 |

---

## 特徵重要性

訓練完成後，系統會自動執行**排列重要性分析（Permutation Importance）**：依序對每個特徵欄位隨機打亂，計算準確率下降幅度。下降越多代表該特徵對模型越重要，結果會以 group（欄位前綴）彙總並輸出到日誌。

---

## 資料預處理

| 情境 | 說明 |
|---|---|
| `feature_cols` / `label_cols` 留空 | **簡易模式**：對 `categorical_cols` 做 One-Hot，取最後一欄為標籤 |
| 明確指定欄位 | **完整模式**：自動補全 NaN（以訓練集中位數填補）、加入缺失值指示旗標、One-Hot 編碼 |

推論時會載入 `artifacts/` 內的 `feature_names.json` 與 `median_values.json`，確保特徵空間與訓練時完全一致。

---

## 清理訓練記錄

```bat
scripts\init.bat
```

執行後會清空 `runs/` 下所有子資料夾，並重置 `latest.log`。

---

## 依賴套件

| 套件 | 用途 |
|---|---|
| `torch` | 模型訓練與推論 |
| `scikit-learn` | Stratified K-Fold、train/test split |
| `pandas` / `numpy` | 資料處理 |
| `pyyaml` | 讀取設定檔 |
| `tensorboard` | 訓練視覺化 |
| `tqdm` / `rich` | 進度條顯示 |
| `matplotlib` | 圖表（可擴充使用） |
