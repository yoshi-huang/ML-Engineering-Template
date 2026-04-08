# 神經網路訓練範本

## 檔案結構
```
.
├── main.py                  # 程式進入點
├── configs/config.yaml      # 超參數設定
├── data/
│   ├── heart.csv            # 原始資料集
│   └── dataset.py           # 資料載入與前處理
├── models/
│   ├── model.py             # MLP 模型定義
│   └── model.pth            # 訓練後儲存的權重
├── engine/
│   ├── train.py             # 訓練迴圈
│   └── evaluate.py          # 驗證 / 測試評估
├── utils/
│   ├── config.py            # 讀取 YAML 設定
│   ├── logger.py            # 日誌工具
│   └── seed.py              # 隨機種子
├── logs/                    # 每次實驗的日誌檔
└── runs/                    # TensorBoard 事件檔
```

---

## 執行流程
```mermaid
flowchart TD
    A([main.py]) --> INIT

    subgraph INIT["初始化"]
        direction LR
        B[偵測裝置 CUDA / CPU]
        B --> C[產生實驗名稱\nexp_timestamp]
        C --> D[建立 TensorBoard Writer\nruns/exp_*/]
        C --> E[建立 Logger\nlogs/exp_*/train.log\nlogs/latest.log]
    end

    D --> CONFIG
    E --> CONFIG

    subgraph CONFIG["讀取設定 : utils/config.py"]
        direction TD
        F[載入 configs/config.yaml\nbatch_size=32 / lr=0.0005 / epochs=100\ninput_dim=20 / num_classes=2]
    end

    CONFIG --> DATA

    subgraph DATA["資料準備 : data/dataset.py"]
        direction TD
        G[讀取 heart.csv] --> H[One-Hot Encoding\nSex / ChestPainType / RestingECG\nExerciseAngina / ST_Slope]
        H --> I[train_test_split\n10% → Test]
        I --> J[train_test_split\n10% → Val / 90% → Train]
        J --> K[包裝成 CSVDataset\nX: float32 / y: long]
    end

    DATA --> DL

    subgraph DL["DataLoader"]
        direction TD
        L[train_loader\nshuffle=True]
        M[val_loader\nshuffle=True]
        N[test_loader\nshuffle=False]
    end

    DL --> MODEL

    subgraph MODEL["模型定義 : models/model.py"]
        O["MLP\nLinear(20→64) + ReLU\nLinear(64→64) + ReLU\nLinear(64→2)"]
    end

    MODEL --> OPTIM

    subgraph OPTIM["訓練元件"]
        direction TD
        P[Loss: CrossEntropyLoss]
        Q[Optimizer: SGD lr=0.0005]
    end

    OPTIM --> TRAIN

    subgraph TRAIN["Train : engine/train.py"]
        direction TD
        R([for epoch in range 100]) --> S

        subgraph TRAINLOOP["Train Loop  model.train()"]
            
            S[for X, y in train_loader]
            S --> T[forward: preds = model X]
            T --> U[loss = CrossEntropyLoss preds, y]
            U --> V[loss.backward]
            V --> W[optimizer.step]
            W --> X2[累加 epoch_train_loss]
        end

        X2 --> VAL

        subgraph VAL["Validation : engine/evaluate.py"]
            Y[model.eval + no_grad]
            Y --> Z[計算 val_loss / val_acc]
        end

        Z --> LOG

        subgraph LOG["日誌記錄"]
            AA[TensorBoard\nLoss/train · Loss/val · Acc/val]
            AB[Logger\n每 4 epoch 寫入 log]
        end

        LOG --> R
    end

    TRAIN --> TEST

    subgraph TEST["TEST : engine/evaluate.py"]
        AC[evaluate model, test_loader]
        AC --> AD[test_loss / test_acc]
        AD --> AE[Logger: TEST 結果]
    end

    TEST --> SAVE
    SAVE[torch.save\nmodels/model.pth]
```

---

## 簡易流程圖

```mermaid
flowchart LR
    A([main.py]) --> B[讀取 config.yaml]
    B --> C[載入 heart.csv\nOne-Hot Encoding\nTrain / Val / Test split]
    C --> D[建立 MLP 模型\n20 → 64 → 64 → 2]
    D --> E[訓練 100 epochs\nSGD + CrossEntropyLoss]
    E --> F{每個 epoch}
    F --> G[計算 Train Loss]
    G --> H[計算 Val Loss / Acc]
    H --> I[寫入 TensorBoard & Logger]
    I --> F
    F --> |完成| J[Test 評估]
    J --> K[儲存 model.pth]
```

---

## 輸出產物

| 產物 | 路徑 |
|------|------|
| 模型權重 | `models/model.pth` |
| 實驗日誌 | `logs/exp_{timestamp}/train.log` |
| 最新日誌 | `logs/latest.log` |
| TensorBoard | `runs/exp_{timestamp}/` |
