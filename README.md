# Rain_Blau

以 PyTorch 實作的條件式擴散模型實驗專案，使用 **乾淨影像與雨紋條件圖生成雨天影像**，可用於研究雨天影像合成與成對資料擴增。

模型以 U-Net 預測雜訊，並提供 DDIM 與 DDPM 取樣實作。程式中的 `sharp` 代表乾淨影像，`blur` 在本專案的雨天資料流程中代表雨天影像，`flow` 則保存三通道條件資料。

> **目前狀態：研究程式，尚未具備完整的開箱即用流程。** 儲存庫缺少 `models/losses.py`、`utils/set_condition.py`、`utils/flow_viz.py`，會阻止訓練或推論啟動；也未附資料集、預訓練權重與實驗成績。以下說明依現有原始碼整理，訓練與推論指令須先處理「[已知限制](#已知限制與排錯)」所列問題，並非已驗證可直接重現的實驗結果。

## 雨紋生成成果

| 乾淨輸入 | 生成的雨紋影像 |
| :---: | :---: |
| ![乾淨的雪山與河谷](docs/results/clean.png) | ![同一處河谷的雨紋生成結果](docs/results/generated.png) |

## 目錄

- [功能與模型流程](#功能與模型流程)
- [專案結構](#專案結構)
- [環境與安裝](#環境與安裝)
- [資料準備](#資料準備)
- [訓練](#訓練)
- [推論與評估](#推論與評估)
- [輸出檔案](#輸出檔案)
- [已知限制與排錯](#已知限制與排錯)
- [開發與問題回報](#開發與問題回報)
- [授權](#授權)

## 功能與模型流程

- 將成對的雨天／乾淨 PNG 影像整理為 scene 目錄。
- 由影像差異產生灰階雨紋遮罩，再轉為 NumPy 條件檔案。
- 使用條件式 U-Net 進行擴散模型訓練，提供 checkpoint、驗證影像與 TensorBoard 紀錄。
- 推論入口包含單批影像輸出、資料集擴增及 PSNR／LPIPS／NIQE 評估分支；目前受缺失模組及下述限制影響。

```text
雨天影像 + 對應乾淨影像
          │
          ├─ 絕對差異 → 灰階遮罩 → 平滑處理 → flow = [0, 0, mask]
          │
          └─ 訓練目標：雨天影像

帶雜訊的 RGB 影像（3）+ 乾淨 RGB 影像（3）+ flow（3）
          │
          ▼
     U-Net（9 通道輸入）→ 預測 RGB 雜訊（3 通道）
          │
          ▼
     DDIM / DDPM 取樣 → 生成雨天 RGB 影像
```

`Flow_Loader` 將影像轉為 RGB，並正規化至 `[-0.5, 0.5]`。條件資料的形狀為 `(3, H, W)`；目前前處理產生的前兩個通道皆為零，第三個通道是雨紋遮罩，並非估計出的光流。遮罩來自成對影像，因此現有資料準備流程需要雨天與乾淨影像同時存在。

## 專案結構

```text
Rain_Blau/
├── README.md
├── requirements.txt
├── dataloader.py                 # Flow_Loader 與其他影像資料載入器
├── diffusion_train.py            # 訓練、驗證與 checkpoint 儲存
├── diffusion_inference.py        # 影像生成、資料擴增與評估入口
├── models/
│   ├── __init__.py
│   ├── diffusion_model.py        # U-Net、時間嵌入與殘差模組
│   └── diffusion_network.py      # DDPM、DDIM 與 EMA 實作
├── scripts/
│   ├── prepare_scene_diff.py     # 配對影像轉 scene 與差異遮罩
│   └── make_rain_flow.py         # 差異遮罩轉三通道 .npy 條件
└── utils/
    └── utils.py                 # 種子設定、影像轉換與統計工具
```

`dataset/`、`experiments/`、`log/` 與推論結果目錄需自行準備或由執行流程建立，不包含於儲存庫內。

## 環境與安裝

目前未指定或鎖定 Python、PyTorch 與 CUDA 的已測試版本組合。請使用與所選 PyTorch 相容的 Python 環境；現有擴散模型建構流程預設使用 CUDA，完整訓練／推論應準備可用的 NVIDIA GPU。顯示卡記憶體需求取決於 batch size、裁切尺寸及模型設定，尚無實測最低規格。

以下為 Bash 環境的安裝流程：

```bash
git clone https://github.com/tonywang0621/Rain_Blau.git
cd Rain_Blau

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install tensorboard
```

`requirements.txt` 列出 `torch`、`torchvision`、`opencv-python`、`numpy`、`matplotlib`、`tqdm`、`tensorboardX`、`pyiqa`、`thop` 與 `pillow`。訓練實際匯入的是 `torch.utils.tensorboard.SummaryWriter`，因此另行安裝 `tensorboard`。

確認 PyTorch 能使用 GPU：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

安裝套件無法補足儲存庫缺失的本地模組，請先確認下方已知限制。本文所有執行指令皆以專案根目錄為工作目錄。

## 資料準備

### 1. 放置成對影像

自行準備 `train` 與 `test` 兩個 split，依下列結構放置：

```text
dataset/RAIN_data/
├── train/
│   ├── input/                   # 雨天影像
│   │   ├── 1.png
│   │   └── 2.png
│   └── target/                  # 對應乾淨影像
│       ├── 1.png
│       └── 2.png
└── test/
    ├── input/
    │   └── 1.png
    └── target/
        └── 1.png
```

資料要求：

- 同一 split 的 `input` 與 `target` 必須以相同檔名配對，影像內容須對齊、尺寸一致。
- 前處理以檔名轉整數排序，請使用 `1.png`、`2.png` 等純數字名稱，且不要同時使用 `1.png` 與 `001.png`，避免轉成相同 scene。
- 建議使用小寫 `.png` 副檔名。
- 預設 U-Net 有兩次降採樣，請事先將成對影像的高、寬調整為 **4 的倍數**；若改變 `channel_mults` 長度，尺寸需配合 `2 ** (len(channel_mults) - 1)`。
- 訓練影像的高、寬均須不小於 `--crop_size`，預設為 `128`。

### 2. 建立 scene 與差異遮罩

```bash
python scripts/prepare_scene_diff.py
```

腳本處理 `train` 與 `test`，將每對影像複製到 `sceneNNN/blur/00000.png` 與 `sceneNNN/sharp/00000.png`，並以 `cv2.absdiff` 計算差異，再轉成灰階 `ldgp/00000.png`。原始 `input/` 與 `target/` 會保留。

注意：腳本計算差異時會裁掉奇數尺寸的最後一列／欄，但複製的原圖保持原尺寸。請在執行前統一尺寸，避免影像與條件不一致。

### 3. 建立雨紋條件

```bash
python scripts/make_rain_flow.py
```

腳本將遮罩除以 `255`、取平方根、限制至 `[0, 1]`，再經 `9 × 9` 高斯模糊與尺寸對齊，輸出 `float32` 的 `[0, 0, mask]` 陣列。

完成後，單一場景的對應關係如下（`test` 結構相同）：

```text
dataset/
├── RAIN_data/train/scene001/
│   ├── blur/00000.png           # 雨天影像
│   ├── sharp/00000.png          # 乾淨影像
│   └── ldgp/00000.png           # 灰階差異遮罩
└── RAIN_flow/train/scene001/
    └── 00000.npy                # float32，形狀 (3, H, W)
```

兩支腳本的根目錄是程式內常數，沒有命令列路徑參數；若使用其他位置，需同步調整腳本中的 `RAIN_DATA_ROOT`／`RAIN_FLOW_ROOT`，以及訓練／推論參數。

`make_rain_flow.py` 會跳過已存在的 `.npy`。更換原圖或遮罩後，需先備份並移走對應舊條件檔再重新產生。資料載入器以 `.npy` 列出樣本，因此只有影像、沒有條件檔的 scene 不會被載入。

## 訓練

> 以下指令為現有 CLI 的使用範例；須先補齊 `models/losses.py` 等必要條件，並檢查裝置與驗證流程限制。

### 基本訓練

```bash
python diffusion_train.py \
  --data_path ./dataset/RAIN_data \
  --flow_data_path ./dataset/RAIN_flow \
  --dir_path ./experiments/rain_blau_run01 \
  --model_name Rain_Blau \
  --batch_size 4 \
  --crop_size 128 \
  --end_epoch 5000 \
  --sample_timesteps 20
```

此例使用較小的 batch size；程式預設為 `32`，請依 GPU 記憶體調整。首次執行請使用尚未存在的 `--dir_path`，因為建立實驗目錄時沒有設定 `exist_ok=True`。`train` 與 `test` 都必須有有效樣本。

### 主要訓練參數

| 參數 | 程式預設值 | 說明 |
| --- | --- | --- |
| `--data_path` | `./dataset/RAIN_data` | scene 影像根目錄 |
| `--flow_data_path` | `./dataset/RAIN_flow` | `.npy` 條件根目錄 |
| `--dir_path` | `./experiments/ID_Blau` | checkpoint、紀錄與驗證影像位置 |
| `--model_name` | `ID_Blau` | checkpoint 名稱與 TensorBoard 子目錄名稱 |
| `--start_epoch` / `--end_epoch` | `1` / `5000` | 訓練起訖 epoch，包含終點 |
| `--batch_size` / `--crop_size` | `32` / `128` | batch 大小與隨機正方形裁切尺寸 |
| `--init_lr` / `--min_lr` | `1e-4` / `1e-5` | 初始學習率與 cosine 最低學習率 |
| `--optimizer` | `adam` | 實作支援 `adam`、`adamw` |
| `--scheduler` | `None` | 不傳則不使用排程；可傳 `cosine` |
| `--num_timesteps` | `2000` | 擴散步數 |
| `--beta_1` / `--beta_T` | `1e-6` / `1e-2` | 線性 beta 排程端點 |
| `--sample_timesteps` | `20` | 驗證時 DDIM 取樣步數 |
| `--base_channels` / `--time_dim` | `64` / `256` | U-Net 基礎通道與時間嵌入維度 |
| `--channel_mults` | `1 2 3` | 各層通道倍率 |
| `--num_res_blocks` / `--dropout` | `2` / `0.0` | 殘差區塊數與 dropout |
| `--criterion` | `l1` | 對應 `CharbonnierLoss`；`l2` 對應 MSE |
| `--flow_norm` | `False` | 是否將條件第三通道再除以 `147` |
| `--validation_epoch` / `--val_save_epochs` | `50` / `50` | 驗證與影像儲存間隔；最後一個 epoch 也會執行 |
| `--check_point_epoch` | `200` | 額外保存 epoch checkpoint 的間隔 |
| `--resume` | `None` | 載入模型權重的路徑，詳見下節 |

完整參數可在補齊匯入依賴後透過 `python diffusion_train.py --help` 查看。`--weight_decay` 雖有宣告，但目前未套用該參數；AdamW 分支使用固定的 `1e-4`。

驗證預設最多取 10 個 batch，測試集載入器採隨機排序，因此不是完整測試集評估。訓練進度列中的 PSNR／LPIPS 計算已被註解，顯示的零值不可當作訓練品質結果。

### Checkpoint 與續訓

若實驗目錄已有 `last_<model_name>.pth`，程式會優先嘗試恢復 epoch、模型、optimizer 與 scheduler；此路徑優先於 `--resume`。目前恢復 `args` 的程式存在型別處理問題，詳見已知限制，不能視為已驗證可用的續訓流程。

`--resume /path/to/checkpoint.pth` 分支只載入模型權重，沒有恢復 optimizer 或 epoch；請搭配新的實驗目錄，並保持模型架構參數與權重一致。

### TensorBoard

```bash
tensorboard --logdir ./log
```

紀錄位於 `log/<model_name>/`。不同實驗建議使用不同的 `model_name`，避免混用事件紀錄。

## 推論與評估

> **目前入口無法直接執行。** 除了缺少三個本地模組，推論的 `flow_norm=True` 與訓練預設 `False` 不一致。使用本文生成的雨紋條件時，需先將推論預設改為 `False`，或修正布林參數解析，使其與訓練設定一致。以下指令是在這些問題處理後的介面範例。

### 生成範例影像

```bash
python diffusion_inference.py \
  --model_path ./experiments/rain_blau_run01/final_Rain_Blau.pth \
  --data_path ./dataset/RAIN_data \
  --flow_data_path ./dataset/RAIN_flow \
  --dir_path ./results/rain_blau_images \
  --dataset test \
  --type image \
  --model DDIM \
  --sample_timesteps 20 \
  --val_num 1
```

`--val_num` 不得大於可用樣本數。`--model_path` 與 `--dir_path` 雖然預設為 `None`，實際執行時必須提供。權重須包含訓練時的 `args`，推論入口會先用它重建模型，無法直接使用只有 `state_dict` 的檔案。

### 生成擴增資料集

```bash
python diffusion_inference.py \
  --model_path ./experiments/rain_blau_run01/final_Rain_Blau.pth \
  --data_path ./dataset/RAIN_data \
  --flow_data_path ./dataset/RAIN_flow \
  --dir_path ./results/rain_blau_generated \
  --dataset train \
  --type generate_dataset \
  --model DDIM \
  --sample_timesteps 20 \
  --generate_num 5 \
  --save_npy True
```

此分支會為每個樣本生成 `--generate_num` 張影像，並可儲存條件陣列。CLI 有宣告 `--strategy` 選項，但其實作所在的 `utils/set_condition.py` 尚未提供，包含預設空策略的行為也無法確認。補齊模組後須確認策略能處理本專案的雨紋條件；此範例不代表策略已可使用。

請使用新的輸出目錄，避免既有的 `sharp/`、`blur/`、`condition/` 造成 `FileExistsError`。此分支呼叫的是 DDIM 取樣介面，請使用 `--model DDIM`。

### 評估入口

在修正下節所列的指標值域與裝置問題後，可使用：

```bash
python diffusion_inference.py \
  --model_path ./experiments/rain_blau_run01/final_Rain_Blau.pth \
  --data_path ./dataset/RAIN_data \
  --flow_data_path ./dataset/RAIN_flow \
  --dir_path ./results/rain_blau_eval \
  --dataset test \
  --type psnr \
  --model DDIM \
  --sample_timesteps 20 \
  --batch_size 1
```

`--type psnr` 會進入共用評估函式，同時計算 PSNR、LPIPS、NIQE，並寫入 `eval.log`。不傳 `--valid_iters` 時遍歷整個載入器；指定正整數可限制 batch 數。不同尺寸影像建議維持 `--batch_size 1`，避免堆疊失敗。

本儲存庫未提供可核對的 benchmark 數據，請勿將上述命令當作效果或速度保證。

## 輸出檔案

| 路徑／檔案 | 內容 |
| --- | --- |
| `<dir_path>/train.log` | 訓練設定、loss 與驗證紀錄 |
| `<dir_path>/last_<model_name>.pth` | 每個 epoch 更新的訓練狀態 |
| `<dir_path>/epoch_<epoch>_<model_name>.pth` | 指定間隔的訓練狀態 |
| `<dir_path>/best_<model_name>.pth` | 驗證 PSNR 改善時儲存的模型與參數 |
| `<dir_path>/final_<model_name>.pth` | 最後一個 epoch 的模型與參數 |
| `<dir_path>/visualization/{output,sharp,blur}/` | 訓練期間的生成／乾淨／雨天影像 |
| `log/<model_name>/` | TensorBoard 事件紀錄 |
| `<推論 dir_path>/images/{output,sharp,blur,flow}/` | `image` 模式的影像與 flow 視覺化 |
| `<推論 dir_path>/sharp/<index>/sharp.png` | 擴增資料的乾淨影像 |
| `<推論 dir_path>/blur/<index>/<sample>.png` | 擴增產生的雨天影像 |
| `<推論 dir_path>/condition/<index>/<sample>.npy` | 啟用 `--save_npy` 時儲存的條件 |
| `<推論 dir_path>/eval.log` | 評估紀錄 |

## 已知限制與排錯

以下是閱讀目前程式碼可確認的限制，尚未在本次文件整理中修改程式實作。

| 問題 | 原因與處理方向 |
| --- | --- |
| `No module named 'models.losses'` | `diffusion_network.py` 在匯入時需要 `CharbonnierLoss`，但檔案缺失；即使選 `--criterion l2` 仍會先發生匯入錯誤。需補齊相容實作。 |
| 缺少 `utils.set_condition`／`utils.flow_viz` | 推論在頂層匯入 `select_condition_strategy` 與 `flow_to_image`，所有推論模式都受影響。需補齊模組或重構相關功能。 |
| TensorBoard 匯入失敗 | 另行安裝 `tensorboard`；`tensorboardX` 不等同訓練程式使用的套件。 |
| CPU 執行仍嘗試使用 CUDA | `DDPM.__init__` 預設 `device='cuda'`，入口未將偵測到的裝置傳入建構子；DDIM 也繼承此行為。CPU 支援須先調整裝置傳遞。 |
| 驗證出現裝置不一致 | `sample()` 回傳 CPU tensor，目標影像與指標可能在 CUDA；需統一預測、目標與指標的裝置。 |
| 訓練與推論條件強度不同 | 訓練預設 `flow_norm=False`，推論為 `True`，會把第三通道再除以 `147`；雨紋條件本已在 `[0, 1]`，需保持前處理一致。 |
| `--flow_norm False` 仍啟用 | CLI 使用 `type=bool`，非空字串 `False` 仍會被轉為真；需修正解析方式或修改預設，不能用該字串關閉功能。`--save_npy` 也有相同解析方式。 |
| 推論指標值域不一致 | 訓練驗證會將影像加 `0.5` 並限制至 `[0, 1]`，推論評估直接使用 `[-0.5, 0.5]`；應先統一指標輸入值域再比較數據。 |
| 自動續訓失敗 | checkpoint 將 `args` 存為 `argparse.Namespace`，續訓卻用字典方式讀取 `best_psnr`；此外 `last` 的頂層欄位拼為 `best_panr`。需統一存取格式。 |
| checkpoint 載入相容性 | 訓練的 `torch.load` 未明確指定 `weights_only`，且 checkpoint 包含 Namespace，需依所用 PyTorch 行為調整；推論已指定 `weights_only=False`。僅載入可信任來源的權重。 |
| 自訂架構權重不匹配 | 推論重建 U-Net 時未傳入訓練的 `num_res_blocks`，若訓練改過此值，需同步修改模型重建邏輯。 |
| 影像尺寸不一致或 skip connection 拼接失敗 | 確認原圖、遮罩與 `.npy` 空間尺寸一致，並讓尺寸符合模型降採樣倍數；前處理只將尺寸裁成偶數，並不足以保證符合預設模型。 |
| 資料集為空／影像讀取失敗 | 檢查兩個 split 的 `.npy`、scene 名稱與對應 `blur`／`sharp` PNG；程式沒有完整的資料有效性檢查。 |
| DDIM 步數錯誤 | 目前索引序列含 `+1`，不支援任意步數組合；範例使用預設 `2000`／`20`，勿直接把取樣步數設為總擴散步數或更大。 |
| DDPM 擴增模式參數錯誤 | `generate_dataset` 固定傳入 `sample_timesteps`，但 DDPM 的 `sample` 不接受此參數；該模式目前應使用 DDIM。 |
| flow 視覺化看不出雨紋 | 視覺化使用前兩個通道乘上第三通道，而目前前兩通道為零；它無法呈現第三通道遮罩的實際分布。 |
| 設定 seed 後仍無法重現 | 訓練入口的 `same_seed(args.seed)` 被註解，且啟用 cuDNN benchmark；目前 `--seed` 不保證訓練可重現。 |

## 開發與問題回報

目前未提供自動化測試、CI、鎖定依賴檔或完整端到端驗證紀錄。修改模型或資料流程後，建議先以少量成對影像確認 scene／條件對齊，再執行短訓練、checkpoint 載入與影像生成檢查。

回報問題或提交改進時，請提供 Python／PyTorch 版本、GPU 與 CUDA 資訊、執行命令、完整錯誤訊息，以及不含私人資料的最小資料結構範例。可透過 [GitHub Issues](https://github.com/tonywang0621/Rain_Blau/issues) 回報，或提交 Pull Request。

## 授權

目前儲存庫未提供 `LICENSE`，因此本文不宣告任何開源授權。使用、修改或再散布程式與資料前，請先向維護者確認授權條件；第三方套件與自行使用的資料集亦須遵守各自的授權。
