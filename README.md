# Rain_Blau

Rain_Blau 用來替照片加上雨紋。它的主要用途是**資料增強**：當你手上的雨天照片太少，可以用既有照片製作同一場景的雨天版本，讓訓練資料多一些下雨的例子。

本專案改編自 Jia-Hao Wu 等人在 CVPR 2024 發表的 ID-Blau。原作將清晰照片轉成動態模糊的版本，Rain_Blau 則將這個方法用於生成雨紋。[ID-Blau 原始專案](https://github.com/plusgood-steven/ID-Blau)

## 雨紋生成成果

| 乾淨原圖 | 加上雨紋後 |
| :---: | :---: |
| ![乾淨的雪山與河谷](docs/results/clean.png) | ![同一處河谷加上雨紋後的樣子](docs/results/generated.png) |

## 這些圖片可以用來做甚麼？

- **訓練照片去雨工具。** 把右圖當成練習題，左圖當成參考答案。模型可以從這樣的成對照片學習移除雨紋，同時保留山脊、岩壁等細節。
- **觀察雨紋對辨識的影響。** 例如，把同一張街景的原圖和雨天版本交給車輛辨識系統，比較加上雨紋後，哪些車仍能被認出、哪些容易被漏掉。

## 安裝

在已安裝 Git、Python 且可使用 NVIDIA GPU 的電腦上，開啟終端機執行：

```bash
git clone https://github.com/tonywang0621/Rain_Blau.git
cd Rain_Blau
python -m pip install -r requirements.txt tensorboard
```

## 生成一張雨紋圖片

1. 準備同一場景、尺寸相同的兩張照片。把雨天照片放在 `dataset/RAIN_data/test/input/1.png`，乾淨照片放在 `dataset/RAIN_data/test/target/1.png`。兩張圖的寬和高都請使用 4 的倍數。
2. 在專案目錄執行以下指令，從兩張照片的差異取得雨紋位置：

   ```bash
   python scripts/prepare_scene_diff.py
   python scripts/make_rain_flow.py
   ```

3. 以下是使用完整模型環境時的生成指令。將 `your_model.pth` 換成你訓練好的 Rain_Blau 模型檔路徑：

   ```bash
   python diffusion_inference.py --model_path "your_model.pth" --dataset test --type image --val_num 1 --dir_path results
   ```

   生成的雨紋圖片會存到 `results/images/output/`，對應的乾淨原圖在 `results/images/sharp/`。
