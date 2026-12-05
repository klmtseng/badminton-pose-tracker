# TrackNetV2 羽球偵測：訓練流程

用深度學習模型取代 App 內建的影格差分羽球追蹤。

> **先讀這段。** App 現在用的影格差分追蹤不需要任何訓練，在背景乾淨、
> 球速中等的影片上已經可用。這個資料夾存在的理由是追求更高的準度上限，
> 但它有一個真實的風險，你應該在投入前知道：**domain shift**。
>
> 公開的羽球資料集幾乎都來自**職業比賽轉播**——固定高架機位、專業打光、
> 標準場地配色、職業選手。如果你的素材是手機架在球館側邊拍小孩練球，
> 模型在轉播畫面上的 F1 可能有 0.9，換到你的影片會明顯下滑，而且很難除錯。
>
> `infer.py` 輸出的 CSV 跟訓練標註格式完全相同，就是為了這件事：
> 先用公開資料訓一個模型 → 跑你自己的影片 → **手動修正錯的那些幀** →
> 把修正後的 CSV 當成新的訓練資料微調。這個循環才是真正把準度補起來的方法。

---

## 為什麼不是 YOLO

羽球在畫面上只有十幾個像素、時速可達 400 km/h、而且嚴重動態模糊。

- **通用物件偵測器沒有「羽球」這個類別**，COCO 預訓練的 YOLO 完全偵測不到。
- 就算自己標資料訓 YOLO，bounding box 回歸對「一個 12 像素的模糊斑點」
  本來就不是好的表示法——框的中心誤差跟框本身一樣大。
- **單張畫面常常根本看不出來**：球是一道拖影，或整個融進明亮的天花板裡。

TrackNet 的三個設計決定直接對應這三點：

| 問題 | TrackNet 的做法 |
| --- | --- |
| 物體太小，框沒有意義 | 預測**每個像素的熱力圖**，不回歸框 |
| 單張畫面資訊不足 | **三張連續畫面疊在 channel 軸**上輸入，讓網路直接看到運動本身 |
| 推論成本 | **一次輸出三張熱力圖**（3 in 3 out），一次前向標三幀 |

Skip connection 用 concat（U-Net 式）而非相加：要定位一個 3 像素的物體，
需要把 encoder 的高解析度細節完整帶回來，相加會丟掉太多。

---

## 流程

```bash
pip install -r training/requirements.txt

# 0. 把下載來的資料集整理成統一命名，並檢查標註對不對得上影片
python -c "from tracknet.ingest import normalise_into; print(normalise_into('downloaded/', 'raw/').summary())"

# 1. 影片 + 標註 CSV  ->  逐幀 JPG
python -m tracknet.prepare --src raw/ --dst data/

# 2. 訓練
python -m tracknet.train --data data/ --out runs/tracknet --epochs 30 --batch 8

# 3. 匯出給瀏覽器用
python -m tracknet.export --checkpoint runs/tracknet/best.pt --out shuttle.onnx

# 4. 跑一支影片，輸出軌跡 CSV（可選擇同時輸出標註影片）
python -m tracknet.infer --checkpoint runs/tracknet/best.pt \
    --video rally.mp4 --csv rally_ball.csv --overlay rally_tracked.mp4
```

### Notebook

同一份 notebook **在 Colab 和本機 Jupyter 都能跑**，不需要改任何東西——
第 1 節會自己判斷環境、找到（或 clone）程式碼、設好路徑。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/klmtseng/badminton-pose-tracker/blob/main/notebooks/tracknet_badminton.ipynb)

本機：

```bash
pip install -r training/requirements.txt jupyterlab
jupyter lab notebooks/tracknet_badminton.ipynb
```

本機沒有 CUDA 的話訓練會慢上幾十倍，建議只用本機看資料、調標註，訓練丟 Colab。

### 去哪裡拿資料

| 來源 | 有逐幀羽球座標？ | 備註 |
| --- | --- | --- |
| **CoachAI / NYCU Shuttlecock Trajectory Dataset** | ✅ `Frame,Visibility,X,Y` | 為 TrackNet/TrackNetV2 製作，約 5.5–7.7 萬幀，**含業餘比賽**。欄位與本管線完全一致 |
| ETH Zurich ANYmal 機器人打羽球 | ❌ | 強化學習**控制**論文（Science Robotics 2025），沒有釋出資料集 |
| ShuttleSet / CoachAI 戰術資料 | ❌ | 擊球類型等戰術標註，不是球的座標 |
| YouTube 比賽影片 | ❌ | 無標註，且下載違反服務條款 |

原始官方下載連結可能已失效，社群有重新上傳版本——所以程式裡不寫死任何網址，
由 `ingest.py` 接受你拿到的資料夾或壓縮檔。

### 整理與檢查（`ingest.py`）

公開資料集的目錄結構各不相同，而且有兩個會**靜默**毀掉訓練的坑：

**跨比賽檔名碰撞。** TrackNetV2 的片段叫 `1_01_00` 這種名字，每個 match 資料夾都有同名檔。
按檔名攤平會互相覆蓋，唯一症狀是資料集莫名其妙變小。`normalise_into` 用資料夾名稱
限定檔名（`Pro_match1_1_01_00`），並在報告裡說有幾個碰撞被處理掉。

**標註對不上影片。** 座標在別的解析度、幀數對不上、1-based 匯出導致整體位移一幀。
這些都不會報錯，只會訓練出永遠不收斂的模型。`validate_pair` 會把座標範圍跟影片實際
解析度比對、檢查幀數、抓出整支都標成看不見的片段——**回報而不是拋錯**，
因為一支壞片段不該讓整個資料集不能用。

### 資料格式

每支片段需要一個影片和一個同名 CSV：

```
raw/match1_rally3.mp4
raw/match1_rally3.csv       # 或 match1_rally3_ball.csv
```

```csv
Frame,Visibility,X,Y
0,0,0,0
1,1,812,344
```

`X`/`Y` 是**原始影片解析度**的像素座標。`prepare.py` 會把原始尺寸寫進
`size.txt`，訓練時才換算，所以之後改訓練解析度不需要重新標註。

`Visibility=0` 代表該幀看不到球——這些幀會得到**全零的熱力圖**，
那是有效的訓練訊號（「這裡沒有球」），不是要跳過的缺漏。

---

## 幾個容易踩的坑

**驗證集一定要按「片段」切，不能按「幀」切。**
連續幀幾乎一模一樣，隨機按幀切會讓近乎重複的畫面同時出現在訓練集和驗證集，
驗證分數會漂亮得毫無意義。`train.py` 強制按片段切，而且少於兩支片段直接拒絕執行。

**不要只看 accuracy。** 指標分成五類，因為兩種錯誤的修法完全相反：

| | 意義 | 怎麼修 |
| --- | --- | --- |
| TP | 有球、找到、位置正確 | |
| TN | 沒球、也沒誤報 | |
| FP1 | **沒球卻誤報** | 提高 threshold |
| FP2 | 有球、找到但位置偏掉 | 繼續訓練／提高解析度 |
| FN | **有球卻漏掉** | 降低 threshold |

模型可以 accuracy 很高但幾乎全是 FP1——那在軌跡疊加上就是一條畫在空氣中的線。

**損失函數不能用普通 BCE。** 熱力圖有 99.99% 是背景，「全部預測 0」就能拿到
接近滿分，而那正是梯度下降會走進去的區域。`losses.py` 用的是 focal 式加權，
讓那幾個球的像素在背景學完之後還能持續產生梯度。

**Colab 記得開 GPU**：Runtime → Change runtime type → GPU。
`train.py` 偵測不到 GPU 會印警告，但還是會跑（非常慢）。

---

## 模型大小

`--width` 控制基礎通道數：

| width | 參數量 | 用途 |
| --- | --- | --- |
| 64 | ~11 M | 論文設定，準度最高 |
| 32 | ~2.8 M | 離線處理 |
| 16 | ~0.7 M | 想在瀏覽器即時跑的話從這裡開始 |

要在手機瀏覽器裡即時跑，除了縮小模型，也可以考慮 `--grayscale`
（輸入頻寬少三分之二）和降低 `--size`。

---

## 測試

```bash
python -m pytest test_tracknet.py -q
```

32 項，涵蓋熱力圖生成與邊界裁切、標註讀取（缺幀補洞而非位移、BOM、大小寫）、
視窗索引、解析度換算、五類指標、按片段切分，以及模型形狀與反向傳播。

另有 10 項涵蓋資料集整理：巢狀與扁平兩種目錄結構、跨比賽同名片段必須全部保留、
未配對檔案要被回報而非默默丟掉、重複執行不得出錯，以及標註驗證的各種失敗情況。

沒有安裝 torch 時，依賴 torch 的 4 項會自動跳過，其餘 28 項照常執行——
專案根目錄的 CI 只安裝 `requirements.txt`，不會為了跑測試拉進整個 CUDA 堆疊。
